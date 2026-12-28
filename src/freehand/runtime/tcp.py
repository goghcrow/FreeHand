"""TCP setup shared by the standard library HTTP and WebSocket transports."""

# ====================================================================================================================
# 模块导读：tcp.py —— Happy Eyeballs 风格交错并发 + 可取消的底层 TCP 建连器
# ====================================================================================================================
# 1. 模块定位与调用关系：
#    本模块是 FreeHand 标准库网络栈的唯一 TCP 建连入口，同时服务于两条传输通道：
#      - HTTP/HTTPS 通道：`auth.py` 的 `api_opener()` 将 `http.client` 的建连钩子替换为 `connect_tcp`；
#      - WebSocket 通道 ：`wsclient.py` 的 `_connect()` 在直连目标主机和连接 HTTP 代理时均调用 `connect_tcp`。
#
# 2. 为什么不直接用标准库 `socket.create_connection()`？
#    (a) 规避 IPv6 黑洞与串行超时雪崩：
#        `socket.create_connection` 按 DNS 返回顺序逐个串行尝试，且每个地址都可能吃满整段 timeout。
#        在双栈环境（尤其是禁用 IPv6 出口但 DNS 仍返回多个 AAAA 记录的企业网/容器）里，串行尝试会白白卡死
#        在前面几个丢包的 IPv6 地址上，迟迟轮不到几十毫秒就能通的 IPv4。本模块实现类似 RFC 8305
#        （Happy Eyeballs v2）的机制：地址族交替排序 + 定时交错并发竞速，谁先握手成功用谁，其余全部关闭。
#    (b) 毫秒级取消响应：
#        阻塞式 `connect()` 在网络黑洞下无法响应用户的中断请求；本模块结合非阻塞 socket 与
#        `selectors.DefaultSelector`，在传入 `check_cancel` 时将单次 select 上限钳制在 100ms，
#        确保用户取消回合时即便卡在建连阶段也能迅速退出。
#
# 3. 核心不变式：
#    - 全局共用一个单调时钟 `deadline`，绝不会因多地址而把总超时放大 N 倍；
#    - 无论成功、超时、报错还是取消，所有未胜出的 `pending` socket 必在 `finally` 中关闭，零 fd 泄漏；
#    - 唯一胜出的 socket 返回前恢复 `settimeout(timeout)`，对上层 TLS/HTTP 读写保持常规阻塞+超时语义。
# ====================================================================================================================
from __future__ import annotations

import errno
import os
import selectors
import socket
import time
from collections import deque
from typing import Callable


# 非阻塞 `connect_ex()` 返回这些错误码并不代表失败，而是表示“SYN 已发出，TCP 三次握手正在后台进行”，
# 后续需要通过 selector 监听可写事件（EVENT_WRITE）等待内核通知握手结果。
# 不同平台对非阻塞建连进行中的 errno 约定不一：POSIX 常见 EINPROGRESS，部分系统/边界会返回 EWOULDBLOCK/
# EALREADY/EINTR，Windows 则是 WSAEWOULDBLOCK。
_PENDING = {errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY, errno.EINTR}
if hasattr(errno, "WSAEWOULDBLOCK"):
    _PENDING.add(errno.WSAEWOULDBLOCK)


def _interleave(addresses: list[tuple]) -> deque[tuple]:
    # Keep the resolver's first choice, but don't make a working family wait behind every address of a stalled one.
    # RFC 8305 地址族交错排序：
    # 操作系统解析器（遵循 RFC 6724）已将它最看好的地址族（如 IPv6 或 IPv4）放在 `addresses[0]`。
    # 这里把地址按“是否与首选地址族相同”拆成 preferred 和 alternate 两队后 1:1 交替拼接：
    # 既保证首选项仍第 1 个发起建连（正常网络零额外开销），又保证一旦整个首选地址族不通，第 2 次尝试
    # 立刻切到另一地址族，无需排在多个失效首选地址之后空等。
    if not addresses:
        return deque()
    first = addresses[0][0]
    preferred = deque(addr for addr in addresses if addr[0] == first)
    alternate = deque(addr for addr in addresses if addr[0] != first)
    ordered: deque[tuple] = deque()
    while preferred and alternate:
        ordered.append(preferred.popleft())
        ordered.append(alternate.popleft())
    ordered.extend(preferred or alternate)
    return ordered


def connect_tcp(address: tuple[str, int], timeout: float, source_address: tuple[str, int] | None = None,
                *, check_cancel: Callable[[], None] | None = None) -> socket.socket:
    """Stagger TCP attempts after DNS. Only the winning socket reaches TLS or the request writer."""
    # 退化条件：未提供有效正数 timeout（无法计算交错预算与全局 deadline），或调用方指定了本地绑定地址
    # `source_address`（需要特定地址族 bind 逻辑），直接委托标准库 `socket.create_connection`。
    if not isinstance(timeout, (int, float)) or timeout <= 0 or source_address:
        return socket.create_connection(address, timeout, source_address)
    targets = _interleave(socket.getaddrinfo(*address, type=socket.SOCK_STREAM))
    deadline = time.monotonic() + timeout
    # next_try 控制何时允许并发拉起下一个候选地址；初始为 0.0 表示首跳立即发起。
    next_try = 0.0
    # 追踪所有仍在途（尚未胜出也尚未失败关闭）的 socket，供 finally 兜底回收，防止 fd 泄漏。
    pending: set[socket.socket] = set()
    error = OSError("getaddrinfo returned no addresses")
    with selectors.DefaultSelector() as selector:
        try:
            while targets or pending:
                if check_cancel:
                    check_cancel()
                now = time.monotonic()
                if now >= deadline:
                    raise socket.timeout("timed out")

                # ---- 阶段 A：在“无在途连接”或“达到交错间隔 next_try”时发起下一跳非阻塞建连 ----
                # 注意 `not pending` 很关键：如果上一个地址立刻报错或异步拒绝，pending 为空，
                # 应当马上试下一个地址而不是干等 250ms。
                if targets and (not pending or now >= next_try):
                    family, kind, proto, _, target = targets.popleft()
                    try:
                        sock = socket.socket(family, kind, proto)
                    except OSError as exc:
                        # 例如在纯 IPv4 内核里创建 AF_INET6 socket 会抛 EAFNOSUPPORT，记录错误并继续试下一条。
                        error = exc
                        continue
                    pending.add(sock)
                    try:
                        sock.setblocking(False)
                        status = sock.connect_ex(target)
                        if not status:
                            # 本地环回（loopback）等极快路径下，非阻塞 connect_ex 可能同步直接返回 0（已连接）。
                            # 必须先移出 pending 再返回，否则 finally 会把这条胜出的连接关掉！
                            sock.settimeout(timeout)
                            pending.remove(sock)
                            return sock
                        if status not in _PENDING:
                            # 立即失败（如 ENETUNREACH / ECONNREFUSED），直接进 except 清理，不浪费 select 等待。
                            raise OSError(status, os.strerror(status))
                        # 握手进行中：注册可写事件，内核将在握手成功或异步失败时触发 EVENT_WRITE。
                        selector.register(sock, selectors.EVENT_WRITE)
                        # Leave each remaining address a chance, even with a short deadline.
                        # 自适应交错间隔：正常给首选地址 250ms 领跑（RFC 8305 推荐值）；但如果剩余时间很紧、
                        # 候选地址又多，则将剩余时间均分给剩下的地址，避免后面的地址根本来不及发 SYN 就整体超时。
                        next_try = now + min(0.25, (deadline - now) / (len(targets) + 1))
                    except OSError as exc:
                        error = exc
                        pending.remove(sock)
                        sock.close()
                    continue

                # ---- 阶段 B：阻塞等待任一在途连接就绪，或等到下次发包/取消轮询/全局超时时刻 ----
                wait = (min(deadline, next_try) if targets else deadline) - now
                # 有取消回调时把单次 select 上限压到 0.1s，使 Ctrl+C / 取消动作在 100ms 内即可打断建连等待。
                for key, _ in selector.select(min(wait, 0.1) if check_cancel else wait):
                    sock = key.fileobj
                    selector.unregister(sock)
                    # 非阻塞 connect 完成后的标准 POSIX 判定法：EVENT_WRITE 只表示“握手结束了”，
                    # 真正成功还是异步失败（如 RST/主机不可达）必须通过 SO_ERROR 读取。
                    status = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                    if not status:
                        sock.settimeout(timeout)
                        pending.remove(sock)
                        return sock
                    error = OSError(status, os.strerror(status))
                    # 既然一个在途连接已经明确失败，立即归零 next_try，让下一轮循环马上拉起下一个候选地址
                    # 而不必继续枯等 250ms 计时器到期。
                    next_try = 0.0
                    pending.remove(sock)
                    sock.close()
            raise error
        finally:
            # 清理所有竞速落败的在途 socket（或在异常/取消/超时退出时回收全部未完成连接）。
            for sock in pending:
                sock.close()
