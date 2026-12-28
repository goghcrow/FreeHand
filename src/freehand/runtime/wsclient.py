"""A WebSocket client for the Responses API's WebSocket mode, standard library only (the runtime runs on Python 3.9
with no packages). Text frames of JSON in both directions; enough of RFC 6455 for that: the handshake, masked client
frames, fragmented server messages, ping and close."""

# ====================================================================================================================
# 模块导读：wsclient.py —— 纯标准库 RFC 6455 WebSocket 客户端（含 HTTP CONNECT 代理与大负载高速掩码）
# ====================================================================================================================
# 1. 模块定位与上下游调用关系：
#    - 上游调用方：`providers.py` 中 OpenAI Responses API 的 `send_ws()`（用于实现 `mid_turn_steering`，即在
#      模型正在流式思考/生成时，从另一线程实时发送 `response.steer` 中途纠偏，而不必等到本轮结束）。
#    - 下游依赖方：`tcp.py` 的 `connect_tcp()`（获得 Happy Eyeballs 双栈竞速与 100ms 取消轮询能力）。
#    - 为什么自研 ~210 行而不是依赖 `websockets`？因为 `runtime/` 必须维持零第三方包约束以便独立拷贝进容器
#      运行；且自研实现可以把每一层 socket（明文 TCP / 代理 TLS / 目标 TLS）精准注册给上层 `_SocketTracker`，
#      并与跨线程 `steer` 写锁无缝配合。
#
# 2. 阅读本模块最值得细品的 5 个协议与系统工程细节：
#    (a) 代理 `CONNECT` 响应必须 `recv(1)` 逐字节读（防止把隧道内层 TLS ServerHello 字节提前吞进用户态缓冲），
#        而升级后的 WebSocket 101 握手却可以 `recv(65536)` 批量读（多读的字节留在 `self._buf` 里直接给帧解析消费）；
#    (b) 握手独立超时（15s）与流式总超时（1800s）分离：防火墙静默拦截 WS 升级时 15s 内就能迅速回落到 HTTP SSE；
#    (c) `_send_lock` 跨线程保护：读线程自动回 Pong、UI 线程随时发 `response.steer`，持锁发送防帧字节交错；
#    (d) `_mask()` 超大整数异或：一次请求可能携带数 MB 对话 transcript 与图片，转成 Python `int` 借助 C 层按字
#        （word-wide）批量异或，比逐字节 Python 循环快两个数量级；
#    (e) `recv_json()` 完整支持服务端分片重组与分片中途穿插 Ping/Pong/Close 控制帧；且因底层静默回复了 Ping，
#        上层 `providers.py` 才需要搭配 `_StallWatch` 来识别“只发 Ping 不吐字”的服务端假活。
# ====================================================================================================================
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import urllib.parse
import urllib.request
from typing import Any, Callable

# 双态导入：兼容宿主机包模式与容器平铺脚本模式。
try:
    from .tcp import connect_tcp
except ImportError:  # standalone runtime
    from tcp import connect_tcp

# RFC 6455 Section 1.3 规定的 WebSocket 握手校验全局魔数，用于验证服务端确实理解 WebSocket 协议升级。
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class HandshakeError(Exception):
    """The server did not switch protocols: *status* and *body* are its HTTP answer."""

    # 携带完整 HTTP 状态码、响应体与响应头：`providers.py` 据此区分“应报错/重试的 401/429/5xx（含 Retry-After）”
    # 与“不支持或拒绝 WS 模式的 4xx（应自动降级回退到 HTTP SSE）”。
    def __init__(self, status: int, body: str, headers: dict[str, str]) -> None:
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.headers = status, body, headers


class Closed(Exception):
    """The connection ended (a close frame, or the socket went away)."""


def _proxy_for(scheme: str, host: str) -> str | None:
    """Return an HTTP(S) proxy URL for *host* when configured and not bypassed by NO_PROXY."""
    # 本地环回地址永远直连（避免本地测试桩或回环端点被系统代理劫持成环路），同时尊重 NO_PROXY 环境变量。
    if not host or host in ("127.0.0.1", "localhost", "::1") or urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    # WebSocket 走 HTTP Upgrade，因此 wss 优先查 https 代理，ws 查 http 代理，均找不到时回落 http 代理。
    http_scheme = "https" if scheme in ("wss", "https") else "http"
    proxy = proxies.get(http_scheme) or proxies.get("http")
    # 仅支持标准 HTTP/HTTPS CONNECT 隧道代理；socks5 等非 HTTP 代理协议忽略（返回 None）。
    return proxy if proxy and proxy.startswith(("http://", "https://")) else None


def _connect(host: str, port: int, scheme: str, timeout: float,
             on_socket: Callable[[socket.socket], Any] | None = None,
             check_cancel: Callable[[], None] | None = None) -> socket.socket:
    # 建立到达目标 `host:port` 的原始（未套目标 TLS 的）字节流通道：直连或经由 HTTP(S) 代理 CONNECT 隧道。
    proxy_url = _proxy_for(scheme, host)
    if not proxy_url:
        raw = connect_tcp((host, port), timeout, check_cancel=check_cancel)
        if on_socket is not None:
            on_socket(raw)
        return raw

    # ---- 经由 HTTP(S) 代理建立 CONNECT 隧道 ----
    p = urllib.parse.urlparse(proxy_url)
    phost, pport = p.hostname or "", p.port or (443 if p.scheme == "https" else 8080)
    raw = connect_tcp((phost, pport), timeout, check_cancel=check_cancel)
    if on_socket is not None:
        # 刚连上代理 TCP 就先登记 socket，确保如果卡在代理外层 TLS 握手或 CONNECT 等待时也能被 cancel 打断。
        on_socket(raw)
    if p.scheme == "https":
        # HTTPS 代理（TLS-in-TLS 隧道）：先与代理自身完成外层 TLS 握手，再重新登记升级后的 SSLSocket。
        raw = ssl.create_default_context().wrap_socket(raw, server_hostname=phost)
        if on_socket is not None:
            on_socket(raw)
    # RFC 7230/9110：IPv6 字面量地址在 CONNECT authority 与 Host 头里必须用方括号包裹。
    authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    req = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
    if p.username is not None:
        # 代理 URL 中的用户名/密码可能包含百分号编码字符（如 `@` 写成 `%40`），须先 unquote 再 Base64。
        creds = f"{urllib.parse.unquote(p.username)}:{urllib.parse.unquote(p.password or '')}".encode("utf-8")
        req.append("Proxy-Authorization: Basic " + base64.b64encode(creds).decode("ascii"))
    raw.sendall(("\r\n".join(req) + "\r\n\r\n").encode("utf-8"))
    buf = b""
    while not buf.endswith(b"\r\n\r\n"):
        # Read 1 byte at a time so we never consume tunnel payload bytes past the CONNECT header boundary.
        # 关键系统细节 —— 为什么这里故意用 `recv(1)` 逐字节读取？
        #   因为紧接着本函数返回后，`WebSocket.__init__` 会直接把 `raw` 交给 `ssl.wrap_socket(raw)` 做内层 TLS 握手
        #   （或开始 WebSocket 收发）。如果这里一次 `recv(4096)` 顺手把隧道对端先发来的字节吞进了 Python 局部变量 `buf`，
        #   内核 socket 读指针就错位了，C 层 OpenSSL 将永远读不到被吞掉的字节，TLS 握手立刻失败！
        #   代理 CONNECT 响应头通常只有几十字节，逐字节读几乎无性能损耗，却能严格停在 `\r\n\r\n` 边界。
        chunk = raw.recv(1)
        if not chunk:
            raw.close()
            raise Closed("the proxy closed during CONNECT")
        buf += chunk
        # 防止异常/恶意代理无限发送不带空行的响应头导致内存无限增长。
        if len(buf) > 65536:
            raw.close()
            raise Closed("proxy CONNECT response too large")
    first = buf.split(b"\r\n", 1)[0].decode("latin-1")
    parts = first.split()
    code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    if code != 200:
        raw.close()
        raise HandshakeError(code or 502, first, {})
    return raw


class WebSocket:
    def __init__(self, url: str, headers: dict[str, str], timeout: float = 1800.0,
                 handshake_timeout: float = 15.0,
                 on_socket: Callable[[socket.socket], Any] | None = None,
                 check_cancel: Callable[[], None] | None = None) -> None:
        u = urllib.parse.urlparse(url)
        secure = u.scheme in ("wss", "https")
        host, port = u.hostname or "", u.port or (443 if secure else 80)
        # 握手阶段单独采用短超时（默认 15s）：企业防火墙静默拦截 WS Upgrade 时无需干等 1800s，
        # 快速超时失败后 `providers.py` 可立刻降级走 HTTP SSE。
        ht = min(timeout, handshake_timeout)
        raw = _connect(host, port, u.scheme, ht, on_socket=on_socket, check_cancel=check_cancel)
        # 若为 wss/https，在直连 socket 或代理 CONNECT 隧道之上叠加目标域名的 TLS 加密层，并再次登记给追踪器。
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if secure else raw
        if secure and on_socket is not None:
            on_socket(self.sock)
        self.sock.settimeout(ht)
        # 保护并发写操作：读线程回 Pong 与外部线程调用 `send_json` 发送 `response.steer` 共用同一 socket。
        self._send_lock = threading.Lock()
        self._buf = b""
        self.closed = False
        try:
            # ---- RFC 6455 Section 4.1：HTTP/1.1 Upgrade 握手 ----
            key = base64.b64encode(os.urandom(16)).decode()
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            lines = [f"GET {path} HTTP/1.1", f"Host: {u.netloc}", "Upgrade: websocket", "Connection: Upgrade",
                     f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
            lines += [f"{k}: {v}" for k, v in headers.items()]
            self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))
            # 与前面 CONNECT 隧道不同，此处升级后的字节流继续由本类的 `self._buf` 统一消费，因此可以安心
            # 大块 `recv(65536)`；超过 `\r\n\r\n` 的首批 WebSocket 帧字节保留在 `self._buf` 中等待 `_read()` 消费。
            while b"\r\n\r\n" not in self._buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise Closed("the connection closed during the handshake")
                self._buf += chunk
            head, _, self._buf = self._buf.partition(b"\r\n\r\n")
            first, *rest = head.decode("latin-1").split("\r\n")
            got = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in rest)}
            status = int(first.split()[1]) if len(first.split()) > 1 and first.split()[1].isdigit() else 0
            if status != 101:
                # 服务端拒绝升级（例如 401/429/503 或 400）：尽量按 Content-Length 读全错误体，
                # 以便上层展示完整错误诊断信息或决定重试策略。
                body = self._buf
                want = int(got.get("content-length") or 0)
                while len(body) < want:
                    chunk = self.sock.recv(65536)
                    if not chunk:
                        break
                    body += chunk
                self.close()
                raise HandshakeError(status, body.decode("utf-8", "replace"), got)
            # 严格校验 `Sec-WebSocket-Accept`，确认对端不是误返 101 的错误代理或非 RFC 6455 服务。
            accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
            if got.get("sec-websocket-accept") != accept:
                self.close()
                raise Closed("the server's handshake did not match")
            # 握手成功后再放宽为流式响应总超时（默认 1800s）。
            self.sock.settimeout(timeout)
        except BaseException:
            # 捕获 BaseException（含 KeyboardInterrupt / Cancelled），确保握手期任何异常都不泄漏 socket。
            self.close()
            raise

    def send_json(self, obj: Any) -> None:
        # opcode 0x1 = RFC 6455 UTF-8 文本帧。
        self._send(0x1, json.dumps(obj).encode("utf-8"))

    def _send(self, opcode: int, data: bytes) -> None:
        # 构造单帧（FIN=0x80）且强制带客户端掩码（MASK=0x80）的 RFC 6455 帧头：
        # 载荷长度采用协议规定的 3 档变长编码（<126 占 7bit；126 标志后跟 2B uint16；127 标志后跟 8B uint64）。
        n, mask = len(data), os.urandom(4)
        if n < 126:
            head = struct.pack("!BB", 0x80 | opcode, 0x80 | n)
        elif n < 65536:
            head = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, n)
        else:
            head = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, n)
        # 在锁外完成掩码异或计算以缩小持锁临界区：
        # 小包（< 4KB，如 steer / pong）直接逐字节推导省去大整数转换开销；大包（整段 transcript / 图片）
        # 切换至 `_mask()` 走 C 层超大整数批处理异或，避免数百万次 Python 循环造成明显卡顿。
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if n < 4096 else _mask(data, mask)
        with self._send_lock:                     # a steer is sent from another thread than the one reading
            if self.closed:
                raise Closed("the connection is closed")
            self.sock.sendall(head + mask + masked)

    def _read(self, n: int) -> bytes:
        # 从预读缓冲 `self._buf` 中精确切出 n 字节；不足时以 64KB 块从 socket 补齐，减少 recv 系统调用次数。
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise Closed("the connection closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def recv_json(self) -> Any:
        # 读取一条完整 WebSocket 逻辑消息（自动处理服务端分片帧重组与中途穿插的 Ping/Pong/Close 控制帧）。
        message, opcode = b"", 0
        while True:
            b1, b2 = self._read(2)
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read(8))[0]
            # RFC 6455 规定服务端帧通常不掩码，但若中间代理发来带 MASK 位的帧，此处同样兼容解掩码。
            mask = self._read(4) if b2 & 0x80 else b""
            payload = self._read(n)
            if mask:
                payload = _mask(payload, mask)
            op = b1 & 0x0F
            # 控制帧可合法穿插在任意分片数据帧之间，必须就地处理且绝不破坏已累积的 `message` 与 `opcode`。
            if op == 0x9:                         # ping: answer, keep reading
                # 收到服务端 Ping 立即回送同 payload 的 Pong（0xA）维持长连接；
                # 注意：由于这里在循环内部直接消化了 Ping，上层 `providers.py` 必须依靠 `_StallWatch` 来发现
                # “不断发 Ping 但迟迟不吐回复数据”的服务端假活状态。
                self._send(0xA, payload)
                continue
            if op == 0xA:                         # unsolicited pong：按 RFC 允许忽略
                continue
            if op == 0x8:                         # close 帧：前 2 字节为大端关闭码，其后为可选 UTF-8 原因
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 0
                raise Closed(f"closed by the server ({code}) {payload[2:].decode('utf-8', 'replace')}".strip())
            if op in (0x1, 0x2):
                # 仅首帧携带数据帧 opcode（0x1 文本 / 0x2 二进制）；后续延续帧（op == 0x0）沿用首帧 opcode。
                opcode = op
            message += payload
            # FIN 位（b1 & 0x80）置位表示当前逻辑消息的最后一片已收齐，返回解码结果。
            if b1 & 0x80:
                return json.loads(message.decode("utf-8")) if opcode == 0x1 else None

    def close(self) -> None:
        # 先在锁内原子置 `closed = True` 阻断后续并发发送，再在锁外执行 `shutdown(SHUT_RDWR)` + `close()`：
        # 既保证立即唤醒阻塞在另一线程 `recv_json()` 中的读操作，又避免持锁关闭引发死锁。
        with self._send_lock:
            if self.closed:
                return
            self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)      # unblocks a read waiting in another thread
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _mask(data: bytes, mask: bytes) -> bytes:
    """XOR with the 4-byte mask, a word at a time (a request carries the whole transcript)."""
    # 纯标准库高性能掩码技巧：把整块字节流和重复拼接好的同长度掩码都转换成 Python 任意精度 `int`，
    # 借助 CPython 底层 C 实现的按机器字（word-wide）大整数异或一次算完再转回 `bytes`；
    # 面对携带整份 transcript 或 base64 图片的 MB 级请求，比纯 Python 逐字节循环快 100 倍以上。
    n = len(data)
    key = int.from_bytes((mask * (n // 4 + 1))[:n], "big") if n else 0
    return (int.from_bytes(data, "big") ^ key).to_bytes(n, "big") if n else b""
