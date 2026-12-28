"""POSIX OS primitives for Freehand: bash lookup, process-group lifecycle, advisory file locks, and file replacement.

Standard library only, Python 3.9 (see agent.py). Keeps the upstream osutil interface so call sites stay unchanged.
"""

# ====================================================================================================================
# 模块导读：osutil.py —— FreeHand 的操作系统原语抽象层（POSIX 精简内核实现）
# ====================================================================================================================
# 1. 模块定位与调用关系：
#    几乎整个代码库（agent.py / providers.py / auth.py / imagefiles.py / mcp.py / hooks.py / session.py /
#    repl.py / cli.py）都通过本模块触达操作系统能力，而不是直接散落调用 fcntl / os.killpg / os.replace。
#
# 2. 为什么保留了若干“看似空转/透传”的常量与函数（如 WINDOWS=False、bash_env、resolve_command）？
#    本分支聚焦 POSIX 内核，但刻意维持与上游跨平台版本完全一致的导出接口签名：
#      - 上游各调用点无需遍布 `if os.name == "nt"` 分支即可保持统一代码形态；
#      - 后续若需重新接入 Windows 适配实现（如 Job Object 进程树、msvcrt 锁、Git Bash 查找），只需替换
#        本模块而不必改动业务层。
#
# 3. 本模块守卫的四大系统级不变式：
#    (a) 整棵进程树可清理（start_new_session + killpg）：bash 工具超时或取消时连同孙进程一起终结，绝不留孤儿；
#    (b) 跨进程互斥锁（fcntl.flock）：保护 auth.json 读-改-写与会话回合独占，防止并发写互相覆盖；
#    (c) 原子落盘（os.replace）：配合临时文件实现读端零撕裂（要么读到完整旧版，要么读到完整新版）；
#    (d) 跨线程阻塞 socket 秒级打断（shutdown(SHUT_RDWR)）：避免仅 close() 无法唤醒另一线程阻塞 recv 的隐患。
# ====================================================================================================================
from __future__ import annotations

import fcntl
import os
import shlex
import shutil
import signal
import socket
import subprocess
from pathlib import Path
from typing import Any

# 保持与跨平台接口契约兼容的常量（Windows 实现下会用到 FREEHAND_BASH 与超长命令行中转变量 __FREEHAND_COMMAND）。
WINDOWS = False
BASH_ENV = "FREEHAND_BASH"
NO_BASH = "neither bash nor sh found on PATH"
COMMAND_ENV = "__FREEHAND_COMMAND"


# ---- bash ---------------------------------------------------------------------------------------------------------- #
def find_bash() -> str | None:
    """The shell commands run in, or None when there is none."""
    # 优先使用 bash（支持数组/pipefail/常见开发脚本语法）；精简容器镜像（如 Alpine）缺失 bash 时自动降级到 POSIX sh。
    return shutil.which("bash") or shutil.which("sh")


def bash_env(env: dict[str, str]) -> dict[str, str]:
    # POSIX 下命令通过 argv 直接传递，无需借助环境变量绕过 Windows CreateProcess 长度/转义限制，直接透传。
    return env


def bash_argv(shell: str, command: str, env: dict[str, str], login: bool = True) -> list[str]:
    # `agent.py` 执行 bash 工具默认 login=True（`-lc`），以加载用户的 profile 让 PATH/工具链版本管理器生效；
    # `hooks.py` 执行生命周期钩子时显式传 login=False（`-c`），避免登录脚本的额外输出污染钩子协议或拖慢触发。
    return [shell, "-lc" if login else "-c", command]


# ---- a command and everything it starts ---------------------------------------------------------------------------- #
def popen(argv: Any, **kwargs: Any) -> "subprocess.Popen[Any]":
    """subprocess.Popen in a new session so kill_tree() can signal the entire process group."""
    # `start_new_session=True` 会在子进程 fork 后、exec 前调用 `setsid()`：
    #   1. 让子进程成为新会话与新进程组的首进程，其 PGID 严格等于 `proc.pid`；它派生的所有子孙进程
    #      （如 `npm test` / `pytest` / 管道命令）默认继承同一 PGID，从而能被 `kill_tree()` 一网打尽；
    #   2. 脱离父进程的控制终端，避免后台工具命令抢夺交互式终端的 stdin 或受终端作业控制信号干扰。
    kwargs.setdefault("start_new_session", True)
    return subprocess.Popen(argv, **kwargs)


def wait(proc: Any, timeout: float | None = None) -> int:
    return proc.wait(timeout=timeout)


def kill_tree(proc: Any, sig: int | None = None) -> None:
    """Signal the command started with popen() and everything in its process group."""
    # 向 PGID == proc.pid 的整个进程组发送信号（默认 SIGKILL 强杀，确保超时/取消后不遗留后台编译或测试孤儿）。
    # 忽略 ProcessLookupError（进程组恰好已先一步退出，经典竞态）与 PermissionError（极少数权限边界）。
    try:
        os.killpg(proc.pid, signal.SIGKILL if sig is None else sig)
    except (ProcessLookupError, PermissionError):
        pass


# ---- advisory locks ------------------------------------------------------------------------------------------------ #
def can_lock() -> bool:
    return True


def lock(f: Any, exclusive: bool = True, blocking: bool = True) -> None:
    # 刻意选用 `fcntl.flock`（BSD 文件锁）而非 `fcntl.lockf`（POSIX fcntl 锁）：
    #   - POSIX fcntl 锁有一个臭名昭著的陷阱：同一进程内只要关闭了指向同一 inode 的任意一个 fd，该进程持有的
    #     所有锁都会被内核静默释放；
    #   - `flock` 绑定在打开文件描述体（open file description）上，互不误伤，且进程崩溃时内核自动释放锁。
    # 调用方包括：auth.py（阻塞排他锁保护 auth.json 读写）与 agent.py（非阻塞排他锁抢占 session.lock，
    # 抢锁失败立刻抛出 BlockingIOError 进而转为 SessionBusy，阻断双进程并发写同一会话）。
    fd = f if isinstance(f, int) else f.fileno()
    fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB))


def unlock(f: Any) -> None:
    fd = f if isinstance(f, int) else f.fileno()
    fcntl.flock(fd, fcntl.LOCK_UN)


def session_lock_path(session_dir: Path, home: Path) -> Path:
    # 独立于 transcript.json / meta.json 的专属锁文件：因为状态 JSON 均通过 `os.replace` 原子换 inode 写入，
    # 若直接锁 JSON 文件，换完 inode 后并发进程锁的是不同 inode，互斥会彻底失效；锁文件自身永不替换。
    return session_dir / ".state" / "session.lock"


# ---- files & processes --------------------------------------------------------------------------------------------- #
def is_link(path: Path) -> bool:
    # 供 imagefiles.py 防符号链接目录/文件穿越攻击，以及 cli.py 统计目录体积时避免顺着软链重复计算。
    return path.is_symlink()


def replace(src: Any, dst: Any) -> None:
    # POSIX 同挂载点内为原子 rename(2)，确保并发读者永不看到写到一半的 JSON 或图片快照。
    os.replace(src, dst)


def read_bytes(path: Any) -> bytes:
    return Path(path).read_bytes()


def read_text(path: Any) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_command(raw: str) -> list[str]:
    # 供 repl.py 解析 `$EDITOR` 等带参数的用户命令字符串（如 `code --wait`），按 POSIX shell 引号规则切分。
    return shlex.split(raw)


def resolve_command(argv: list[str]) -> list[str]:
    # POSIX 上内核/execvp 直接处理 shebang 与 PATH 查找，无需 Windows 的 .cmd/.bat/PATHEXT 预解析，直接透传。
    return argv


def popen_detached(argv: Any, **kwargs: Any) -> "subprocess.Popen[Any]":
    """Start a process in its own session so it outlives the caller and its terminal."""
    # 用于 `mcp.py` 拉起常驻后台的持久化 MCP 守护进程：进入独立会话后，当父 CLI 退出或用户关闭终端发送 SIGHUP 时，
    # 守护进程不会跟着死掉，能持续为后续会话复用 MCP 工具连接。
    kwargs.setdefault("start_new_session", True)
    return subprocess.Popen(argv, **kwargs)


def abort_socket(sock: Any) -> None:
    """Wake a thread blocked on sock in connect, handshake, or read."""
    # 关键的跨线程取消原语（被 agent.py / providers.py 的 _SocketTracker 与 _StallWatch 调用）：
    # 为什么必须先 `shutdown(SHUT_RDWR)` 而不能只调 `close()`？
    #   在 Linux/macOS 多线程进程中，仅从另一线程调用 `sock.close()` 往往无法立刻唤醒正阻塞在内核 `recv()`
    #   或 TLS 握手里的工作线程（socket 引用计数尚被阻塞调用持有），线程会继续干等到几十秒甚至半小时超时；
    #   而 `shutdown(SHUT_RDWR)` 直接在内核协议栈终止双向收发，立即唤醒阻塞线程返回 EOF 或抛 OSError。
    # 若 socket 尚未完成连接（导致 shutdown 抛 ENOTCONN 等 OSError），则回落到 `close()` 兜底释放句柄。
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        try:
            sock.close()
        except OSError:
            pass
