"""POSIX OS primitives for Freehand: bash lookup, process-group lifecycle, advisory file locks, and file replacement.

Standard library only, Python 3.9 (see agent.py). Keeps the upstream osutil interface so call sites stay unchanged.
"""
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

WINDOWS = False
BASH_ENV = "FREEHAND_BASH"
NO_BASH = "neither bash nor sh found on PATH"
COMMAND_ENV = "__FREEHAND_COMMAND"


# ---- bash ---------------------------------------------------------------------------------------------------------- #
def find_bash() -> str | None:
    """The shell commands run in, or None when there is none."""
    return shutil.which("bash") or shutil.which("sh")


def bash_env(env: dict[str, str]) -> dict[str, str]:
    return env


def bash_argv(shell: str, command: str, env: dict[str, str], login: bool = True) -> list[str]:
    return [shell, "-lc" if login else "-c", command]


# ---- a command and everything it starts ---------------------------------------------------------------------------- #
def popen(argv: Any, **kwargs: Any) -> "subprocess.Popen[Any]":
    """subprocess.Popen in a new session so kill_tree() can signal the entire process group."""
    kwargs.setdefault("start_new_session", True)
    return subprocess.Popen(argv, **kwargs)


def wait(proc: Any, timeout: float | None = None) -> int:
    return proc.wait(timeout=timeout)


def kill_tree(proc: Any, sig: int | None = None) -> None:
    """Signal the command started with popen() and everything in its process group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL if sig is None else sig)
    except (ProcessLookupError, PermissionError):
        pass


# ---- advisory locks ------------------------------------------------------------------------------------------------ #
def can_lock() -> bool:
    return True


def lock(f: Any, exclusive: bool = True, blocking: bool = True) -> None:
    fd = f if isinstance(f, int) else f.fileno()
    fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB))


def unlock(f: Any) -> None:
    fd = f if isinstance(f, int) else f.fileno()
    fcntl.flock(fd, fcntl.LOCK_UN)


def session_lock_path(session_dir: Path, home: Path) -> Path:
    return session_dir / ".state" / "session.lock"


# ---- files & processes --------------------------------------------------------------------------------------------- #
def is_link(path: Path) -> bool:
    return path.is_symlink()


def replace(src: Any, dst: Any) -> None:
    os.replace(src, dst)


def read_bytes(path: Any) -> bytes:
    return Path(path).read_bytes()


def read_text(path: Any) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_command(raw: str) -> list[str]:
    return shlex.split(raw)


def resolve_command(argv: list[str]) -> list[str]:
    return argv


def popen_detached(argv: Any, **kwargs: Any) -> "subprocess.Popen[Any]":
    """Start a process in its own session so it outlives the caller and its terminal."""
    kwargs.setdefault("start_new_session", True)
    return subprocess.Popen(argv, **kwargs)


def abort_socket(sock: Any) -> None:
    """Wake a thread blocked on sock in connect, handshake, or read."""
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        try:
            sock.close()
        except OSError:
            pass
