"""Human-side lifecycle hooks, configured only in ~/.freehand/config.json (never from a repository).

Hooks let the person wire notifications, audit logs or policy checks without changing the model's tools or prompt:

    {"hooks": {
        "pre_bash":  [{"command": "~/.freehand/hooks/check.sh", "timeout_s": 10}],
        "post_bash": ["~/.freehand/hooks/log.sh"],
        "post_turn": ["~/.freehand/hooks/notify.sh"]
    }}

Each hook receives a JSON event object on stdin. A non-zero exit from `pre_bash` blocks the command and returns its
stderr (or stdout) to the model as the refusal reason; other hooks are observational and never fail a turn.
Freehand waits for the hook command itself; processes it starts in the background keep running after it exits.
"""
from __future__ import annotations

# ======================================================================================================================
# 模块导读：hooks.py —— 用户侧生命周期钩子（Lifecycle Hooks）执行引擎
# ======================================================================================================================
# 【模块定位】
#   在不修改模型工具集（FreeHand 始终只暴露 bash）和系统提示词的前提下，允许用户在关键生命周期节点挂载外部
#   shell 脚本，实现命令审批/拦截策略（如禁止 rm -rf、审计危险操作）、执行日志记录或桌面/IM 通知。
#
# 【上下游调用关系】
#   - 上游调用方：
#       1. `repl.py`：在会话启动时调用 `attach(agent, session_dir, cwd)` 挂载 bash 前后钩子并触发
#          `on_session_start`；在每轮对话结束后调用 `run_event("post_turn", ...)`；在会话退出时调用
#          `run_event("on_session_end", ...)`。
#       2. `runtime/agent.py`：仅在 bash 执行前后检查可选回调属性 `self.pre_bash_hook` / `self.post_bash_hook`，
#          完全不反向 import 本模块。
#   - 下游依赖：
#       1. `session.load_settings()`：读取用户全局 `~/.freehand/config.json`。
#       2. `runtime/osutil`：跨平台 shell 启动封装（Windows 找 bash / POSIX 走系统 shell）。
#
# 【核心安全与工程不变式】
#   1. 用户独占信任边界（User-only Security Boundary）：
#      钩子配置**只**从 `$FREEHAND_HOME/config.json` 读取，绝不从项目仓库加载。若允许仓库定义 hooks，用户只要
#      clone 并打开一个恶意项目，就会在 `on_session_start` 或 `pre_bash` 静默执行攻击者任意代码。
#   2. 阻断型（Fail-Closed）与观测型（Fail-Open）严格区分：
#      - `pre_bash` 以 `blocking=True` 执行：脚本非零退出、超时或无法启动都会**拒绝执行**该 bash 命令，并把
#        stderr/stdout 作为拒绝理由回传给模型（安全门禁绝不在自身故障时放行）。
#      - 其余 4 个事件（`on_session_start` / `on_session_end` / `post_bash` / `post_turn`）均为观测型
#        （`blocking=False`），任何异常或超时都静默跳过，绝不阻断或拖垮正常对话。
#   3. TemporaryFile 替代 subprocess.PIPE（防后台子进程卡死 EOF）：
#      用户编写通知/上报钩子时常在脚本里后台派生任务（如 `curl ... &`）。若使用管道捕获输出，子进程继承管道写端
#      导致主脚本退出后管道仍未 EOF，`subprocess.run` 会死等直到 timeout；改用匿名临时文件后，只要 hook 主进程
#      退出即立即返回，后台子进程可继续运行。
#   4. 依赖反转解耦 `runtime/`：
#      `runtime/` 是可独立拷入任务容器的最小内核，不应依赖外层 hooks；通过 `attach()` 注入回调函数解耦。
#
# 【阅读顺序与扩展切入点】
#   常量与事件表 -> configured() 配置归一化 -> _run_shell_json() 安全子进程执行 -> run_event() 编排 -> attach() 装配。
#   若要新增生命周期事件（如 `pre_turn`），只需在 `EVENTS` 注册并在对应调度点调用 `run_event()`。
# ======================================================================================================================

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from freehand import session
from freehand.runtime import osutil

# 支持的全部 5 个生命周期事件：仅 pre_bash 具备阻断能力，其余 4 个均为纯观测通知型。
EVENTS = ("on_session_start", "on_session_end", "pre_bash", "post_bash", "post_turn")
# 默认单钩子超时 15s；硬上限 120s，防止用户误配超大超时值导致一次钩子卡死整个交互会话。
DEFAULT_TIMEOUT_S = 15.0
MAX_TIMEOUT_S = 120.0


# 容错解析并钳制超时时间到 [minimum, MAX_TIMEOUT_S]：非法字符串/None 回退默认值，极小值钳到 1s 避免瞬时误超时。
def _clamp_timeout(raw: Any, default: float = DEFAULT_TIMEOUT_S, *, minimum: float = 1.0) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(value, MAX_TIMEOUT_S))


# 从用户全局 config.json 读取并归一化指定事件的钩子列表。
# - 安全边界：只查 session.load_settings()（即 ~/.freehand/config.json），不接受项目目录覆写；
# - 容错性：使用 load_settings() 而非 read_settings()，避免会话运行中配置文件临时改坏导致主流程崩溃；
# - 语法糖兼容：支持单条字符串、单条对象或混合列表，自动过滤空白命令和非法结构。
def configured(event: str) -> list[dict[str, Any]]:
    """Hook specs for *event* from user config.json: [{"command": str, "timeout_s": float}, ...]."""
    raw = session.load_settings().get("hooks")
    if not isinstance(raw, dict):
        return []
    entries = raw.get(event)
    if isinstance(entries, (str, dict)):
        entries = [entries]
    if not isinstance(entries, list):
        return []
    out: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, str) and item.strip():
            out.append({"command": item.strip(), "timeout_s": DEFAULT_TIMEOUT_S})
        elif isinstance(item, dict) and isinstance(item.get("command"), str) and item["command"].strip():
            t = _clamp_timeout(item.get("timeout_s", DEFAULT_TIMEOUT_S), DEFAULT_TIMEOUT_S)
            out.append({"command": item["command"].strip(), "timeout_s": t})
    return out


# 从临时文件头部安全读取最多 64 KiB 文本。
# 限制读取上限可防止喧闹的钩子脚本输出几十 MB 日志撑爆内存；errors="replace" 防止非 UTF-8 字节引发解码异常。
def _read_stream(stream: Any, *, strip: bool = True) -> str:
    """Read up to 64 KiB from a temporary file stream."""
    try:
        stream.seek(0)
        text = stream.read(64 * 1024).decode("utf-8", "replace")
        return text.strip() if strip else text
    except OSError:
        return ""


# 执行单条钩子命令的核心函数：以 JSON 行传入 stdin，并收集退出码、stdout 与 stderr。
#
# 【关键设计动机：为什么用 TemporaryFile 而不用 subprocess.PIPE？】
#   在 Unix/Windows 中，若用 `subprocess.run(..., capture_output=True)`（底层即 PIPE），Python 的 communicate()
#   会持续读取管道直到收到 EOF。如果钩子脚本里启动了后台进程（例如 `notify-send ... &` 或后台 curl 上报日志）
#   且没有显式重定向 fd 1/2，后台子进程会继承管道写端句柄——哪怕钩子主进程 10ms 就退出了，管道依然没有 EOF，
#   父进程会被死死卡住直到触发 timeout_s！
#   改用普通匿名临时文件（unlinked tempfile）后，`subprocess.run` 只通过 `waitpid` 等待钩子主进程本身退出，
#   不会因为后台子进程还握着文件描述符而阻塞，同时主进程已写出的输出也能完整读回。
def _run_shell_json(command: str, payload: dict[str, Any], timeout_s: float,
                    cwd: Path | None = None) -> tuple[int, str, str]:
    """Run *command* with *payload* JSON on stdin via temporary files so background children never stall EOF."""
    env = None
    argv: str | list[str] = command
    if osutil.WINDOWS:
        bash = osutil.find_bash()
        if not bash:
            raise OSError(osutil.NO_BASH)
        env = dict(os.environ)
        # Windows 下借用 Git Bash 执行（login=False 跳过慢速 login profile 初始化，保证高频钩子低延迟）。
        argv = osutil.bash_argv(bash, command, env, login=False)
    body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    # Files, not pipes: run() waits for EOF on captured pipes, which a background process the hook started
    # keeps open long after the hook itself exited, so the hook would be waited on until its timeout.
    # 注意：下面三行使用反斜杠续行；stdin 写入 JSON 后必须 seek(0) 回到文件头，否则子进程读到的是 EOF。
    with tempfile.TemporaryFile() as stdin, \
            tempfile.TemporaryFile() as stdout, \
            tempfile.TemporaryFile() as stderr:
        stdin.write(body)
        stdin.seek(0)
        # POSIX 侧 `shell=True` 以支持用户命令里的 `~`、管道和环境变量；`CREATE_NO_WINDOW` 避免 Windows 弹窗闪烁；
        # 仅当 cwd 仍存在且是目录时传入，防止会话期间工作目录被删导致所有后续钩子直接抛 FileNotFoundError。
        done = subprocess.run(
            argv, shell=not osutil.WINDOWS, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=timeout_s, cwd=str(cwd) if cwd and cwd.is_dir() else None,
        )
        # stderr 做 strip 便于直接拼成简洁的拒绝提示；stdout 保留原样，由调用方按需 strip。
        return done.returncode, _read_stream(stdout, strip=False), _read_stream(stderr, strip=True)


# 按配置顺序串行执行某个事件关联的所有钩子。
# - 统一在 JSON 载荷中注入 `"event"` 字段，方便用户用同一个分发脚本处理多种生命周期事件；
# - blocking=True（当前仅 pre_bash）：严格 fail-closed + 短路语义。只要任一钩子非零退出、超时或启动失败，
#   立即停止执行后续钩子并返回拒绝原因（优先 stderr，回退 stdout，上限 1000 字符以免灌爆模型上下文）；
# - blocking=False（观测型钩子）：单条失败或超时仅跳过并继续执行下一条，绝不向调用方抛异常。
def run_event(event: str, payload: dict[str, Any], cwd: Path | None = None, *, blocking: bool = False) -> str | None:
    """Run all configured hooks for *event*. When *blocking* is True, the first non-zero exit returns its reason."""
    specs = configured(event)
    if not specs:
        return None
    full_payload = {"event": event, **payload}
    for spec in specs:
        try:
            returncode, out, err = _run_shell_json(spec["command"], full_payload, spec["timeout_s"], cwd=cwd)
            # 遵循 Unix 惯例优先取 stderr 作为策略拒绝理由；部分简单脚本会 print 到 stdout，故做回退并截断。
            reason = (err or out.strip())[:1000] if blocking and returncode != 0 else ""
        except subprocess.TimeoutExpired:
            # 阻断型钩子超时必须拒绝执行（fail-closed），避免安全检查超时变成绕过口。
            if blocking:
                return f"hook timed out after {spec['timeout_s']:g}s"
            continue
        except OSError as exc:
            # 脚本缺失或无执行权限在阻断模式下同样拒绝执行，提醒用户修复策略脚本而非静默放行。
            if blocking:
                return f"hook could not run ({exc})"
            continue
        if blocking and returncode != 0:
            return reason or f"hook exited with status {returncode}"
    return None


# 将用户钩子装配到 Agent 实例上，并立即触发一次 `on_session_start`。
#
# 【架构解耦意图】
#   `runtime/agent.py` 需要保持独立可移植（可单独拷贝进容器运行），因此不能 import 外层的 `hooks.py` 或
#   `session.py`。Agent 仅暴露两个默认值为 None 的函数槽位（`pre_bash_hook` / `post_bash_hook`），由外层在创建
#   或恢复会话后通过本函数注入闭包。`post_turn` 和 `on_session_end` 则由会话主循环 `repl.py` 直接调用 `run_event`。
def attach(agent: Any, session_dir: Path, cwd: Path) -> None:
    """Wire user hooks onto *agent* without making runtime/ depend on hooks.py."""
    sid = session_dir.name

    # pre_bash：阻断型回调；返回非空字符串时 Agent 会取消执行该 bash 命令并将字符串回传给模型。
    def pre_bash(command: str) -> str | None:
        return run_event("pre_bash", {"session": sid, "cwd": str(cwd), "command": command}, cwd=cwd, blocking=True)

    # post_bash：观测型回调；记录命令、退出码与耗时（保留毫秒精度），执行失败不影响 Agent 状态。
    def post_bash(command: str, exit_code: int, duration_s: float) -> None:
        run_event("post_bash", {"session": sid, "cwd": str(cwd), "command": command, "exit_code": exit_code,
                                "duration_s": round(duration_s, 3)}, cwd=cwd, blocking=False)

    agent.pre_bash_hook = pre_bash
    agent.post_bash_hook = post_bash
    run_event("on_session_start", {"session": sid, "cwd": str(cwd)}, cwd=cwd, blocking=False)
