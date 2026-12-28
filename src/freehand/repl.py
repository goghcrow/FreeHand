"""Minimal stdlib runner: headless (-p), JSONL events (--json), and a plain line-based REPL."""

# ================================================================================================
# 模块导读：纯标准库运行外壳与事件渲染层（freehand/repl.py）
#
# 1. 模块定位与“为什么去掉重型 TUI”：
#    在 `kernel` 分支中，Freehand 刻意移除了 `rich` / `prompt_toolkit` 等重型终端 UI 依赖，
#    用本模块 ~380 行纯标准库代码承担全部运行期交互：
#    - 零第三方 UI 依赖、无全屏重绘、无光标控制与异步终端状态机，代码一眼可读、极易魔改；
#    - 原生兼容管道、CI、子进程编排器以及极简终端（甚至无 readline 的环境）。
#    本模块将底层 `runtime.agent.Agent` 的观测事件（observer callback）适配成两种输出协议
#    （`JsonEvents` 与 `PlainRenderer`），并提供无头执行（`run_headless`）与行式 REPL
#    （`run_repl`）两个入口。
#
# 2. 上下游调用关系：
#    - 上游调用方：`cli.py::run_print` -> `run_headless()`；`cli.py::run_interactive` -> `run_repl()`；
#      同时 `cli.py` 引用 `repl.COMMANDS` 作为 `usercommands.expand(..., taken=COMMANDS)` 的保留名表。
#    - 下游依赖：`runtime.agent.Agent`（核心推理与工具执行循环）、`session`（会话创建/分叉/恢复/
#      路由/上下文注入）、`hooks`（宿主机生命周期钩子）、`usercommands`（消息型斜杠展开）、
#      `calltrace`（调用追踪统计与清理）、`providers` / `auth` / `osutil`。
#
# 3. 核心设计不变式（Invariants）：
#    - [NDJSON 协议契约] `freehand -p --json` 模式下，stdout 只输出单行合法 JSON 事件：首行必为
#      `type="session"`（带 `schema: 1`），末行必为 `type="result"`（即使启动失败或 Ctrl-C 中断），
#      所有人工提示与警告走 stderr，避免破坏下游 JSONL 解析器。
#    - [stdout/stderr 分离] 非 JSON 的 headless 模式将工具过程打印到 stderr、关闭正文流式输出，
#      把干净的最终回答留给 `cli.py` 写往 stdout，确保 `ans=$(freehand -p "...")` 可直接管道消费。
#    - [恢复会话协议不可漂移] 已有会话的 `transcript.json` 绑定特定 API 格式，恢复时必须忽略
#      `--provider`/`--api-base`/`--api-key-env` 覆写；真正跨 API 切模型只能通过 `/model` 经
#      `agent.switch_api()` 做 transcript 格式转换。
#    - [无垃圾空会话] 未产生任何消息与模型调用的空会话在 `/new`、`/resume` 或退出时通过
#      `_discard_unused()` 静默回收，避免 `~/.freehand/sessions/` 与 `trace/` 堆积空目录。
#
# 4. 推荐阅读顺序 & 定制切入点：
#    `JSON_SCHEMA` / `COMMANDS` -> `JsonEvents`（扩展机器协议）-> `PlainRenderer`（定制终端输出）
#    -> `run_headless`（CI/脚本集成逻辑）-> `_open_session` / `_discard_unused`
#    -> `run_repl`（新增 `/` 控制命令或自定义交互体验）。
# ================================================================================================

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from freehand import __version__, hooks, session, usercommands
from freehand.runtime import auth, calltrace, osutil, providers
from freehand.runtime.agent import Agent, Cancelled, SessionBusy

# NDJSON 协议版本号：随 `type="session"` 首事件输出，供外部编排器（CI/父 Agent/评测框架）
# 校验事件 schema 兼容性；若对字段做破坏性变更需递增此号。
JSON_SCHEMA = 1

# REPL 控制型内建命令注册表。
# 该字典同时作为 `usercommands.expand(..., taken=COMMANDS)` 的黑名单，确保项目仓库或用户目录里的
# `.md` 命令与 skill 永远无法遮蔽这 10 个核心控制命令。
COMMANDS: dict[str, str] = {
    "/new": "start a new session in this directory",
    "/resume": "switch to an earlier session (`/resume [ID]`)",
    "/fork": "copy this session into a new one and continue there",
    "/model": "show or switch the model (`/model [MODEL]`)",
    "/effort": "show or switch reasoning effort (`/effort [LEVEL]`)",
    "/context": "open transcript.json in $EDITOR and reload edits",
    "/status": "show session, provider, model, context and cost",
    "/trace": "show call trace summary for this session",
    "/help": "list commands",
    "/quit": "exit (also /exit or Ctrl-D)",
}
# 常见交互习惯别名映射：在命令分发前归一化到主命令名，保持 handle_command 分支单一。
ALIASES = {"/exit": "/quit", "/clear": "/new", "/branch": "/fork"}


# 机器可读事件观察器：实现 `Agent.observer` 回调协议，把运行期内部事件转成逐行 NDJSON。
# 供 `freehand -p --json` 使用，使外部编排器可以流式感知模型输出、工具调用、上下文编辑与重试。
class JsonEvents:
    """`freehand -p --json`: one JSON object per line on stdout for what the agent does."""

    # 将底层统一流事件名（沿用 OpenAI Responses 命名）收敛成稳定的对外事件类型。
    STREAM = {"response.output_text.delta": "text", "response.reasoning_summary_text.delta": "reasoning"}

    def __init__(self, out: Any) -> None:
        self.out = out

    # 每次写入后立即 flush：管道重定向场景下 Python 默认启用块缓冲，不 flush 会导致父进程
    # 实时读取 stdout 时卡住直到进程结束或缓冲区满。
    def emit(self, obj: dict[str, Any]) -> None:
        self.out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.out.flush()

    # `Agent.observe(kind, **data)` 回调入口：仅透出稳定的公共协议事件，屏蔽无关内部细节。
    def __call__(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "stream":
            name = self.STREAM.get(data["event"])
            if name:
                self.emit({"type": name, "delta": data["data"].get("delta", "")})
        elif kind == "model_call":
            self.emit({"type": "model_call", "turn": data.get("turn")})
        elif kind == "tool_start":
            self.emit({"type": "tool_start", "name": data["name"], "args": data["args"]})
        elif kind == "tool_end":
            self.emit({"type": "tool_end", "name": data["name"], "result": str(data["result"])})
        elif kind == "transcript_edit":
            # 对外契约命名为 `context_edit`（对应用户的“上下文编辑”概念，而非内部文件名 transcript）。
            self.emit({"type": "context_edit", **{k: v for k, v in data.items()}})
        elif kind in ("retry", "transport_fallback"):
            self.emit({"type": kind, **data})

    # 与 PlainRenderer 保持鸭子类型接口一致（NDJSON 每条自带换行，无需补行尾）。
    def finish_line(self) -> None:
        pass


# 纯文本事件观察器：不输出任何 ANSI 颜色或光标控制码，确保在普通终端、CI 日志、重定向文件
# 或非 TTY 管道中均保持干净可读。
class PlainRenderer:
    """Minimal plain-text observer with zero terminal control sequences."""

    def __init__(self, out: Any = None, *, stream_text: bool = True) -> None:
        self.out = out or sys.stderr
        # 交互式 REPL 设为 True（实时流式打印回复到 stdout）；
        # 非 JSON 的 headless 模式设为 False（stderr 只打工具轨迹，最终结果留给 stdout 统一输出）。
        self.stream_text = stream_text
        # 记录当前光标是否停在流式正文的行中（未输出换行），防止工具日志粘在模型回复同一行末尾。
        self._inline = False

    def finish_line(self) -> None:
        if self._inline:
            self.out.write("\n")
            self.out.flush()
            self._inline = False

    # 所有结构化状态行统一经此方法输出：先收尾可能未换行的流式正文，再独占一行立即刷出。
    def _say(self, line: str) -> None:
        self.finish_line()
        self.out.write(line + "\n")
        self.out.flush()

    def __call__(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "stream":
            if self.stream_text and data.get("event") == "response.output_text.delta":
                delta = str((data.get("data") or {}).get("delta") or "")
                if delta:
                    self.out.write(delta)
                    self.out.flush()
                    self._inline = not delta.endswith("\n")
        elif kind == "tool_start":
            name = data.get("name")
            args = data.get("args") or {}
            if name == "bash":
                # Freehand 唯一的工具就是 bash：多行脚本只摘首行前 120 字加省略号，避免刷屏。
                cmd = str(args.get("command") or "").strip().splitlines()
                head = cmd[0][:120] + (" …" if len(cmd) > 1 or len(cmd[0]) > 120 else "") if cmd else ""
                self._say(f"[bash] $ {head}")
            else:
                self._say(f"[{name}] {json.dumps(args, ensure_ascii=False)[:120]}")
        elif kind == "tool_end":
            # 工具结果同样压缩为“首行预览 + 剩余行数”，完整输出已由模型消费并保存在 transcript/log 中。
            text = str(data.get("result") or "").strip()
            lines = text.splitlines()
            first = lines[0][:120] if lines else "(empty)"
            extra = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
            self._say(f"  -> {first}{extra}")
        elif kind == "transcript_edit":
            before, after = data.get("before"), data.get("after")
            self._say(f"[context] edited ({before} -> {after} items)")
        elif kind == "retry":
            self._say(f"[retry] {data.get('reason')} (waiting {data.get('wait_s')}s)")
        elif kind == "transport_fallback":
            self._say(f"[transport] {data.get('message')}")
        elif kind == "error":
            self._say(f"[error] {data.get('message') or data}")


# 构造单行状态摘要：供 REPL 启动横幅、`/status`、`/model` 及 headless 结束尾注复用。
# 当自定义端点或未知模型无法计算单价时（`cost_known=False`），刻意隐藏美元金额而非显示误导性的 $0.00。
def status_text(agent: Agent) -> str:
    m, cfg = agent.meta, agent.cfg
    cost = f" · ${m['cost_usd']:.2f}" if m.get("cost_known", True) else ""
    win = f" / {int(cfg['context_window']):,}" if cfg.get("context_window") else ""
    return (f"{cfg.get('provider')} · {cfg.get('model')} ({cfg.get('reasoning_effort')}) · "
            f"turn {m.get('turn', 0)} · ctx {m.get('last_context_tokens', 0):,}{win}{cost}")


# 无头执行入口（服务 `freehand -p` 与 `freehand -p --json`），统一承载两种运行形态：
# 1) `message is None`：全新无头会话，任务正文已由 `cli.run_print` 写入 `<session_dir>/task.md`，
#    走 `agent.run()`（内部持锁、读 task.md、跑到终态并写 `log/result.md`）；
# 2) `message is not None`：`-c` / `--resume` 续聊，走 `agent.start()` + 覆写参数 + 凭据复查 +
#    斜杠展开 + `agent.submit(..., interactive=False)`。
# 返回 `(exit_code, final_summary)`：`--json` 模式下最终结果已作为 `result` 事件写出，summary 返回空串。
def run_headless(session_dir: Path, *, json_out: Any = None, message: str | None = None,
                 overrides: dict[str, Any] | None = None) -> tuple[int, str]:
    """Run a session without interactive input: one task.md or one follow-up message."""
    agent = Agent(session_dir)
    # 关闭 Agent 默认的原始 stderr 日志，统一由下面的 renderer 按协议格式化输出。
    agent.log_to_stderr = False
    # 从会话自身的 config.json 恢复工作目录，而非盲取当前 `Path.cwd()`：
    # 这样跨目录执行 `freehand --resume <id> -p "..."` 时，hooks 与项目斜杠命令仍作用于原项目目录。
    try:
        saved_cfg = json.loads(osutil.read_text(session_dir / "config.json"))
    except (OSError, ValueError):
        saved_cfg = {}
    workdir = Path((saved_cfg.get("workdir") if isinstance(saved_cfg, dict) else None) or Path.cwd())
    # 挂接用户全局 hooks（pre_bash/post_bash），并在此刻触发 `on_session_start`。
    hooks.attach(agent, session_dir, workdir)
    renderer: Any = JsonEvents(json_out) if json_out is not None else PlainRenderer(sys.stderr, stream_text=False)
    agent.observer = renderer
    if json_out is not None:
        # 协议首包：无论后续成功、被锁拒绝还是中断，编排器都能第一时间拿到 session ID、路径与 schema 版本。
        renderer.emit({"type": "session", "schema": JSON_SCHEMA, "id": session_dir.name, "path": str(session_dir),
                       "version": __version__, "resumed": message is not None})
    # 单元素可变列表充当闭包里的布尔标记（比 nonlocal 更紧凑），用于防止 Ctrl-C 清理逻辑执行两次。
    tidied: list[bool] = []

    # 启动/前置阶段错误统一出口（返回码 2 区分于模型/工具运行失败的 1），保证 `--json` 必有收尾 `result`。
    def startup_error(problem: str, code: str) -> tuple[int, str]:
        print(problem, file=sys.stderr)
        if json_out is not None:
            renderer.emit({"type": "result", "status": "error", "summary": problem, "session": str(session_dir),
                           "error_code": code})
        return 2, ""

    # Ctrl-C 优雅收尾：补齐未闭合 tool_call 的中断占位结果（`agent.interrupted()`）并落盘最终状态
    # （`agent.finish()`），避免 transcript 残留悬空 tool_call 导致下次恢复会话时被 API 拒收。
    def stopped() -> None:
        tidied.append(True)
        renderer.finish_line()
        agent.interrupted()
        agent.finish("interrupted", "interrupted by the user")

    try:
        if message is None:
            # 路径 A：新任务（task.md）。`agent.run()` 内部获取 `_session_lock()` 但不捕获 KeyboardInterrupt，
            # 因此 Ctrl-C 会直接落到下方 `except KeyboardInterrupt` 触发 `stopped()`。
            rc = agent.run()
            status, summary = str(agent.meta["status"]), agent.meta.get("finish_summary")
        else:
            # 路径 B：续聊（-c / --resume）。显式加载状态并应用本轮允许的覆写参数（如 --model / --effort）。
            agent.start()
            session.apply_run_overrides(agent.cfg, overrides or {})
            problem = session.credentials_problem(agent.cfg)
            if problem:
                return startup_error(problem, "credentials")
            # 信任边界沿用会话创建时写入 config.json 的 `project_instructions`，不在续聊时擅自提权。
            trusted = agent.cfg.get("project_instructions", True) is not False
            message = usercommands.expand(workdir, message, project=trusted, taken=COMMANDS) or message
            # 把 `stopped` 作为 `on_cancel` 传入 `agent.submit`：这样 Ctrl-C 发生在 turn 中时，
            # `stopped()` 会在**仍持有 `_session_lock()`** 时落盘，杜绝并发进程抢先覆写 transcript 的竞态；
            # 之后 `submit()` 重新抛出 KeyboardInterrupt，外层因 `tidied` 已置位而不再重复清理。
            status, summary = agent.submit(message, on_cancel=stopped, interactive=False)
            rc = 1 if status in ("error", "stopped_usage_limit") else 0
    except SessionBusy as exc:
        # 另一个 Freehand 进程正占用该会话的 `.state/session.lock`，拒绝并发写坏历史记录。
        return startup_error(str(exc), "session_busy")
    except KeyboardInterrupt:
        if not tidied:
            stopped()
        # 遵循 POSIX 惯例：被 SIGINT(2) 终止返回 128 + 2 = 130。
        if json_out is None:
            return 130, ""
        # `--json` 模式即使被中断也要走到下方发出终结 `result` 事件，确保事件流闭合。
        rc, status, summary = 130, "interrupted", agent.meta["finish_summary"]
    else:
        renderer.finish_line()
    meta = agent.meta
    if json_out is not None:
        renderer.emit({"type": "result", "status": status, "summary": summary,
                       "session": str(session_dir), "model": agent.cfg.get("model"),
                       "usage": {k: meta.get(k) for k in ("model_calls", "tool_calls", "input_tokens", "cached_tokens",
                                                          "cache_write_tokens", "output_tokens", "cost_usd")}})
        return rc, ""
    print(f"{status_text(agent)} · {status} · session {session_dir}", file=sys.stderr)
    return rc, str(summary or "")


# 交互式 REPL 打开/切换会话的统一装配器：绑定观察器、挂接 hooks、加载磁盘状态，并过滤非法覆写。
def _open_session(session_dir: Path, cwd: Path, renderer: PlainRenderer,
                  overrides: dict[str, Any] | None = None, *, resumed: bool = False) -> Agent:
    agent = Agent(session_dir)
    agent.log_to_stderr = False
    agent.observer = renderer
    hooks.attach(agent, session_dir, cwd)
    agent.start()
    if resumed and overrides:
        # 关键约束：恢复旧会话时禁止通过 CLI 标志强改 provider / api_base / api_key_env。
        # 因为 `transcript.json` 的 item 结构与原 API 协议强绑定，强行切端点会导致线协议反序列化失败；
        # 真正需要跨 API 切换时应进入 REPL 后在 gateway 下用 `/model` 触发 `agent.switch_api()` 转换。
        bound = [k for k in ("provider", "api_base", "api_key_env") if k in overrides]
        if bound:
            print(f"Ignored for a resumed session: {', '.join('--' + k.replace('_', '-') for k in bound)}.",
                  file=sys.stderr)
        session.apply_run_overrides(agent.cfg, {k: v for k, v in overrides.items() if k not in bound})
    return agent


# 回收从未真正使用过的空壳会话（零消息且零模型调用），同时清理其配套 trace 目录。
# 触发时机：用户在首轮提问前就执行 `/new`、`/resume` 或直接 `/quit`/Ctrl-D 退出，
# 防止每次误打开 Freehand 都在 `~/.freehand/sessions/` 留下大量空目录污染会话列表。
def _discard_unused(agent: Agent) -> None:
    if not agent.items and not agent.meta.get("model_calls"):
        shutil.rmtree(agent.h, ignore_errors=True)
        shutil.rmtree(calltrace.trace_dir(agent.h), ignore_errors=True)


# 极简行式交互 REPL 主循环：基于标准库 `input()` + 可选 `readline` 历史持久化。
# 参数 `first` 支持 `freehand "fix this bug"` 形式直接带入首条提问并立刻启动第一轮推理。
def run_repl(session_dir: Path, cwd: Path, *, first: str | None = None,
             overrides: dict[str, Any] | None = None, resumed: bool = False) -> int:
    """Minimal line-based interactive REPL over stdlib input()/readline."""
    # 尽最大努力启用 GNU/BSD readline（行编辑、上下键历史）；Windows 或裁剪构建缺失时静默降级。
    readline: Any = None
    history_path = auth.home() / "history"
    with contextlib.suppress(ImportError, OSError):
        import readline as _readline
        readline = _readline
        if history_path.exists():
            readline.read_history_file(str(history_path))

    renderer = PlainRenderer(sys.stdout, stream_text=True)
    agent = _open_session(session_dir, cwd, renderer, overrides, resumed=resumed)
    print(f"Freehand {__version__} (kernel) · {status_text(agent)} · session {agent.h.name}")
    print("Type a message, or /help for commands.")

    # 读取当前会话冻结的目录信任状态（新建会话由 `session.create` 写入，恢复会话沿用其创建时决策）。
    def trusted() -> bool:
        return agent.cfg.get("project_instructions", True) is not False

    # 分发 10 个内建 `/` 控制命令，返回 `(should_exit, active_agent)`（`/new`、`/fork`、`/resume`
    # 会替换为新装配的 Agent 实例）。
    def handle_command(raw: str) -> tuple[bool, Agent]:
        parts = raw.strip().split(None, 1)
        cmd = ALIASES.get(parts[0], parts[0])
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd == "/quit":
            return True, agent
        if cmd == "/help":
            for name, desc in COMMANDS.items():
                print(f"  {name:<10} {desc}")
            return False, agent
        if cmd == "/status":
            print(f"session {agent.h}\n{status_text(agent)}")
            return False, agent
        if cmd == "/new":
            # 若旧会话一轮未发则先销毁避免留空壳；新会话继承本次启动传入的 CLI `overrides`。
            _discard_unused(agent)
            fresh = session.create(cwd, interactive=True, overrides=overrides)
            new_agent = _open_session(fresh, cwd, renderer)
            print(f"Started session {new_agent.h.name}")
            return False, new_agent
        if cmd == "/fork":
            # 深拷贝当前会话的 transcript/journal/images/meta 到新分支并切过去，原会话保持原样可回溯。
            forked = session.fork(agent.h)
            new_agent = _open_session(forked, cwd, renderer, resumed=True)
            print(f"Forked into {new_agent.h.name}")
            return False, new_agent
        if cmd == "/resume":
            if arg:
                target = session.find(arg)
                if target is None:
                    print(f"No single session matches {arg!r}.")
                    return False, agent
            else:
                # 无参数时仅列出当前工作目录最近 15 个交互会话，避免全盘会话列表过长。
                found = session.for_cwd(cwd)
                if not found:
                    print("No earlier sessions in this directory.")
                    return False, agent
                for idx, item in enumerate(found[:15], 1):
                    print(f"  {idx:>2}. {item['id']}  {item.get('title') or '(untitled)'}")
                try:
                    pick = input("Pick number (blank to cancel): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return False, agent
                if not pick.isdigit() or not (1 <= int(pick) <= min(len(found), 15)):
                    return False, agent
                target = Path(found[int(pick) - 1]["path"])
            _discard_unused(agent)
            new_agent = _open_session(target, cwd, renderer, resumed=True)
            print(f"Resumed {new_agent.h.name} · {status_text(new_agent)}")
            return False, new_agent
        if cmd == "/model":
            if not arg:
                print(f"Current model: {agent.cfg.get('model')} ({agent.cfg.get('provider')})")
                return False, agent
            # 若配置了统一网关（如 LiteLLM），不同模型名可能路由到不同协议族（GPT->Responses、
            # Claude->Anthropic Messages、Gemini->Chat Completions）。
            gw = agent.cfg.get("gateway")
            if gw:
                route = session.gateway_route(arg, gw)
                if route["provider"] != agent.provider.name:
                    # 跨 API 切换：调用 `agent.switch_api()` 将 `transcript.json` 转换为目标 API
                    # 格式、剔除不可跨模型验证的旧 reasoning 块，并注入一条说明性 harness note。
                    agent.switch_api(arg, route["provider"],
                                     **{k: v for k, v in route.items() if k not in ("model", "provider")})
                else:
                    agent.cfg.update(route)
            else:
                agent.cfg["model"] = arg
            # 同步更新该模型对应的上下文窗口、最大输出 token 及 `model_options` 覆写，
            # 让状态栏与上下文计量跟随新模型而非沿用旧模型的上限。
            agent.cfg.update(session.model_changes(agent.cfg, arg))
            # 仅当当前会话的 provider 身份与全局默认一致时才回写 config.json，防止污染别的默认配置。
            session.save_session_setting(agent.cfg, "model", arg)
            print(f"Switched model: {status_text(agent)}")
            return False, agent
        if cmd == "/effort":
            offered = session.EFFORT_LEVELS
            if not arg:
                print(f"Current effort: {agent.cfg.get('reasoning_effort')} (available: {', '.join(offered)})")
                return False, agent
            if arg not in offered:
                print(f"Choose one of: {', '.join(offered)}")
                return False, agent
            agent.cfg["reasoning_effort"] = arg
            session.save_session_setting(agent.cfg, "reasoning_effort", arg)
            print(f"Reasoning effort: {arg}")
            return False, agent
        if cmd == "/context":
            # Freehand“人工/模型共同管理上下文”的交互入口：用外部编辑器直接修改 `transcript.json`
            # 后立刻热重载；变更会经 SHA 对比被记入 calltrace 的 edits 轨迹并在下一轮生效。
            editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
            argv = osutil.split_command(editor) + [str(agent.tp)]
            subprocess.call(argv)
            agent.load_transcript_if_edited(when="between turns")
            print(f"Reloaded transcript ({len(agent.items)} items).")
            return False, agent
        if cmd == "/trace":
            reader = calltrace.Reader(calltrace.trace_dir(agent.h))
            print(f"{agent.h.name}: {len(reader.requests)} requests, {len(reader.edits)} context edits")
            return False, agent
        return False, agent

    # 若启动时携带了位置参数首条消息（`freehand "fix bug"`），跳过首轮 `input()` 直接提交。
    pending = first
    try:
        while True:
            if pending is not None:
                text = pending
                pending = None
            else:
                try:
                    text = input("\n> ").strip()
                except EOFError:
                    # Ctrl-D 视为优雅退出，与 /quit 语义一致。
                    print()
                    break
                except KeyboardInterrupt:
                    # 等待输入时按 Ctrl-C 仅清空当前行继续循环，不退出整个会话。
                    print()
                    continue
            if not text:
                continue
            # 控制型内建命令优先拦截，绝不交给 `usercommands` 展开，保障核心控制面不被遮蔽。
            head = text.split(None, 1)[0]
            if head in COMMANDS or head in ALIASES:
                done, agent = handle_command(text)
                if done:
                    break
                continue
            # 消息型斜杠命令与行内 `/skill` 展开，受当前会话目录信任状态约束。
            expanded = usercommands.expand(cwd, text, project=trusted(), taken=COMMANDS)
            message = expanded or text
            # 在真正发送前校验凭据，缺密钥时留在 REPL 内提示而不是崩掉会话（用户可用 /model 切模型）。
            problem = session.credentials_problem(agent.cfg)
            if problem:
                print(problem, file=sys.stderr)
                continue
            # 延迟注入 `<context>` 块（仅在空会话首条消息前拼接）：
            # 1) 让空会话在用户未发言前保持 `agent.items == []`，配合 `_discard_unused` 清理；
            # 2) 按信任状态决定是否包含仓库 `AGENTS.md` 与项目 skills，且只注入一次以最大化前缀缓存命中。
            if not agent.items:
                message = session.context_block(cwd, project=trusted()) + message
            try:
                status, summary = agent.submit(message, interactive=True)
                renderer.finish_line()
                if status == "error" and summary:
                    print(f"[error] {summary}", file=sys.stderr)
                # 回合结束通知用户全局 `post_turn` hook（观测型，不阻断后续对话）。
                hooks.run_event("post_turn", {"session": agent.h.name, "cwd": str(cwd), "status": status}, cwd=cwd)
            except (KeyboardInterrupt, Cancelled):
                # 推理/工具执行期间按 Ctrl-C：结束当前行、确保未闭合工具调用被清理，并停留在 REPL 等待下条指令。
                # 注：`agent.submit()` 内部已在持有 `_session_lock()` 时调用过 `interrupted()`，此处补齐兜底与提示。
                renderer.finish_line()
                agent.interrupted()
                print("[interrupted]", file=sys.stderr)
            except SessionBusy as exc:
                print(exc, file=sys.stderr)
            except providers.HTTPStatusError as exc:
                print(f"HTTP {exc.status}: {exc.body}", file=sys.stderr)
    finally:
        # 无论 `/quit`、Ctrl-D 还是未捕获异常退出，统一触发 `on_session_end`、清理未使用的空会话并持久化输入历史。
        hooks.run_event("on_session_end", {"session": agent.h.name, "cwd": str(cwd)}, cwd=cwd)
        _discard_unused(agent)
        if readline is not None:
            with contextlib.suppress(OSError):
                history_path.parent.mkdir(parents=True, exist_ok=True)
                readline.write_history_file(str(history_path))
    return 0
