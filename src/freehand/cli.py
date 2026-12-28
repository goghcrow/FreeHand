"""Minimal CLI entry point for the kernel branch: headless (-p / --json), plain REPL, and core subcommands."""

# ================================================================================================
# 模块导读：命令行总入口与子命令调度器（freehand/cli.py）
#
# 1. 模块定位与整体职责：
#    本文件对应 `pyproject.toml` 注册的 `freehand = "freehand.cli:main"` 入口，同时支撑四类工作流：
#    - 交互式对话（`freehand` / `freehand "首条任务"` / `-c` / `--resume` / `--fork`）-> `repl.run_repl()`
#    - 无头脚本/编排执行（`freehand -p "任务"` / `-p -` / `--json`）-> `repl.run_headless()`
#    - 凭据与服务运维（`login` / `logout` / `status` / `models` / `sessions` / `trace` / `skills` / `mcp`）
#    - 离线体检与安全回收（`doctor` / `gc`）
#
# 2. 上下游调用关系：
#    - 上游：`__main__.py`（`python -m freehand`）、安装后的 `freehand` 可执行脚本，以及测试套件。
#    - 下游：顶层只预导入轻量模块，大部分子命令函数内延迟导入 `repl` / `session` / `usercommands` /
#      `mcp`，保证 `freehand --version` 或单项命令零多余启动开销。
#
# 3. 核心设计难点与不变式（Invariants）：
#    - [命令行歧义消解] Python `argparse` 无法原生共存“可选子命令（如 `login`/`sessions`）”与
#      “顶层位置参数（如 `freehand "fix bug"`）”，且还要兼容 `freehand mcp add NAME -- cmd --flag`
#      的双破折号透传；本模块用 `VALUE_OPTIONS` + `first_message()` + `parse()` 两阶段预扫描解决。
#    - [信任边界分级] 交互模式首次进入未知目录通过 `ask_trust()` 询问并持久化（默认拒绝 `N`）；
#      无头 `-p` 模式绝不阻塞等待终端确认，未信任目录直接忽略项目 `AGENTS.md` 和项目 skills 并打印
#      `UNTRUSTED_HEADLESS` 告警。
#    - [并发安全与防越界删除] `sessions rm` 必须先持有 `session.locked(d)`（拒绝删正在运行的会话）
#      再经 `safepath.remove` 删除；`gc` 清理任何目录前都先过 `safepath.check_within` 防止软链逃逸。
#    - [统一退出码与 JSON 错误闭合] `0`=成功、`1`=运行/工具失败、`2`=启动前参数/配置/凭证/锁错误、
#      `130`=Ctrl-C；`--json` 模式下启动前失败也必须经 `startup_error()` 向 stdout 补发 `result` 行。
#
# 4. 推荐阅读顺序：
#    顶部常量 -> 凭据与模型（`save_key` / `cmd_login` / `cmd_models`）-> 信任与运行入口
#    （`run_print` / `first_message` / `parse` / `run_interactive`）-> 运维子命令
#    （`cmd_sessions` / `cmd_trace` / `cmd_skills` / `cmd_mcp`）-> `cmd_doctor` / `cmd_gc` -> `main()`。
# ================================================================================================

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from freehand import __version__, safepath, session as session_mod
from freehand.runtime import agent as runtime
from freehand.runtime import auth, calltrace, osutil, providers

# 无头模式（`-p`）运行在未信任目录且该目录实际存在 `AGENTS.md` 或项目 skills 时发出的 stderr 提示：
# 绝不为了方便而在 CI/脚本里默认信任未知代码库，也绝不卡死在交互确认上。
UNTRUSTED_HEADLESS = ("This folder is not trusted, so its AGENTS.md and project skills are left out. To load them, "
                      "run `freehand` here once and trust the folder.")

# 所有“后面必跟一个参数值”的顶层短/长选项集合，供 `first_message()` 词法预扫描跳过其值。
# 维护契约：凡是在 `main()` 顶层 parser 中新增带值选项（`nargs` 非 0、非 `store_true`），必须同步
# 加入此处！否则 `first_message()` 会把该选项的值误摘出来当成交互模式的首条用户消息。
# （`--resume` 是 `nargs="?"` 可选值选项，不在本集合中，而在 `first_message()` 中单独特判。）
VALUE_OPTIONS = {"-p", "--print", "--model", "--effort", "--provider", "--api-base", "--api-key-env"}


# 安全读取 API Key：交互终端走 `getpass` 屏蔽回显防止肩窥/录屏泄露；非 TTY（如 CI 管道
# `printf '%s\n' "$KEY" | freehand login openai`）退回读取单行 stdin，兼顾自动化导入。
def read_secret(prompt: str) -> str:
    if sys.stdin.isatty():
        import getpass
        return getpass.getpass(prompt).strip()
    return sys.stdin.readline().strip()


# 解析 `login` / `logout` 的目标三元组 `(展示名, provider_name | None, 环境变量名)`：
# - 传 `--key-env NAME` 时 `provider=None`，表示仅存一个自定义环境变量名下的密钥，不绑定预设服务；
# - 否则从 `session.SERVICES` 查找内置服务（openai / anthropic / openrouter / gemini / deepseek）。
def key_target(args: argparse.Namespace) -> tuple[str, str | None, str] | None:
    if args.key_env:
        return args.key_env, None, args.key_env
    spec = session_mod.SERVICES.get(args.service)
    return (spec["label"], spec["provider"], spec["api_key_env"]) if spec else None


# 将 API Key 持久化到 `~/.freehand/auth.json`（0600 仅当前用户可读），并谨慎决定是否切换默认 provider。
# 核心设计动机——为什么不是每次 `freehand login <service>` 都无脑改默认 provider？
# 1) 很多用户主力用 OpenAI，但想顺手配置 Anthropic / OpenRouter 密钥供偶尔 `--provider` 临时调用；
#    如果每次登录备用服务都悄悄改掉全局默认，会带来极大意外。
# 2) 因此仅在以下两种情况才调用 `set_default_provider()`（并自动清理旧 provider 专属配置防止串台）：
#    - 用户显式传了 `--default`；或
#    - 写入本次密钥**之前**没有任何其他内置服务可用（`not others`，即首次上手配置）且与当前默认不同。
# 返回 `(提示语列表, other_default)`：`other_default=True` 表示本次保存的是非默认服务，由调用方提示临时用法。
def save_key(label: str, provider: str | None, name: str, key: str, default: bool = False,
             service: str | None = None) -> tuple[list[str], bool]:
    from freehand import session
    store = auth.Store()
    # 必须在 `set_api_key` 之前检测是否已有其他服务密钥，否则刚存入的新 key 会把 `others` 染成 True。
    others = any(providers.api_key(v["api_key_env"]) for v in session.SERVICES.values())
    store.set_api_key(name, key)
    said = [f"Saved in {store.path} (only your account can read it). It is used when "
            f"{name} is not set in the environment."]
    # 自定义 `--key-env` 没有绑定固定 provider，直接告诉用户如何在 config.json 中引用。
    if provider is None:
        return said + [f'Name it in the settings that use it: "api_key_env": "{name}".'], False
    extra = session.service_settings(service or "")
    settings = session.load_settings()
    current = settings.get("provider") or providers.RESPONSES
    # 判断新登录的服务与当前默认是否属于同一服务（比较 provider 及除 model 外的 api_base/api_key_env）。
    same_service = current == provider and all(settings.get(k) == v for k, v in extra.items() if k != "model")
    if default or (not same_service and not others):
        dropped = session.set_default_provider(provider, extra)
        said.append(f"New sessions use {label}" + (f" (removed the previous provider's {', '.join(dropped)} from "
                                                   f"{session.settings_path()})." if dropped else "."))
        return said, False
    return said, not same_service


# 执行密钥读取与保存的交互外壳：若保存的是非默认服务，自动拼出可直接复制执行的 `--provider ...` 提示命令。
def login_key(args: argparse.Namespace, label: str, provider: str | None, name: str) -> int:
    from freehand import session
    try:
        key = read_secret(f"{label} API key (not shown): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return 1
    if not key:
        print("No key given; nothing was saved.", file=sys.stderr)
        return 1
    said, other_default = save_key(label, provider, name, key, default=args.default, service=args.service)
    print("\n".join(said))
    if other_default:
        extra = session.service_settings(args.service or "")
        flags = f"--provider {provider}" + (
            f" --api-base {extra['api_base']} --api-key-env {name}" if extra.get("api_base") else "")
        print(f"Use it with `freehand {flags}`, or make it the default: `freehand login {args.service} --default`.")
    return 0


def cmd_login(args: argparse.Namespace) -> int:
    target = key_target(args)
    if target is None:
        print(f"Unknown service {args.service!r}.", file=sys.stderr)
        return 2
    return login_key(args, *target)


# 删除 `auth.json` 中保存的指定密钥（不影响宿主 shell 环境变量）。
def cmd_logout(args: argparse.Namespace) -> int:
    store = auth.Store()
    target = key_target(args)
    if target is None:
        print(f"Unknown service {args.service!r}.", file=sys.stderr)
        return 2
    print(f"Removed the saved {target[0]} API key." if store.set_api_key(target[2], None)
          else f"No {target[0]} API key is saved.")
    return 0


# 汇报当前可用凭据来源（环境变量优先于 auth.json）与新会话默认 provider；
# 没有任何可用密钥时返回退出码 1，方便脚本以 `freehand status >/dev/null` 检测是否已完成认证。
def cmd_status(args: argparse.Namespace) -> int:
    from freehand import session
    store = auth.Store()
    saved = store.api_keys()
    # 合并所有内置服务 env 名与用户通过 `--key-env` 自定义存入的 env 名。
    names = sorted({v["api_key_env"] for v in session.SERVICES.values()} | set(saved))
    found = [(n, "environment" if os.environ.get(n) else "saved") for n in names if os.environ.get(n) or n in saved]
    for name, where in found:
        print(f"API key {name}: {where}")
    if not found:
        print("No API keys (`freehand login openai`, `freehand login anthropic`, or the environment).")
    settings = session.load_settings()
    print(f"Provider of new sessions: {settings.get('provider') or providers.RESPONSES}"
          + (" (through the gateway in config.json)" if session.gateway() else ""))
    print(f"Credentials: {store.path}")
    return 0 if found else 1


# 实时查询远端可用模型列表，分三条分支：
# 1) 配置了统一 gateway 且未传 `--provider`：直接问 gateway 的 `/models`；
# 2) 直连 Anthropic：走 `session.refresh_models`（使用 Anthropic SDK 分页首屏并顺带刷新本地 `models.json` 缓存）；
# 3) 直连 OpenAI Responses / Chat Completions：走 `auth.list_models`。
def cmd_models(args: argparse.Namespace) -> int:
    from freehand import session
    # 若显式指定 `--provider`，有意绕过 `gateway` 以直接查询目标 provider。
    settings, gw = session.load_settings(), None if args.provider else session.gateway()
    name = args.provider or settings.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    # 仅当目标 provider 与 `config.json` 中默认 provider 一致时才沿用其中的 `api_base`/`auth`/`api_key_env`；
    # 防止用户配了 OpenRouter（provider=openai-chat），执行 `freehand models --provider anthropic` 时误用 OpenRouter 地址。
    mine = (settings.get("provider") or providers.RESPONSES) == name
    if gw:
        key = providers.request_key(str(gw.get("api_key_env") or ""))
        models = auth.list_models(key, str(gw["api_base"]))
    else:
        base = str((settings.get("api_base") if mine else None) or prov.api_base)
        cfg = {"provider": name, "api_base": base,
               **({"auth": settings["auth"]} if mine and settings.get("auth") else {}),
               **({"api_key_env": settings["api_key_env"]} if mine and settings.get("api_key_env") else {})}
        key = None if cfg.get("auth") == "none" else providers.request_key(providers.key_env(cfg, prov))
        # `openai-chat`（常用于本地 Ollama/vLLM）或显式 `auth="none"` 允许无 key 访问。
        if not key and name != providers.CHAT and cfg.get("auth") != "none":
            print(f"No credentials for {name}: run `freehand login {name}` or set {prov.api_key_env}.", file=sys.stderr)
            return 1
        models = (session.refresh_models(key or "", base, name) if name == providers.ANTHROPIC
                  else auth.list_models(key, base))
    for m in models:
        if m.get("visibility", "list") == "list" and m.get("slug"):
            print(m["slug"])
    return 0


# 首次进入未知工作目录时的交互式信任确认：
# - 信任粒度按 `session.project_key(cwd)`（Git 仓库根目录或目录自身）持久化到 `~/.freehand/config.json`；
# - 默认安全策略为拒绝（`[y/N]`），明确告知“Freehand 无沙箱”；
# - Ctrl-C / EOF 返回 `None` 表示取消启动且不落盘，下次仍会重新询问。
def ask_trust(cwd: Path) -> bool | None:
    from freehand import session
    print(f"Trust files in {session.project_key(cwd)}? (loads AGENTS.md and project skills; "
          "Freehand has no sandbox)")
    try:
        answer = input("Trust this folder? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    trusted = answer in ("y", "yes")
    session.set_trust(cwd, trusted)
    return trusted


# 进入 `repl.run_headless` 之前（解析/会话定位/配置/凭据阶段）的统一失败出口：
# 始终返回 2（启动错误），并在 `--json` 模式下补打一条标准 `result` 错误事件，避免编排器等到 EOF 无结果。
def startup_error(problem: str, code: str, as_json: bool) -> int:
    print(problem, file=sys.stderr)
    if as_json:
        print(json.dumps({"type": "result", "status": "error", "error_code": code, "summary": problem}), flush=True)
    return 2


# 无头模式（`freehand -p`）调度核心：负责 stdin 读任务、会话定位/分叉、信任检查、凭据预检与输出分流。
def run_print(task: str, cwd: Path, overrides: dict[str, Any], as_json: bool = False, *, cont: bool = False,
              resume: str | None = None, fork: bool = False) -> int:
    from freehand import repl, session, usercommands
    # 支持 `-p -` 从标准输入读取多行长任务（避免 shell 转义或命令行长度限制）。
    if task.strip() == "-":
        task = sys.stdin.read()
    if not task.strip():
        return startup_error("No task: give it after -p, or use `-p -` and write it to standard input.",
                             "empty_task", as_json)
    # 会话解析优先级：显式 `--resume PREFIX`（必须唯一匹配） > `-c` 或裸 `--resume`（当前目录最近会话）。
    d: Path | None = None
    if resume:
        matches = session.matching_sessions(resume)
        if len(matches) != 1:
            return startup_error(f"No single session matches {resume!r} (see `freehand sessions --all`).",
                                 "session_not_unique" if matches else "session_not_found", as_json)
        d = matches[0]
    elif cont or resume is not None:
        # 注意 `interactive_only=False`：允许用 `freehand -c -p "..."` 连续续聊上一次无头 `-p` 会话！
        found = session.for_cwd(cwd, interactive_only=False)
        if found:
            d = found[0]["path"]
        else:
            print("No earlier session in this directory; starting a new one.", file=sys.stderr)
    # `--fork` 与 `--resume`/`-c` 组合：先深拷贝原会话，再在分支上提交新消息，保持原会话只读完整。
    if d is not None and fork:
        before = d.name
        d = session.fork(d)
        print(f"Forked {before} into {d.name}.", file=sys.stderr)
    json_out = sys.stdout if as_json else None
    if d is not None:
        # 续聊路径：拦截并提示被忽略的协议绑定参数（同 `repl._open_session` 的不变式），只下发运行期覆写。
        bound = [k for k in ("provider", "api_base", "api_key_env") if k in overrides]
        if bound:
            flags = ", ".join("--" + k.replace("_", "-") for k in bound)
            print(f"Ignored for a resumed session: {flags}.", file=sys.stderr)
        rc, summary = repl.run_headless(d, json_out=json_out, message=task.strip(),
                                        overrides={k: v for k, v in overrides.items() if k not in bound})
    else:
        # 新建无头会话路径：只有显式 trusted（`is True`）才加载项目指令与项目 skills；
        # 且仅当该目录实际存在项目指令/项目技能时才打印 `UNTRUSTED_HEADLESS`，避免普通目录无谓告警。
        trusted = session.trust(cwd) is True
        if not trusted and (session.project_files(cwd) or session.skills(cwd) != session.skills(cwd, project=False)):
            print(UNTRUSTED_HEADLESS, file=sys.stderr)
        d = session.create(cwd, interactive=False, overrides=overrides)
        # 落盘前预检凭据：若缺密钥立刻删除刚创建的空目录与 trace 目录，避免失败调用产生垃圾目录。
        agent = runtime.Agent(d)
        agent.load_config()
        problem = session.credentials_problem(agent.cfg)
        if problem:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(calltrace.trace_dir(d), ignore_errors=True)
            return startup_error(problem, "credentials", as_json)
        # 将展开后的用户任务拼接 `<context>` 块写入 `task.md`，随后交由 `repl.run_headless` -> `agent.run()` 执行。
        task = usercommands.expand(cwd, task.strip(), project=trusted, taken=repl.COMMANDS) or task.strip()
        (d / "task.md").write_text(session.context_block(cwd, project=trusted) + task + "\n", encoding="utf-8")
        rc, summary = repl.run_headless(d, json_out=json_out)
    # 最终回答路由：成功回复写 stdout 供脚本捕获；出错时的 summary 写 stderr，防止把报错文本混进正常数据流。
    if summary:
        print(summary, file=sys.stdout if rc == 0 else sys.stderr)
    return rc


# 命令行首条消息预剥离器：解决 `argparse` 无法同时支持“可选子命令”和“顶层位置参数”的经典难题。
# 例子：
#   - `freehand "fix tests"`            -> `rest=[]`, `first="fix tests"`
#   - `freehand --model gpt-x "fix"`    -> `rest=["--model", "gpt-x"]`, `first="fix"`
#   - `freehand --resume abc123`        -> `rest=["--resume", "abc123"]`, `first=None`（abc123 不被误摘！）
#   - `freehand sessions rm abc123`     -> `rest=["sessions", "rm", "abc123"]`, `first=None`（命中子命令）
#   - `freehand mcp add fs -- npx ...`  -> 遇 `--` 立即停止扫描，`first=None`
def first_message(argv: list[str], commands: set[str]) -> tuple[list[str], str | None]:
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            return argv, None
        if arg.startswith("-"):
            # 已知带值选项步进 2（跳过 flag 及其紧随的值）；布尔 flag 步进 1。
            i += 2 if arg in VALUE_OPTIONS else 1
            # 特判 `--resume`（`nargs="?"`）：若紧随其后的 token 不是新选项也不是子命令，
            # 说明它是传给 `--resume` 的会话 ID 前缀，一并跳过避免被误当成首条消息。
            if arg == "--resume" and i < len(argv) and not argv[i].startswith("-") and argv[i] not in commands:
                i += 1
            continue
        # 遇到的第一个非选项位置参数：若是已知子命令（login/sessions/mcp/...），原样交给 argparse；
        # 否则将其从 argv 摘除并作为交互模式自动发送的 `first` 消息。
        if arg in commands:
            return argv, None
        return argv[:i] + argv[i + 1:], arg
    return argv, None


# 定制参数解析：专门处理 `freehand mcp add NAME [opts] -- COMMAND [ARGS...]` 的 `--` 透传语义。
# 为什么不完全依赖 argparse 默认的 `--`？因为被代理的外部 MCP 命令本身可能带有 `--url`、`--env`、
# 甚至另一个 `--`；先按第一个 `--` 截断并只让 argparse 解析前半段，再把后半段原封不动赋给 `args.argv`，
# 确保被启动命令的任意参数都不会被 `mcp add` 误解析或改写。
def parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    cut = argv.index("--") if "--" in argv else -1
    if cut > 0 and "mcp" in argv[:cut]:
        args = parser.parse_args(argv[:cut])
        if getattr(args, "action", None) == "add":
            args.argv = argv[cut + 1:]
            return args
    return parser.parse_args(argv)


# 交互模式下解析 `--resume [PREFIX]` 或 `-c` 目标会话：
# 1) 给了前缀 `wanted`：要求全局唯一匹配；
# 2) 未给前缀但传了 `-c`（`latest=True`）：直接取当前目录最近一次交互会话；
# 3) 裸 `--resume`：打印当前目录最近 15 个交互会话供编号选择（留空或 Ctrl-C 返回 None 转为新建会话）。
def pick_session(cwd: Path, wanted: str | None, latest: bool) -> Path | None:
    from freehand import session
    if wanted:
        matches = session.matching_sessions(wanted)
        if len(matches) != 1:
            print(f"No single session matches {wanted!r}." if not matches else f"{wanted!r} is ambiguous.",
                  file=sys.stderr)
            return None
        return matches[0]
    found = session.for_cwd(cwd)
    if not found:
        print("No earlier session in this directory; starting a new one.", file=sys.stderr)
        return None
    if latest:
        return found[0]["path"]
    for idx, item in enumerate(found[:15], 1):
        print(f"  {idx:>2}. {item['id']}  {item.get('title') or '(untitled)'}")
    try:
        pick = input("Pick session number (blank for new): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if pick.isdigit() and 1 <= int(pick) <= min(len(found), 15):
        return Path(found[int(pick) - 1]["path"])
    return None


# 交互式 REPL 启动器：检查 TTY、解析恢复/分叉目标、对新目录执行首次信任门禁，最终移交 `repl.run_repl`。
def run_interactive(cwd: Path, args: argparse.Namespace, overrides: dict[str, Any]) -> int:
    # 非交互 stdin（如管道或 cron）禁止进入 REPL，明确引导使用 `-p` 无头模式。
    if not sys.stdin.isatty():
        print("The interactive session needs a terminal; use `freehand -p \"<task>\"` for scripts.", file=sys.stderr)
        return 2
    from freehand import repl, session
    d = pick_session(cwd, args.resume or None, args.cont) if (args.cont or args.resume is not None) else None
    resumed = d is not None
    if d is not None and getattr(args, "fork", False):
        before = d.name
        d = session.fork(d)
        print(f"Forked {before} into {d.name}.", file=sys.stderr)
    if d is None:
        # 只有新建会话且目录尚未记录信任决定（`trust is None`）时才弹窗询问；
        # 若用户在信任提示处按 Ctrl-C/EOF（返回 None），优雅退出返回 0 且不创建任何空会话目录。
        if session.trust(cwd) is None and ask_trust(cwd) is None:
            return 0
        d = session.create(cwd, interactive=True, overrides=overrides)
    return repl.run_repl(d, cwd, first=getattr(args, "first", None), overrides=overrides, resumed=resumed)


# 会话列表与安全删除子命令（`freehand sessions [list|rm]`）：
# - `rm` 必须先抢占 `session.locked(d)` 非阻塞排他文件锁（拒绝删掉另一个 Freehand 正在运行的会话），
#   再经 `safepath.remove` 清理会话目录与配套 trace 目录，兼顾并发安全与防 symlink 逃逸。
# - `list` 默认只展示当前目录的会话（按最近提问时间倒序），加 `--all` 跨目录列出全部会话。
def cmd_sessions(args: argparse.Namespace) -> int:
    from freehand import session
    if args.action == "rm":
        d = session.find(args.id) if args.id else None
        if d is None:
            print(f"No single session matches {args.id!r} (see `freehand sessions`).", file=sys.stderr)
            return 1
        if not args.yes:
            title = session.info(d).get("title") or "untitled"
            try:
                if input(f"Delete session {d.name} ({title})? [y/N] ").lower() != "y":
                    return 1
            except EOFError:
                print("No answer; nothing was deleted (use -y).", file=sys.stderr)
                return 1
        try:
            # 关键安全组合：先加锁确认无其他进程正在操作该会话，再通过 safepath.remove 安全删除。
            with session.locked(d):
                safepath.remove(session.sessions_dir(), d)
                trace = calltrace.trace_dir(d)
                # 新建未发过请求的会话可能尚未生成 trace 目录，允许静默忽略 OSError。
                with contextlib.suppress(OSError):
                    safepath.remove(trace.parent, trace)
        except (OSError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"Deleted {d.name}")
        return 0
    rows = session.all_sessions()
    if not args.all:
        rows = [r for r in rows if r.get("cwd") == str(Path.cwd())]
    for r in rows[: args.limit]:
        m = r.get("meta") or {}
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["updated"]))
        where = f"  {r.get('cwd')}" if args.all else ""
        print(f"{r['id']}  {when}  {m.get('model_calls', 0):>4} calls  {m.get('input_tokens', 0) / 1e6:>6.2f}M in  "
              f"{(r.get('title') or '(untitled)')[:60]}{where}")
    if not rows:
        print("No sessions here yet." if not args.all else "No sessions yet.")
    return 0


# 调用追踪检查子命令（`freehand trace [ID] [--request N] [--verify]`）：
# 依托 `calltrace.Reader` 从内容寻址的 `blobs.jsonl` + 增量 `requests.jsonl` 无损重建每次 HTTP 请求，
# 并支持用记录的 SHA-256 哈希做逐条完整性校验。
def cmd_trace(args: argparse.Namespace) -> int:
    from freehand import session
    # 省略会话 ID 时默认定位当前目录最近一次会话（含 `-p` 无头会话）。
    if args.id:
        d = session.find(args.id)
    else:
        here = session.for_cwd(Path.cwd(), interactive_only=False)
        d = Path(here[0]["path"]) if here else None
    if d is None:
        print(f"No single session matches {args.id!r} (see `freehand sessions`)." if args.id
              else "No session here yet (pass a session ID).", file=sys.stderr)
        return 1
    r = calltrace.Reader(calltrace.trace_dir(d))
    if not r.requests:
        print(f"{d.name} has no call trace.", file=sys.stderr)
        return 1
    # 模式 1：`--request N` 重建并导出第 N 次发给模型 API 的完整 JSON 请求体（含恢复后的缓存断点）。
    if args.request is not None:
        if args.request not in r.requests:
            print(f"No request {args.request}; this session has 1 to {max(r.requests)}.", file=sys.stderr)
            return 1
        text = json.dumps(r.body(args.request), indent=1, ensure_ascii=False) + "\n"
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            # 写盘时顺带核对重构字节流的 SHA-256 是否与当初线上发包一致，不一致立即告警。
            print(f"Request {args.request} written to {args.output}"
                  + ("" if r.check(args.request) else " (it does NOT match the recorded hash)"))
        else:
            sys.stdout.write(text)
        return 0
    # 模式 2：`--verify` 遍历所有请求做端到端 SHA-256 校验，有任何篡改或重建偏差返回非零退出码 1。
    if args.verify:
        bad = [n for n in r.requests if not r.check(n)]
        print(f"{len(r.requests) - len(bad)} of {len(r.requests)} requests rebuild exactly as sent"
              + (f"; these do not: {', '.join(map(str, bad))}" if bad else ""))
        return 1 if bad else 0
    # 模式 3：默认时间线总览——按 turn 将上下文编辑事件（模型自剪裁或 `/context` 人工编辑）穿插在
    # 对应请求之前展示，直观呈现每次请求新增 item 数、失败重试与上下文伸缩历史。
    edits: dict[int, list[dict]] = {}
    for ev in r.edits:
        edits.setdefault(ev["turn"], []).append(ev)
    size = sum(f.stat().st_size for f in calltrace.trace_dir(d).iterdir()) / 1e6
    failed = sum(1 for rs in r.responses.values() for x in rs if not x.get("ok"))
    print(f"{d.name} · {len(r.requests)} requests ({failed} failed) · {sum(map(len, edits.values()))} context edits · "
          f"trace {size:.1f} MB")
    print(f"{'#':>4}  {'turn':>4}  {'items':>5}  {'new':>4}  outcome")
    for n, rec in r.requests.items():
        # 回合间发生的 edit 记录的是上一回合号（`turn - 1`），因此在下一回合首个请求前弹出展示。
        for ev in edits.pop(rec["turn"] - 1, []):
            print(f"      edit ({ev['when']}): {len(ev['removed'])} items removed, {len(ev['added'])} written, "
                  f"{len(ev['after'])} in the transcript after it")
        outs = r.responses.get(n) or [{}]
        o = outs[-1]
        u = o.get("usage") or {}
        what = (f"ok · {u.get('input_tokens', 0):,} in, {u.get('output_tokens', 0):,} out" if o.get("ok")
                else f"failed: {o.get('status') or o.get('error_type') or 'no answer'}" if o else "no outcome (cut short)")
        print(f"{n:>4}  {rec['turn']:>4}  {rec['items']:>5}  {len(rec['add']):>4}  {what}")
    print("freehand trace ID --request N prints a request exactly as sent; --verify checks them all.")
    return 0


# 列出当前目录生效的 Agent Skills：严格遵守目录信任状态，未信任时过滤掉仓库内技能并给出明确提示。
def cmd_skills(args: argparse.Namespace) -> int:
    from freehand import session
    cwd = Path.cwd()
    trusted = session.trust(cwd) is True
    found = session.skills(cwd, project=trusted)
    for s in found:
        print(f"{s['name']}  {s['description'][:100]}\n    {s['path']}")
    if not found:
        print("No skills. A skill is a directory with a SKILL.md that opens with `name:` and `description:`, in:")
        for d in session.skill_dirs(cwd, project=trusted):
            print(f"  {d}")
    if not trusted:
        print("This folder is not trusted, so its own skills are left out.")
    return 0


# MCP（Model Context Protocol）命令行桥接子命令：
# Freehand 坚持只给模型一个 `bash` 工具，绝不把成百上千个 MCP tool schema 预塞进 system prompt；
# 而是把已配置 server 列表写入首轮 `<context>`，模型按需通过 `freehand mcp tools` / `freehand mcp call`
# 发现并调用外部工具。配置只保存在用户全局 `~/.freehand/config.json`（仓库无权注入 MCP server）。
def cmd_mcp(args: argparse.Namespace) -> int:
    from freehand import mcp, session
    settings = session.read_settings()
    raw = settings.get("mcp_servers") if isinstance(settings.get("mcp_servers"), dict) else {}
    known = mcp.servers(settings)
    action = args.action or "list"
    if action == "list":
        for name, spec in known.items():
            tag = " (persistent)" if spec.get("persistent") else ""
            print(f"{name}  {mcp.describe(spec)}{tag}")
        if not known:
            print("No MCP servers. Add one with `freehand mcp add NAME -- COMMAND [ARGS...]` or "
                  "`freehand mcp add NAME --url URL`.")
        return 0
    if action == "add":
        # `--env` / `--header` 支持在值中写入 `${VAR}` 占位符，原样落盘到 config.json，
        # 由 `mcp.py` 在真正拉起进程/发请求时从环境变量展开，避免把明文密钥写进配置文件。
        pairs = {}
        for kind, items in (("env", args.env), ("headers", args.header)):
            bad = [i for i in items if "=" not in i]
            if bad:
                print(f"{bad[0]!r} is not NAME=VALUE.", file=sys.stderr)
                return 2
            pairs[kind] = dict(i.split("=", 1) for i in items)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.server):
            print("A server's name is letters, digits, `_`, `.` and `-`.", file=sys.stderr)
            return 2
        # HTTP 传输（`--url`）与 stdio 进程传输（`-- COMMAND`）严格互斥，必须且只能给其一。
        if bool(args.url) == bool(args.argv):
            print("Give either --url URL or, after `--`, the command that starts the server.", file=sys.stderr)
            return 2
        spec = ({"url": args.url, **({"headers": pairs["headers"]} if pairs["headers"] else {})} if args.url else
                {"command": args.argv[0], "args": args.argv[1:], **({"env": pairs["env"]} if pairs["env"] else {}),
                 **({"persistent": True} if getattr(args, "persistent", False) else {})})
        session.save_setting("mcp_servers", {**raw, args.server: spec})
        print(f"Added {args.server}: {mcp.describe(spec)}\nNew sessions are told about it; "
              f"`freehand mcp tools {args.server}` checks that it answers.")
        return 0
    if action == "remove":
        if args.server not in raw:
            print(f"No MCP server is called {args.server!r}.", file=sys.stderr)
            return 1
        session.save_setting("mcp_servers", {k: v for k, v in raw.items() if k != args.server})
        print(f"Removed {args.server}.")
        return 0
    spec = known.get(args.server)
    if spec is None:
        print(f"No MCP server is called {args.server!r}" + (f"; there are: {', '.join(known)}." if known else
              "; none is set up (`freehand mcp add`)."), file=sys.stderr)
        return 2
    # 内部隐藏子命令 `_daemon`：当某个 stdio server 标记了 `persistent: true` 时，`mcp.py` 会在后台
    # 拉起 `freehand mcp _daemon <name>` 托管长驻子进程并监听本地 Unix/TCP socket 复用连接。
    if action == "_daemon":
        return mcp.serve_daemon(args.server, spec)
    try:
        if action == "call":
            # 参数支持 `-` 从 stdin 读入（方便传入含引号/换行的复杂 JSON payload），顶层必须是 JSON 对象。
            text = sys.stdin.read() if args.arguments == "-" else args.arguments
            try:
                arguments = json.loads(text or "{}")
            except ValueError as exc:
                print(f"The arguments are not valid JSON ({exc}).", file=sys.stderr)
                return 2
            if not isinstance(arguments, dict):
                print("The arguments must be a JSON object, e.g. '{\"path\": \"README.md\"}'.", file=sys.stderr)
                return 2
        with mcp.open_client(args.server, spec, timeout=args.timeout) as client:
            if action == "call":
                result = client.call(args.tool, arguments)
                print(mcp.result_text(result))
                # 若 MCP server 标记 `isError: true`，返回非零退出码 1，让模型在 bash 中直接通过 `$?` 察觉失败。
                return 1 if result.get("isError") else 0
            tools = client.tools()
            if args.json:
                print(json.dumps(tools, ensure_ascii=False, indent=1))
            elif args.tool:
                # 指定单个工具名时才打印完整描述与 JSON `inputSchema`，实现渐进式按需披露。
                tool = next((t for t in tools if t["name"] == args.tool), None)
                if tool is None:
                    print(f"{args.server} has no tool {args.tool!r}; it has: {', '.join(t['name'] for t in tools)}.",
                          file=sys.stderr)
                    return 1
                print(f"{tool['name']}\n{str(tool.get('description') or '').strip()}\n\nInput schema:\n"
                      + json.dumps(tool.get("inputSchema") or {}, ensure_ascii=False, indent=1))
            else:
                for t in tools:
                    first = (str(t.get("description") or "").strip().splitlines() or [""])[0]
                    print(f"{t['name']}  {first[:160]}")
                if not tools:
                    print(f"{args.server} offers no tools.")
    except mcp.McpError as exc:
        print(f"{args.server}: {exc}", file=sys.stderr)
        return 1
    return 0


# 递归统计路径占用字节数（忽略中途消失/无权限条目的 OSError），供 `doctor` 和 `gc` 汇报体积。
def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += (Path(root) / name).stat().st_size
    return total


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024
    return f"{n} B"


# 代理 URL 凭据脱敏：把 `http://user:secret@proxy.corp:8080` 遮蔽为 `http://***@proxy.corp:8080`。
# 用 `rfind("@")` 而非 `find("@")`：即使密码本身包含 `@` 字符，也会匹配到分隔 host 的最后一个 `@`，
# 确保密码片段不会泄漏到 `doctor` 诊断输出中。
def _proxy_display(value: str) -> str:
    scheme = re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", value)
    start = scheme.end() if scheme else 0
    at = value.rfind("@")
    return f"{value[:start]}***{value[at:]}" if at >= start else value


# 纯离线环境与安全自检（`freehand doctor`）：刻意不发任何网络请求，快速排查本地依赖、凭据、
# `auth.json` 文件权限（防 group/other 可读泄露密钥）、代理脱敏配置与 `~/.freehand` 磁盘膨胀。
def cmd_doctor(args: argparse.Namespace) -> int:
    from freehand import session
    ok = True

    # 三态状态行：True=`✓`（通过）、None=`!`（非致命告警）、False=`✗`（硬失败，拉低整体退出码为 1）。
    def row(passed: bool | None, label: str, detail: str) -> None:
        nonlocal ok
        if passed is False:
            ok = False
        mark = "✓" if passed is True else "!" if passed is None else "✗"
        print(f"  {mark} {label:<16} {detail}")

    print(f"Freehand {__version__} (kernel) doctor ({sys.platform}, Python {sys.version.split()[0]})")
    git_bin = shutil.which("git")
    if git_bin:
        ver = subprocess.run([git_bin, "--version"], capture_output=True, text=True, timeout=5).stdout.strip()
        row(True, "git", ver)
    else:
        row(None, "git", "not found")
    # Freehand 的唯一工具是 bash，缺失可用 bash（尤其是 Windows 未装 Git Bash）直接判为硬失败。
    shell_bin = osutil.find_bash()
    row(bool(shell_bin), "shell", shell_bin or osutil.NO_BASH)
    cfg = session.new_config(Path.cwd(), interactive=True)
    prob = session.credentials_problem(cfg)
    row(prob is None, "credentials",
        "configured" if prob is None else "not configured — run `freehand login` or set an API key")
    home = auth.home()
    fp = home / "auth.json"
    if fp.exists():
        # 检查 POSIX 权限低 6 位（group/other 任意 rwx 位）：非零说明同机其他用户可能读到 API Key。
        mode = stat.S_IMODE(fp.stat().st_mode)
        safe = (mode & 0o077) == 0
        row(safe, "auth.json", f"mode {oct(mode)}" + ("" if safe else f" (too open; run `chmod 600 {fp}`)"))
    proxies = [f"{k}={_proxy_display(os.environ[k])}" for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY")
               if os.environ.get(k)]
    row(True, "proxy", ", ".join(proxies) if proxies else "none")
    sizes = {name: _dir_bytes(home / name) for name in ("sessions", "trace", "trash")}
    total = sum(sizes.values())
    parts = ", ".join(f"{k} {_fmt_bytes(v)}" for k, v in sizes.items() if v)
    row(None if total > 1_000_000_000 else True, "disk",
        (f"{_fmt_bytes(total)} ({parts})" if parts else "0 B (empty)") + (" — run `freehand gc`" if total > 1e9 else ""))
    return 0 if ok else 1


# 受管目录安全垃圾回收（`freehand gc [--days N] [--dry-run]`）：
# 清理三类空间占用——过期垃圾箱、孤儿 trace 目录、以及过期会话的 `log/outputs` 大输出缓存
# （保留对话 transcript.json 和元数据不丢历史），全程受 `safepath` 守卫杜绝软链越界删除。
def cmd_gc(args: argparse.Namespace) -> int:
    from freehand import session
    home = auth.home()
    cutoff = time.time() - max(0.0, float(args.days)) * 86400.0
    dry = bool(args.dry_run)
    freed = 0
    actions: list[str] = []

    def remove(path: Path, label: str) -> None:
        nonlocal freed
        # 第一道防线：必须经全真实目录位于 `$FREEHAND_HOME` 下，若祖先链路含软链直接跳过并报告。
        try:
            safepath.check_within(home, path)
        except (safepath.OutsideRoot, OSError):
            actions.append(f"  skipped {label}: it is reached through a link or is not under {home}")
            return
        # 若末尾条目本身是符号链接，体积记 0（绝不跟随链接去统计宿主机外部目标的大小）。
        size = 0 if osutil.is_link(path) else _dir_bytes(path)
        freed += size
        actions.append(f"  {'would remove' if dry else 'removed'} {label} ({_fmt_bytes(size)})")
        if not dry:
            try:
                safepath.remove(home, path)
            except (safepath.OutsideRoot, OSError) as exc:
                actions.append(f"  could not remove {label}: {exc}")

    # 第 1 阶段：扫描 `trash/`。优先依据移入垃圾箱时写入的 `.trashed-at` 时间戳判定是否过期；
    # 未过期的条目把其原始会话 ID 收录进 `trashed_ids`（兼容带 10 位 Unix 秒后缀 `<sid>-<epoch>` 的
    # 防重名目录名），避免下一阶段把仍在回收站宽限期内的会话 trace 误判为孤儿删掉！
    trash = home / "trash"
    trashed_ids: set[str] = set()
    if trash.is_dir():
        for entry in sorted(trash.iterdir()):
            try:
                try:
                    trashed_at = (entry / session.TRASHED_AT).stat().st_mtime
                except (FileNotFoundError, NotADirectoryError):
                    trashed_at = entry.stat().st_mtime
                if trashed_at < cutoff:
                    remove(entry, f"trash/{entry.name}")
                else:
                    name = entry.name
                    trashed_ids.add(name)
                    head, _, tail = name.rpartition("-")
                    if head and tail.isdigit() and len(tail) == 10:
                        trashed_ids.add(head)
            except OSError:
                pass
    # 第 2 阶段：清理孤儿 `trace/<id>`——凡是不属于活跃 `sessions/` 也不属于未过期 `trash/` 的 trace 目录均回收。
    sess_dir = session.sessions_dir()
    known_ids = ({d.name for d in sess_dir.iterdir() if d.is_dir()} if sess_dir.is_dir() else set()) | trashed_ids
    trace_root = home / "trace"
    if trace_root.is_dir():
        for entry in sorted(trace_root.iterdir()):
            if entry.is_dir() and entry.name not in known_ids:
                remove(entry, f"trace/{entry.name} (orphaned)")
    # 第 3 阶段：清理超过 `--days` 未活跃会话的 `log/outputs/`（超长 bash 输出的落盘目录）。
    # 只删输出缓存而不删会话本身，兼顾磁盘回收与历史对话可回看/可恢复。
    if sess_dir.is_dir():
        for entry in sorted(sess_dir.iterdir()):
            out_dir = entry / "log" / "outputs"
            if not out_dir.is_dir():
                continue
            try:
                meta_path = entry / ".state" / "meta.json"
                mtime = meta_path.stat().st_mtime if meta_path.exists() else entry.stat().st_mtime
            except OSError:
                continue
            if mtime < cutoff and any(out_dir.iterdir()):
                remove(out_dir, f"sessions/{entry.name}/log/outputs")
    if actions:
        print("\n".join(actions))
        print(f"{'Would free' if dry else 'Freed'} {_fmt_bytes(freed)}.")
    else:
        print(f"Nothing to clean (threshold: {args.days:g} days).")
    return 0


# 重定向 stdio 编码修正辅助（参见 `tests/test_osutil.py::test_utf8_stdin_including_bom_and_crlf`）：
# 在 Windows 或非 UTF-8 locale 下，当 stdin/stdout/stderr 被管道或文件重定向（非 TTY）时，Python 默认
# 可能沿用系统 code page（如 cp1252/gbk）导致非 ASCII 文本报错或乱码。
# - stdin 设为 `utf-8-sig` + `newline=None`：自动剥离 PowerShell 等工具常附加的 UTF-8 BOM 并归一化 CRLF；
# - stdout/stderr 设为 `utf-8` + `newline="\n"`：保证跨平台管道与 NDJSON 输出统一无 BOM、LF 换行。
# 注：在精简 kernel 分支中本函数作为公共工具保留供嵌入方/平台适配调用，`main()` 当前未强制触发。
def utf8_when_redirected() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            if not stream.isatty() and stream is sys.stdin:
                stream.reconfigure(encoding="utf-8-sig", errors="replace", newline=None)
            elif not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")


# CLI 主入口与启动流水线：
# 1) 构造顶层参数与全部子命令解析器（`login`/`logout`/`status`/`models`/`sessions`/`trace`/`skills`/`mcp`/`doctor`/`gc`）；
# 2) 两阶段预处理：`first_message()` 先从 argv 摘除顶层位置消息，再用 `parse()` 处理 `mcp add --` 透传；
# 3) 校验参数冲突（不能同时给 `-p TASK` 与位置首条消息）；
# 4) Fail-fast 校验 `~/.freehand/config.json` 合法性（`read_settings()`），损坏文件立刻报错返回 2，
#    绝不静默退回默认配置继续运行或覆盖用户的配置文件；
# 5) 命中子命令则执行 `args.func(args)`；否则收集运行期 `overrides`，校验 `openai-chat` 必填项，
#    按是否传入 `-p` 分别路由至 `run_print()` 或 `run_interactive()`。
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="freehand",
                                     description="Minimal Freehand kernel: headless (-p / --json) and plain REPL.")
    parser.add_argument("--version", action="version", version=f"freehand {__version__}")
    parser.add_argument("-p", "--print", dest="task", metavar="TASK",
                        help="run TASK headlessly (activity to stderr, final reply to stdout; `-p -` reads stdin)")
    parser.add_argument("--json", action="store_true", help="with -p: print one JSON event per line on stdout")
    parser.add_argument("-c", "--continue", dest="cont", action="store_true",
                        help="continue the most recent session in this directory")
    # `--resume` 使用 `nargs="?"` + `const=""` 实现三种状态：
    # None（未传） / ""（传了裸 `--resume`，交互选择或选最近） / "<prefix>"（按前缀精确匹配）。
    parser.add_argument("--resume", nargs="?", const="", metavar="SESSION",
                        help="resume a session by ID prefix, or pick one from this directory")
    parser.add_argument("--fork", "--fork-session", dest="fork", action="store_true",
                        help="with --resume or -c: continue in a copy of the session")
    parser.add_argument("--model", dest="session_model", help="model for this session")
    parser.add_argument("--effort", dest="session_effort",
                        choices=["none", "low", "medium", "high", "xhigh", "max"],
                        help="reasoning effort for this session")
    parser.add_argument("--provider", choices=list(providers.PROVIDERS),
                        help="model API: openai-responses, anthropic, or openai-chat")
    parser.add_argument("--api-base", help="API base URL")
    parser.add_argument("--api-key-env", help="environment variable holding the API key")

    sub = parser.add_subparsers(dest="command")
    services = [*session_mod.SERVICES]
    p = sub.add_parser("login", help="save an API key (`login openai`, `login anthropic`, ...)")
    p.add_argument("service", nargs="?", default="openai", choices=services)
    p.add_argument("--key-env", metavar="NAME", help="save key under this environment variable name")
    p.add_argument("--default", action="store_true", help="make this the default provider for new sessions")
    p.set_defaults(func=cmd_login)

    p = sub.add_parser("logout", help="remove a saved API key")
    p.add_argument("service", nargs="?", default="openai", choices=services)
    p.add_argument("--key-env", metavar="NAME", help="remove key saved under this variable name")
    p.set_defaults(func=cmd_logout)

    sub.add_parser("status", help="show credentials and default provider").set_defaults(func=cmd_status)

    p = sub.add_parser("models", help="list models from the active provider")
    p.add_argument("--provider", choices=list(providers.PROVIDERS), help="default: provider of new sessions")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("sessions", help="list or delete sessions")
    p.add_argument("action", nargs="?", choices=["list", "rm"], default="list")
    p.add_argument("id", nargs="?", help="session ID prefix")
    p.add_argument("--all", action="store_true", help="list sessions from every directory")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("-y", "--yes", action="store_true", help="rm: do not ask")
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("trace", help="inspect recorded model requests and responses")
    p.add_argument("id", nargs="?", help="session ID prefix (default: latest session here)")
    p.add_argument("--request", type=int, help="print request N as JSON")
    p.add_argument("--verify", action="store_true", help="verify every recorded request hash")
    p.add_argument("-o", "--output", help="--request: write to this file")
    p.set_defaults(func=cmd_trace)

    sub.add_parser("skills", help="list skills available in this directory").set_defaults(func=cmd_skills)

    p = sub.add_parser("mcp", help="MCP servers: list, add, remove, tools, call")
    p.set_defaults(func=cmd_mcp)
    m = p.add_subparsers(dest="action")
    m.add_parser("list", help="list configured servers")
    a = m.add_parser("add", help="add a server: `add NAME -- COMMAND [ARGS...]` or `add NAME --url URL`")
    a.add_argument("server", metavar="NAME")
    a.add_argument("--url", help="HTTP MCP server URL")
    a.add_argument("--header", action="append", default=[], metavar="NAME=VALUE")
    a.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    a.add_argument("--persistent", action="store_true", help="keep stdio server alive across calls")
    a.add_argument("argv", nargs="*", metavar="COMMAND")
    m.add_parser("remove", help="remove a server").add_argument("server", metavar="NAME")
    # 仅供 `mcp.py` 内部自拉起长驻 stdio 守护进程，通过 `argparse.SUPPRESS` 从用户 `--help` 隐藏。
    m.add_parser("_daemon", help=argparse.SUPPRESS).add_argument("server", metavar="NAME")
    t = m.add_parser("tools", help="list tools of a server")
    t.add_argument("server", metavar="NAME")
    t.add_argument("tool", nargs="?")
    t.add_argument("--json", action="store_true")
    c = m.add_parser("call", help="call a server tool with JSON arguments")
    c.add_argument("server", metavar="NAME")
    c.add_argument("tool")
    c.add_argument("arguments", nargs="?", default="{}")
    for x in (t, c):
        x.add_argument("--timeout", type=float, default=120.0)

    sub.add_parser("doctor", help="offline environment and security self-check").set_defaults(func=cmd_doctor)
    p = sub.add_parser("gc", help="reclaim disk space under ~/.freehand")
    p.add_argument("--days", type=float, default=30)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_gc)

    # 启动解析顺序：先以注册好的子命令名集合 `commands` 剥离可选的首条交互消息，再做 `--` 感知解析。
    commands = set(sub.choices)
    rest, first = first_message(sys.argv[1:] if argv is None else list(argv), commands)
    args = parse(parser, rest)
    args.first = first
    json_run = args.task is not None and args.json and not args.command
    if first is not None and args.task is not None:
        parser.error(f"give the task once: after -p, or as {first!r} without -p")
    # 尽早校验 `config.json` 语法与结构：任何子命令或会话启动前都必须阻断损坏配置，防止被静默覆写。
    from freehand import session
    try:
        session.read_settings()
    except session.SettingsError as exc:
        return startup_error(str(exc), "invalid_settings", json_run)
    if args.command:
        return int(args.func(args))
    cwd = Path.cwd()
    # 只收集用户显式传入的非空覆写项，未传项保持缺省以便按 `config.json` / 已有会话配置回落。
    overrides = {k: v for k, v in (("model", args.session_model), ("reasoning_effort", args.session_effort),
                                    ("provider", args.provider), ("api_base", args.api_base),
                                    ("api_key_env", args.api_key_env)) if v}
    # 通用 `openai-chat` 兼容协议没有单一公共默认 URL 与默认模型，未同时给出时立即报错退出。
    if args.provider == "openai-chat" and not (args.api_base and args.session_model):
        return startup_error("--provider openai-chat needs --api-base and --model.", "invalid_request", json_run)
    if args.task is not None:
        return run_print(args.task, cwd, overrides, args.json, cont=args.cont, resume=args.resume, fork=args.fork)
    return run_interactive(cwd, args, overrides)


if __name__ == "__main__":
    sys.exit(main())
