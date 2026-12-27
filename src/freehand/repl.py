"""Minimal stdlib runner: headless (-p), JSONL events (--json), and a plain line-based REPL."""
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

JSON_SCHEMA = 1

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
ALIASES = {"/exit": "/quit", "/clear": "/new", "/branch": "/fork"}


class JsonEvents:
    """`freehand -p --json`: one JSON object per line on stdout for what the agent does."""

    STREAM = {"response.output_text.delta": "text", "response.reasoning_summary_text.delta": "reasoning"}

    def __init__(self, out: Any) -> None:
        self.out = out

    def emit(self, obj: dict[str, Any]) -> None:
        self.out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.out.flush()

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
            self.emit({"type": "context_edit", **{k: v for k, v in data.items()}})
        elif kind in ("retry", "transport_fallback", "compaction_start", "compaction", "compaction_failed"):
            self.emit({"type": kind, **data})

    def finish_line(self) -> None:
        pass


class PlainRenderer:
    """Minimal plain-text observer with zero terminal control sequences."""

    def __init__(self, out: Any = None, *, stream_text: bool = True) -> None:
        self.out = out or sys.stderr
        self.stream_text = stream_text
        self._inline = False

    def finish_line(self) -> None:
        if self._inline:
            self.out.write("\n")
            self.out.flush()
            self._inline = False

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
                cmd = str(args.get("command") or "").strip().splitlines()
                head = cmd[0][:120] + (" …" if len(cmd) > 1 or len(cmd[0]) > 120 else "") if cmd else ""
                self._say(f"[bash] $ {head}")
            else:
                self._say(f"[{name}] {json.dumps(args, ensure_ascii=False)[:120]}")
        elif kind == "tool_end":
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
        elif kind == "compaction":
            self._say(f"[compaction] {data.get('tokens_before')} -> {data.get('estimated_tokens_after')} tokens")
        elif kind == "error":
            self._say(f"[error] {data.get('message') or data}")


def status_text(agent: Agent) -> str:
    m, cfg = agent.meta, agent.cfg
    cost = f" · ${m['cost_usd']:.2f}" if m.get("cost_known", True) else ""
    win = f" / {int(cfg['context_window']):,}" if cfg.get("context_window") else ""
    return (f"{cfg.get('provider')} · {cfg.get('model')} ({cfg.get('reasoning_effort')}) · "
            f"turn {m.get('turn', 0)} · ctx {m.get('last_context_tokens', 0):,}{win}{cost}")


def run_headless(session_dir: Path, *, json_out: Any = None, message: str | None = None,
                 overrides: dict[str, Any] | None = None) -> tuple[int, str]:
    """Run a session without interactive input: one task.md or one follow-up message."""
    agent = Agent(session_dir)
    agent.log_to_stderr = False
    try:
        saved_cfg = json.loads(osutil.read_text(session_dir / "config.json"))
    except (OSError, ValueError):
        saved_cfg = {}
    workdir = Path((saved_cfg.get("workdir") if isinstance(saved_cfg, dict) else None) or Path.cwd())
    hooks.attach(agent, session_dir, workdir)
    renderer: Any = JsonEvents(json_out) if json_out is not None else PlainRenderer(sys.stderr, stream_text=False)
    agent.observer = renderer
    if json_out is not None:
        renderer.emit({"type": "session", "schema": JSON_SCHEMA, "id": session_dir.name, "path": str(session_dir),
                       "version": __version__, "resumed": message is not None})
    tidied: list[bool] = []

    def startup_error(problem: str, code: str) -> tuple[int, str]:
        print(problem, file=sys.stderr)
        if json_out is not None:
            renderer.emit({"type": "result", "status": "error", "summary": problem, "session": str(session_dir),
                           "error_code": code})
        return 2, ""

    def stopped() -> None:
        tidied.append(True)
        renderer.finish_line()
        agent.interrupted()
        agent.finish("interrupted", "interrupted by the user")

    try:
        if message is None:
            rc = agent.run()
            status, summary = str(agent.meta["status"]), agent.meta.get("finish_summary")
        else:
            agent.start()
            session.apply_run_overrides(agent.cfg, overrides or {})
            problem = session.credentials_problem(agent.cfg)
            if problem:
                return startup_error(problem, "credentials")
            trusted = agent.cfg.get("project_instructions", True) is not False
            message = usercommands.expand(workdir, message, project=trusted, taken=COMMANDS) or message
            status, summary = agent.submit(message, on_cancel=stopped, interactive=False)
            rc = 1 if status in ("error", "stopped_usage_limit") else 0
    except SessionBusy as exc:
        return startup_error(str(exc), "session_busy")
    except KeyboardInterrupt:
        if not tidied:
            stopped()
        if json_out is None:
            return 130, ""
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


def _open_session(session_dir: Path, cwd: Path, renderer: PlainRenderer,
                  overrides: dict[str, Any] | None = None, *, resumed: bool = False) -> Agent:
    agent = Agent(session_dir)
    agent.log_to_stderr = False
    agent.observer = renderer
    hooks.attach(agent, session_dir, cwd)
    agent.start()
    if resumed and overrides:
        bound = [k for k in ("provider", "api_base", "api_key_env") if k in overrides]
        if bound:
            print(f"Ignored for a resumed session: {', '.join('--' + k.replace('_', '-') for k in bound)}.",
                  file=sys.stderr)
        session.apply_run_overrides(agent.cfg, {k: v for k, v in overrides.items() if k not in bound})
    return agent


def _discard_unused(agent: Agent) -> None:
    if not agent.items and not agent.meta.get("model_calls"):
        shutil.rmtree(agent.h, ignore_errors=True)
        shutil.rmtree(calltrace.trace_dir(agent.h), ignore_errors=True)


def run_repl(session_dir: Path, cwd: Path, *, first: str | None = None,
             overrides: dict[str, Any] | None = None, resumed: bool = False) -> int:
    """Minimal line-based interactive REPL over stdlib input()/readline."""
    readline: Any = None
    history_path = auth.home() / "history"
    with contextlib.suppress(ImportError, OSError):
        import readline as _readline
        readline = _readline
        if history_path.exists():
            readline.read_history_file(str(history_path))

    renderer = PlainRenderer(sys.stdout, stream_text=True)
    agent = _open_session(session_dir, cwd, renderer, overrides, resumed=resumed)
    hooks.run_event("on_session_start", {"session": agent.h.name, "cwd": str(cwd)}, cwd=cwd)
    print(f"Freehand {__version__} (kernel) · {status_text(agent)} · session {agent.h.name}")
    print("Type a message, or /help for commands.")

    def trusted() -> bool:
        return agent.cfg.get("project_instructions", True) is not False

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
            _discard_unused(agent)
            fresh = session.create(cwd, interactive=True, overrides=overrides)
            new_agent = _open_session(fresh, cwd, renderer)
            print(f"Started session {new_agent.h.name}")
            return False, new_agent
        if cmd == "/fork":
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
            gw = agent.cfg.get("gateway")
            if gw:
                route = session.gateway_route(arg, gw)
                if route["provider"] != agent.provider.name:
                    agent.switch_api(arg, route["provider"],
                                     **{k: v for k, v in route.items() if k not in ("model", "provider")})
                else:
                    agent.cfg.update(route)
            else:
                agent.cfg["model"] = arg
            agent.cfg.update(session.model_changes(agent.cfg, arg))
            session.save_session_setting(agent.cfg, "model", arg)
            print(f"Switched model: {status_text(agent)}")
            return False, agent
        if cmd == "/effort":
            offered = session.model_efforts(agent.cfg)
            if not arg:
                print(f"Current effort: {agent.cfg.get('reasoning_effort')} (available: {', '.join(offered)})")
                return False, agent
            if offered and arg not in offered:
                print(f"Choose one of: {', '.join(offered)}")
                return False, agent
            agent.cfg["reasoning_effort"] = arg
            session.save_session_setting(agent.cfg, "reasoning_effort", arg)
            print(f"Reasoning effort: {arg}")
            return False, agent
        if cmd == "/context":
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
                    print()
                    break
                except KeyboardInterrupt:
                    print()
                    continue
            if not text:
                continue
            head = text.split(None, 1)[0]
            if head in COMMANDS or head in ALIASES:
                done, agent = handle_command(text)
                if done:
                    break
                continue
            expanded = usercommands.expand(cwd, text, project=trusted(), taken=COMMANDS)
            message = expanded or text
            problem = session.credentials_problem(agent.cfg)
            if problem:
                print(problem, file=sys.stderr)
                continue
            if not agent.items:
                message = session.context_block(cwd, project=trusted()) + message
            try:
                status, summary = agent.submit(message, interactive=True)
                renderer.finish_line()
                if status == "error" and summary:
                    print(f"[error] {summary}", file=sys.stderr)
                hooks.run_event("post_turn", {"session": agent.h.name, "cwd": str(cwd), "status": status}, cwd=cwd)
            except (KeyboardInterrupt, Cancelled):
                renderer.finish_line()
                agent.interrupted()
                print("[interrupted]", file=sys.stderr)
            except SessionBusy as exc:
                print(exc, file=sys.stderr)
            except providers.HTTPStatusError as exc:
                print(f"HTTP {exc.status}: {exc.body}", file=sys.stderr)
    finally:
        hooks.run_event("on_session_end", {"session": agent.h.name, "cwd": str(cwd)}, cwd=cwd)
        _discard_unused(agent)
        if readline is not None:
            with contextlib.suppress(OSError):
                history_path.parent.mkdir(parents=True, exist_ok=True)
                readline.write_history_file(str(history_path))
    return 0
