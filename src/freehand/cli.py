"""Minimal CLI entry point for the kernel branch: headless (-p / --json), plain REPL, and core subcommands."""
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

from freehand import __version__, safepath
from freehand.runtime import agent as runtime
from freehand.runtime import auth, calltrace, osutil, providers

KEY_SERVICES = {
    "openai": ("OpenAI", providers.RESPONSES, "OPENAI_API_KEY"),
    "anthropic": ("Anthropic", providers.ANTHROPIC, "ANTHROPIC_API_KEY"),
    "openrouter": ("OpenRouter", providers.CHAT, "OPENROUTER_API_KEY"),
    "aimlapi": ("AI/ML API", providers.CHAT, "AIMLAPI_API_KEY"),
    "gemini": ("Google Gemini", providers.CHAT, "GEMINI_API_KEY"),
    "deepseek": ("DeepSeek", providers.CHAT, "DEEPSEEK_API_KEY"),
    "kimi": ("Moonshot Kimi", providers.CHAT, "MOONSHOT_API_KEY"),
    "kimi-cn": ("Moonshot Kimi (CN)", providers.CHAT, "MOONSHOT_API_KEY"),
    "qwen": ("Alibaba Qwen", providers.CHAT, "DASHSCOPE_API_KEY"),
    "qwen-cn": ("Alibaba Qwen (CN)", providers.CHAT, "DASHSCOPE_API_KEY"),
    "zai": ("Z.ai GLM", providers.CHAT, "ZAI_API_KEY"),
    "zhipu": ("Zhipu GLM (CN)", providers.CHAT, "ZHIPU_API_KEY"),
    "minimax": ("MiniMax", providers.CHAT, "MINIMAX_API_KEY"),
    "minimax-cn": ("MiniMax (CN)", providers.CHAT, "MINIMAX_API_KEY"),
    "xai": ("xAI", providers.CHAT, "XAI_API_KEY"),
    "groq": ("Groq", providers.CHAT, "GROQ_API_KEY"),
    "mistral": ("Mistral", providers.CHAT, "MISTRAL_API_KEY"),
    "bedrock": ("Amazon Bedrock", providers.ANTHROPIC, "AWS_BEARER_TOKEN_BEDROCK"),
    "bedrock-openai": ("Bedrock (OpenAI API)", providers.CHAT, "AWS_BEARER_TOKEN_BEDROCK"),
    "azure": ("Azure OpenAI", providers.RESPONSES, "AZURE_OPENAI_API_KEY"),
    "azure-claude": ("Azure Foundry Claude", providers.ANTHROPIC, "ANTHROPIC_FOUNDRY_API_KEY"),
}
GOOGLE_SERVICES = {"vertex": ("Google Vertex AI", providers.CHAT),
                   "vertex-claude": ("Vertex AI Claude", providers.ANTHROPIC)}
UNTRUSTED_HEADLESS = ("This folder is not trusted, so its AGENTS.md and project skills are left out. To load them, "
                      "run `freehand` here once and trust the folder.")
VALUE_OPTIONS = {"-p", "--print", "--model", "--effort", "--provider", "--api-base", "--api-key-env"}


def plan_line() -> str:
    return f"Using your ChatGPT plan. Manage usage: {auth.USAGE_URL}"


def read_secret(prompt: str) -> str:
    if sys.stdin.isatty():
        import getpass
        return getpass.getpass(prompt).strip()
    return sys.stdin.readline().strip()


def key_target(args: argparse.Namespace) -> tuple[str, str | None, str] | None:
    if args.key_env:
        return args.key_env, None, args.key_env
    return KEY_SERVICES.get(args.service)


def save_key(label: str, provider: str | None, name: str, key: str, default: bool = False,
             service: str | None = None, places: dict[str, str] | None = None,
             model: str | None = None) -> tuple[list[str], bool]:
    from freehand import session
    store = auth.Store()
    others = store.has_login() or any(providers.api_key(v[2]) for v in KEY_SERVICES.values())
    store.set_api_key(name, key)
    said = [f"Saved in {store.path} (only your account can read it). It is used when "
            f"{name} is not set in the environment."]
    if provider is None:
        return said + [f'Name it in the settings that use it: "api_key_env": "{name}".'], False
    extra = session.service_settings(service or "", places, model)
    settings = session.load_settings()
    current = settings.get("provider") or providers.RESPONSES
    same_service = current == provider and all(settings.get(k) == v for k, v in extra.items() if k != "model")
    if default or (not same_service and not others):
        dropped = session.set_default_provider(provider, extra)
        said.append(f"New sessions use {label}" + (f" (removed the previous provider's {', '.join(dropped)} from "
                                                   f"{session.settings_path()})." if dropped else "."))
        return said, False
    return said, not same_service


def read_line(prompt: str, offered: str = "") -> str:
    if not sys.stdin.isatty():
        return offered
    print(f"{prompt} [{offered}]: " if offered else f"{prompt}: ", end="", flush=True)
    return sys.stdin.readline().strip() or offered


def ask_places(args: argparse.Namespace, label: str) -> dict[str, str] | None:
    from freehand import session
    places: dict[str, str] = {}
    for place, offered in ({} if args.key_env else session.service_places(args.service)).items():
        places[place] = (getattr(args, place, None) or read_line(f"{label} {place}", offered)).strip()
        problem = session.place_problem(place, places[place])
        if problem:
            print(problem + (f" Pass --{place}." if not places[place] else ""), file=sys.stderr)
            return None
    return places


def login_google(args: argparse.Namespace) -> int:
    from freehand import session
    label, provider = GOOGLE_SERVICES[args.service]
    problem = auth.google_problem()
    if problem == auth.GOOGLE_INSTALL:
        print(problem, file=sys.stderr)
        return 1
    try:
        places = ask_places(args, label)
    except KeyboardInterrupt:
        print()
        return 1
    if places is None:
        return 1
    dropped = session.set_default_provider(provider, session.service_settings(args.service, places))
    print(f"New sessions use {label} in the project {places['project']}" + (
        f" (removed the previous provider's {', '.join(dropped)} from {session.settings_path()})." if dropped else "."))
    if problem:
        print(problem, file=sys.stderr)
    return 0


def login_key(args: argparse.Namespace, label: str, provider: str | None, name: str) -> int:
    from freehand import session
    preset = {} if args.key_env else session.SERVICES.get(args.service) or {}
    model = None
    try:
        places = ask_places(args, label)
        if places is None:
            return 1
        if preset.get("deployment"):
            model = (args.deployment or read_line(f"{label} deployment name", str(preset.get("model") or ""))).strip()
    except KeyboardInterrupt:
        print()
        return 1
    try:
        key = read_secret(f"{label} API key (not shown): ")
    except (EOFError, KeyboardInterrupt):
        print()
        return 1
    if not key:
        print("No key given; nothing was saved.", file=sys.stderr)
        return 1
    said, other_default = save_key(label, provider, name, key, default=args.default, service=args.service,
                                   places=places, model=model)
    print("\n".join(said))
    if other_default:
        extra = session.service_settings(args.service or "", places, model)
        flags = f"--provider {provider}" + (
            f" --api-base {extra['api_base']} --api-key-env {name}" if extra.get("api_base") else "") + (
            f" --model {extra['model']}" if preset.get("deployment") else "")
        print(f"Use it with `freehand {flags}`, or make it the default: `freehand login {args.service} --default`.")
    return 0


def remote_sign_in(port: int = auth.DEFAULT_PORT) -> str | None:
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return (f"This is a remote machine: the sign-in ends at 127.0.0.1:{port} here. Forward that port from "
                f"your own computer first (ssh -L {port}:127.0.0.1:{port} <this host>), then open the link there.")
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return (f"This is a container: the sign-in ends at 127.0.0.1:{port} inside it, which your browser cannot "
                "reach. Sign in on your own machine instead (see docs/container.md), or publish the port.")
    return None


def cmd_login(args: argparse.Namespace) -> int:
    if args.service in GOOGLE_SERVICES and not args.key_env:
        return login_google(args)
    target = key_target(args)
    if target:
        return login_key(args, *target)
    store = auth.Store()
    hint = remote_sign_in(args.port)
    if hint:
        print(hint, file=sys.stderr)
    try:
        acct, first = auth.login(store, new_account=args.new_account, port=args.port,
                                 open_browser=(lambda url: None) if args.no_browser or hint else None)
    except auth.AuthError as exc:
        print(f"Sign-in failed: {exc}", file=sys.stderr)
        return 1
    print(f"Signed in with ChatGPT as {acct.get('email') or acct['subject']}.")
    if not acct.get("plan_usage"):
        print("Plan usage was not granted, so Freehand cannot use your ChatGPT plan with this sign-in. Run "
              "`freehand login` again and allow it, or use your own API key (`freehand login openai`).")
        return 1
    if first:
        print("\nYou're using your ChatGPT plan\n"
              "Freehand's requests count toward your ChatGPT plan usage. You can cap Freehand's weekly share or check "
              f"your usage at {auth.USAGE_URL}\n")
    print(plan_line())
    if args.default:
        from freehand import session
        session.set_default_provider(providers.RESPONSES)
    return 0


def cmd_logout(args: argparse.Namespace) -> int:
    store = auth.Store()
    target = key_target(args)
    if target:
        print(f"Removed the saved {target[0]} API key." if store.set_api_key(target[2], None)
              else f"No {target[0]} API key is saved.")
        return 0
    if not store.active() or not store.active().get("refresh_token"):
        print("Not signed in.")
        return 0
    if auth.logout(store):
        print("Signed out; the refresh token was revoked.")
    else:
        print("Signed out locally, but revocation could not be confirmed. To be sure, disconnect Freehand in ChatGPT "
              "Settings > Security and login > Sign in with ChatGPT.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from freehand import session
    store = auth.Store()
    acct = store.active()
    signed_in = bool(acct and acct.get("refresh_token"))
    if signed_in:
        print(f"Signed in with ChatGPT as {acct.get('email') or acct['subject']}")
        if acct.get("plan_usage"):
            print(plan_line())
        else:
            print("Plan usage is not enabled for this sign-in; run `freehand login` again and allow it.")
        left = float(acct.get("expires_at") or 0) - time.time()
        print(f"Access token: {'valid for %d min' % (left // 60) if left > 0 else 'expired'} (refreshed automatically)")
    else:
        print("Not signed in with ChatGPT (`freehand login`).")
    saved = store.api_keys()
    names = sorted({v[2] for v in KEY_SERVICES.values()} | set(saved))
    found = [(n, "environment" if os.environ.get(n) else "saved") for n in names if os.environ.get(n) or n in saved]
    for name, where in found:
        print(f"API key {name}: {where}")
    if not found:
        print("No API keys (`freehand login openai`, `freehand login anthropic`, or the environment).")
    settings = session.load_settings()
    print(f"Provider of new sessions: {settings.get('provider') or providers.RESPONSES}"
          + (" (through the gateway in config.json)" if session.gateway() else ""))
    print(f"Credentials: {store.path}")
    return 0 if signed_in or found else 1


def cmd_models(args: argparse.Namespace) -> int:
    from freehand import connections, session
    if getattr(args, "sync", False):
        try:
            count = session.sync_catalog(url=args.catalog_url or None)
        except Exception as exc:  # noqa: BLE001
            print(f"Could not sync model catalog: {exc}", file=sys.stderr)
            return 1
        print(f"Synced {count} model entries into {auth.home() / 'models.json'}." if count else
              "Catalog sync is disabled (`model_catalog_url` is empty/null) or returned no entries.")
        return 0
    settings, gw = session.load_settings(), None if args.provider else session.gateway()
    name = args.provider or settings.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    mine = (settings.get("provider") or providers.RESPONSES) == name
    if not args.provider:
        cfg = session.new_config(Path.cwd(), interactive=False)
        saved = connections.saved_models(cfg)
        if saved is not None:
            for slug in saved:
                print(slug)
            return 0
    if gw:
        key = providers.request_key(str(gw.get("api_key_env") or ""))
        models = auth.list_models(key, str(gw["api_base"]))
    elif mine and settings.get("auth") == "google":
        print(auth.google_problem() or "Vertex AI does not list its models here; pass --model, like "
              "google/gemini-4-neon or claude-opus-5-5.", file=sys.stderr)
        return 1
    else:
        base = str((settings.get("api_base") if mine else None) or prov.api_base)
        cfg = {"provider": name, "api_base": base,
               **({"auth": settings["auth"]} if mine and settings.get("auth") else {}),
               **({"api_key_env": settings["api_key_env"]} if mine and settings.get("api_key_env") else {})}
        if name == providers.RESPONSES and base.rstrip("/") == prov.api_base and runtime.plan_signs(cfg):
            try:
                token = auth.Store().access_token()
            except auth.AuthError as exc:
                print(exc, file=sys.stderr)
                return 1
            models = session.refresh_models(token, base)
        else:
            key = None if cfg.get("auth") == "none" else providers.request_key(providers.key_env(cfg, prov))
            if not key and name != providers.CHAT and cfg.get("auth") != "none":
                print(f"No credentials for {name}: run `freehand login` or set {prov.api_key_env}.", file=sys.stderr)
                return 1
            models = (session.refresh_models(key or "", base, name) if name == providers.ANTHROPIC
                      else auth.list_models(key, base))
    for m in models:
        if m.get("visibility", "list") == "list" and m.get("slug"):
            print(m["slug"])
    return 0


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


def startup_error(problem: str, code: str, as_json: bool) -> int:
    print(problem, file=sys.stderr)
    if as_json:
        print(json.dumps({"type": "result", "status": "error", "error_code": code, "summary": problem}), flush=True)
    return 2


def run_print(task: str, cwd: Path, overrides: dict[str, Any], as_json: bool = False, *, cont: bool = False,
              resume: str | None = None, fork: bool = False) -> int:
    from freehand import repl, session, usercommands
    if task.strip() == "-":
        task = sys.stdin.read()
    if not task.strip():
        return startup_error("No task: give it after -p, or use `-p -` and write it to standard input.",
                             "empty_task", as_json)
    d: Path | None = None
    if resume:
        matches = session.matching_sessions(resume)
        if len(matches) != 1:
            return startup_error(f"No single session matches {resume!r} (see `freehand sessions --all`).",
                                 "session_not_unique" if matches else "session_not_found", as_json)
        d = matches[0]
    elif cont or resume is not None:
        found = session.for_cwd(cwd, interactive_only=False)
        if found:
            d = found[0]["path"]
        else:
            print("No earlier session in this directory; starting a new one.", file=sys.stderr)
    if d is not None and fork:
        before = d.name
        d = session.fork(d)
        print(f"Forked {before} into {d.name}.", file=sys.stderr)
    json_out = sys.stdout if as_json else None
    if d is not None:
        bound = [k for k in ("provider", "api_base", "api_key_env") if k in overrides]
        if bound:
            flags = ", ".join("--" + k.replace("_", "-") for k in bound)
            print(f"Ignored for a resumed session: {flags}.", file=sys.stderr)
        rc, summary = repl.run_headless(d, json_out=json_out, message=task.strip(),
                                        overrides={k: v for k, v in overrides.items() if k not in bound})
    else:
        trusted = session.trust(cwd) is True
        if not trusted and (session.project_files(cwd) or session.skills(cwd) != session.skills(cwd, project=False)):
            print(UNTRUSTED_HEADLESS, file=sys.stderr)
        d = session.create(cwd, interactive=False, overrides=overrides)
        agent = runtime.Agent(d)
        agent.load_config()
        problem = session.credentials_problem(agent.cfg)
        if problem:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(calltrace.trace_dir(d), ignore_errors=True)
            return startup_error(problem, "credentials", as_json)
        task = usercommands.expand(cwd, task.strip(), project=trusted, taken=repl.COMMANDS) or task.strip()
        (d / "task.md").write_text(session.context_block(cwd, project=trusted) + task + "\n", encoding="utf-8")
        rc, summary = repl.run_headless(d, json_out=json_out)
    if summary:
        print(summary, file=sys.stdout if rc == 0 else sys.stderr)
    return rc


def first_message(argv: list[str], commands: set[str]) -> tuple[list[str], str | None]:
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            return argv, None
        if arg.startswith("-"):
            i += 2 if arg in VALUE_OPTIONS else 1
            if arg == "--resume" and i < len(argv) and not argv[i].startswith("-") and argv[i] not in commands:
                i += 1
            continue
        if arg in commands:
            return argv, None
        return argv[:i] + argv[i + 1:], arg
    return argv, None


def parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    cut = argv.index("--") if "--" in argv else -1
    if cut > 0 and "mcp" in argv[:cut]:
        args = parser.parse_args(argv[:cut])
        if getattr(args, "action", None) == "add":
            args.argv = argv[cut + 1:]
            return args
    return parser.parse_args(argv)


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


def run_interactive(cwd: Path, args: argparse.Namespace, overrides: dict[str, Any]) -> int:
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
        if session.trust(cwd) is None and ask_trust(cwd) is None:
            return 0
        d = session.create(cwd, interactive=True, overrides=overrides)
    return repl.run_repl(d, cwd, first=getattr(args, "first", None), overrides=overrides, resumed=resumed)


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
            with session.locked(d):
                safepath.remove(session.sessions_dir(), d)
                trace = calltrace.trace_dir(d)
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


def cmd_trace(args: argparse.Namespace) -> int:
    from freehand import session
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
    if args.request is not None:
        if args.request not in r.requests:
            print(f"No request {args.request}; this session has 1 to {max(r.requests)}.", file=sys.stderr)
            return 1
        text = json.dumps(r.body(args.request), indent=1, ensure_ascii=False) + "\n"
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"Request {args.request} written to {args.output}"
                  + ("" if r.check(args.request) else " (it does NOT match the recorded hash)"))
        else:
            sys.stdout.write(text)
        return 0
    if args.verify:
        bad = [n for n in r.requests if not r.check(n)]
        print(f"{len(r.requests) - len(bad)} of {len(r.requests)} requests rebuild exactly as sent"
              + (f"; these do not: {', '.join(map(str, bad))}" if bad else ""))
        return 1 if bad else 0
    edits: dict[int, list[dict]] = {}
    for ev in r.edits:
        edits.setdefault(ev["turn"], []).append(ev)
    size = sum(f.stat().st_size for f in calltrace.trace_dir(d).iterdir()) / 1e6
    failed = sum(1 for rs in r.responses.values() for x in rs if not x.get("ok"))
    print(f"{d.name} · {len(r.requests)} requests ({failed} failed) · {sum(map(len, edits.values()))} context edits · "
          f"trace {size:.1f} MB")
    print(f"{'#':>4}  {'turn':>4}  {'items':>5}  {'new':>4}  outcome")
    for n, rec in r.requests.items():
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
    if action == "_daemon":
        return mcp.serve_daemon(args.server, spec)
    try:
        if action == "call":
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
                return 1 if result.get("isError") else 0
            tools = client.tools()
            if args.json:
                print(json.dumps(tools, ensure_ascii=False, indent=1))
            elif args.tool:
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


def _proxy_display(value: str) -> str:
    scheme = re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", value)
    start = scheme.end() if scheme else 0
    at = value.rfind("@")
    return f"{value[:start]}***{value[at:]}" if at >= start else value


def cmd_doctor(args: argparse.Namespace) -> int:
    from freehand import session
    ok = True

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
    shell_bin = osutil.find_bash()
    row(bool(shell_bin), "shell", shell_bin or osutil.NO_BASH)
    cfg = session.new_config(Path.cwd(), interactive=True)
    prob = session.credentials_problem(cfg)
    row(prob is None, "credentials",
        "configured" if prob is None else "not configured — run `freehand login` or set an API key")
    home = auth.home()
    fp = home / "auth.json"
    if fp.exists():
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


def cmd_gc(args: argparse.Namespace) -> int:
    from freehand import session
    home = auth.home()
    cutoff = time.time() - max(0.0, float(args.days)) * 86400.0
    dry = bool(args.dry_run)
    freed = 0
    actions: list[str] = []

    def remove(path: Path, label: str) -> None:
        nonlocal freed
        try:
            safepath.check_within(home, path)
        except (safepath.OutsideRoot, OSError):
            actions.append(f"  skipped {label}: it is reached through a link or is not under {home}")
            return
        size = 0 if osutil.is_link(path) else _dir_bytes(path)
        freed += size
        actions.append(f"  {'would remove' if dry else 'removed'} {label} ({_fmt_bytes(size)})")
        if not dry:
            try:
                safepath.remove(home, path)
            except (safepath.OutsideRoot, OSError) as exc:
                actions.append(f"  could not remove {label}: {exc}")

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
    sess_dir = session.sessions_dir()
    known_ids = ({d.name for d in sess_dir.iterdir() if d.is_dir()} if sess_dir.is_dir() else set()) | trashed_ids
    trace_root = home / "trace"
    if trace_root.is_dir():
        for entry in sorted(trace_root.iterdir()):
            if entry.is_dir() and entry.name not in known_ids:
                remove(entry, f"trace/{entry.name} (orphaned)")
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


def utf8_when_redirected() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            if not stream.isatty() and stream is sys.stdin:
                stream.reconfigure(encoding="utf-8-sig", errors="replace", newline=None)
            elif not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="freehand",
                                     description="Minimal Freehand kernel: headless (-p / --json) and plain REPL.")
    parser.add_argument("--version", action="version", version=f"freehand {__version__}")
    parser.add_argument("-p", "--print", dest="task", metavar="TASK",
                        help="run TASK headlessly (activity to stderr, final reply to stdout; `-p -` reads stdin)")
    parser.add_argument("--json", action="store_true", help="with -p: print one JSON event per line on stdout")
    parser.add_argument("-c", "--continue", dest="cont", action="store_true",
                        help="continue the most recent session in this directory")
    parser.add_argument("--resume", nargs="?", const="", metavar="SESSION",
                        help="resume a session by ID prefix, or pick one from this directory")
    parser.add_argument("--fork", "--fork-session", dest="fork", action="store_true",
                        help="with --resume or -c: continue in a copy of the session")
    parser.add_argument("--model", dest="session_model", help="model for this session")
    parser.add_argument("--effort", dest="session_effort",
                        choices=["none", "low", "medium", "high", "xhigh", "max", "persistent"],
                        help="reasoning effort for this session")
    parser.add_argument("--provider", choices=list(providers.PROVIDERS),
                        help="model API: openai-responses, anthropic, or openai-chat")
    parser.add_argument("--api-base", help="API base URL")
    parser.add_argument("--api-key-env", help="environment variable holding the API key")

    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("login", help="sign in with ChatGPT, or save an API key (`login openai`, `login anthropic`)")
    p.add_argument("service", nargs="?", default="chatgpt", choices=["chatgpt", *KEY_SERVICES, *GOOGLE_SERVICES])
    p.add_argument("--key-env", metavar="NAME", help="save key under this environment variable name")
    p.add_argument("--default", action="store_true", help="make this the default provider for new sessions")
    p.add_argument("--region", help="region for Bedrock")
    p.add_argument("--resource", help="resource name for Azure")
    p.add_argument("--deployment", help="deployment name for Azure")
    p.add_argument("--project", help="Google Cloud project for Vertex AI")
    p.add_argument("--new-account", action="store_true", help="register another ChatGPT account")
    p.add_argument("--port", type=int, default=auth.DEFAULT_PORT, help="local callback port (default 1455)")
    p.add_argument("--no-browser", action="store_true", help="print the sign-in link instead of opening a browser")
    p.set_defaults(func=cmd_login)

    p = sub.add_parser("logout", help="revoke ChatGPT sign-in or remove a saved API key")
    p.add_argument("service", nargs="?", default="chatgpt", choices=["chatgpt", *KEY_SERVICES])
    p.add_argument("--key-env", metavar="NAME", help="remove key saved under this variable name")
    p.set_defaults(func=cmd_logout)

    sub.add_parser("status", help="show credentials and default provider").set_defaults(func=cmd_status)

    p = sub.add_parser("models", help="list models, or sync pricing/context windows")
    p.add_argument("--provider", choices=list(providers.PROVIDERS), help="default: provider of new sessions")
    p.add_argument("--sync", action="store_true", help="refresh models.json from the model catalog")
    p.add_argument("--catalog-url", help="override the catalog JSON URL for --sync")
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

    commands = set(sub.choices)
    rest, first = first_message(sys.argv[1:] if argv is None else list(argv), commands)
    args = parse(parser, rest)
    args.first = first
    json_run = args.task is not None and args.json and not args.command
    if first is not None and args.task is not None:
        parser.error(f"give the task once: after -p, or as {first!r} without -p")
    from freehand import session
    try:
        session.read_settings()
    except session.SettingsError as exc:
        return startup_error(str(exc), "invalid_settings", json_run)
    if args.command:
        return int(args.func(args))
    cwd = Path.cwd()
    overrides = {k: v for k, v in (("model", args.session_model), ("reasoning_effort", args.session_effort),
                                    ("provider", args.provider), ("api_base", args.api_base),
                                    ("api_key_env", args.api_key_env)) if v}
    if args.provider == "openai-chat" and not (args.api_base and args.session_model):
        return startup_error("--provider openai-chat needs --api-base and --model.", "invalid_request", json_run)
    if args.session_effort and not (args.cont or args.resume is not None):
        probe = session.new_config(cwd, interactive=False,
                                   overrides={k: v for k, v in overrides.items() if k != "reasoning_effort"})
        offered = session.model_efforts(probe)
        if args.session_effort not in offered:
            problem = (f"{probe.get('model')} takes the reasoning effort {', '.join(offered)}." if offered else
                       f"The reasoning effort of {probe.get('model')} cannot be set.")
            return startup_error(problem, "invalid_request", json_run)
    if args.task is not None:
        return run_print(args.task, cwd, overrides, args.json, cont=args.cont, resume=args.resume, fork=args.fork)
    return run_interactive(cwd, args, overrides)


if __name__ == "__main__":
    sys.exit(main())
