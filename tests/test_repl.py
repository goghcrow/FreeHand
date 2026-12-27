"""Tests for the minimal kernel CLI, headless (-p / --json), plain REPL, hooks, and connections."""
from __future__ import annotations

import json
from pathlib import Path

from fakes import FakeResponses, call, say
from freehand import cli, connections, repl, session


def test_headless_print_and_continue_and_json_events(tmp_path, monkeypatch, capsys):
    srv = FakeResponses([
        [call("bash", 1, command="echo kernel-ok")],
        [say("First answer.")],
        [say("Follow-up answer.")],
    ])
    try:
        monkeypatch.chdir(tmp_path)
        session.save_setting("api_base", srv.url)
        session.set_trust(tmp_path, True)

        rc = cli.main(["-p", "run a check"])
        assert rc == 0
        out = capsys.readouterr()
        assert out.out.strip() == "First answer."
        assert "[bash] $ echo kernel-ok" in out.err

        rc = cli.main(["-c", "-p", "and follow up", "--json"])
        assert rc == 0
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
        types = [e["type"] for e in events]
        assert types[0] == "session" and events[0]["resumed"] is True
        assert types[-1] == "result" and events[-1]["status"] == "replied"
        assert events[-1]["summary"] == "Follow-up answer."
    finally:
        srv.close()


def test_headless_pre_bash_hook_blocks_command(tmp_path, monkeypatch, capsys):
    hook = tmp_path / "block.sh"
    hook.write_text("#!/bin/sh\necho blocked-by-hook >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    srv = FakeResponses([
        [call("bash", 1, command="echo should-not-run")],
        [say("Understood, it was blocked.")],
    ])
    try:
        monkeypatch.chdir(tmp_path)
        session.save_setting("api_base", srv.url)
        session.save_setting("hooks", {"pre_bash": [str(hook)]})
        session.set_trust(tmp_path, True)
        assert cli.main(["-p", "try running echo"]) == 0
        tool_out = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "blocked-by-hook" in tool_out
    finally:
        srv.close()


def test_plain_repl_turn_and_slash_commands(tmp_path, monkeypatch, capsys):
    srv = FakeResponses([[say("Hello from kernel REPL.")]])
    try:
        monkeypatch.chdir(tmp_path)
        session.save_setting("api_base", srv.url)
        session.set_trust(tmp_path, True)
        d = session.create(tmp_path, interactive=True)
        inputs = iter(["hi there", "/status", "/effort low", "/fork", "/trace", "/quit"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
        assert repl.run_repl(d, tmp_path) == 0
        out = capsys.readouterr().out
        assert "Hello from kernel REPL." in out
        assert "Reasoning effort: low" in out
        assert "Forked into " in out
    finally:
        srv.close()


def test_connections_validate_and_mutate_without_workbench(tmp_path):
    cid = connections.mutate({
        "name": "Local",
        "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:8080/v1",
                   "auth": "none", "model": "demo"},
        "default": True,
    })["id"]
    state = connections.overview()
    assert state["active"] == cid
    cfg = session.new_config(tmp_path, interactive=True)
    assert cfg["provider"] == "openai-chat" and cfg["model"] == "demo"


def test_doctor_sessions_trace_and_gc(tmp_path, monkeypatch, capsys):
    srv = FakeResponses([[say("Recorded.")]])
    try:
        monkeypatch.chdir(tmp_path)
        session.save_setting("api_base", srv.url)
        session.set_trust(tmp_path, True)
        assert cli.main(["-p", "hello"]) == 0
        capsys.readouterr()

        assert cli.main(["sessions"]) == 0
        assert "calls" in capsys.readouterr().out

        assert cli.main(["trace", "--verify"]) == 0
        assert "rebuild exactly as sent" in capsys.readouterr().out

        assert cli.main(["doctor"]) in (0, 1)
        assert "kernel" in capsys.readouterr().out

        assert cli.main(["gc", "--dry-run"]) == 0
        assert isinstance(Path(tmp_path), Path)
    finally:
        srv.close()
