"""API-key credential storage, private home permissions, and model listing."""
from __future__ import annotations

import io
import json
import os
import stat

from freehand import cli
from freehand.runtime import auth


def test_store_saves_reads_and_removes_api_keys_privately(isolated_home):
    store = auth.Store()
    assert store.api_keys() == {}
    assert store.set_api_key("OPENAI_API_KEY", None) is False

    assert store.set_api_key("OPENAI_API_KEY", "sk-test-123") is True
    if os.name != "nt":
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert store.api_keys() == {"OPENAI_API_KEY": "sk-test-123"}
    assert json.loads(store.path.read_text(encoding="utf-8")) == {"api_keys": {"OPENAI_API_KEY": "sk-test-123"}}

    assert store.set_api_key("ANTHROPIC_API_KEY", "sk-ant-456") is True
    assert store.api_keys() == {"OPENAI_API_KEY": "sk-test-123", "ANTHROPIC_API_KEY": "sk-ant-456"}

    assert store.set_api_key("OPENAI_API_KEY", None) is True
    assert store.api_keys() == {"ANTHROPIC_API_KEY": "sk-ant-456"}
    assert store.set_api_key("OPENAI_API_KEY", None) is False


def test_cli_login_status_and_logout_round_trip(isolated_home, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("sk-openai-secret\n"))
    assert cli.main(["login", "openai"]) == 0
    assert "Saved in" in capsys.readouterr().out
    assert auth.Store().api_keys() == {"OPENAI_API_KEY": "sk-openai-secret"}

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY: saved" in out
    assert "sk-openai-secret" not in out

    assert cli.main(["logout", "openai"]) == 0
    assert "Removed the saved OpenAI API key." in capsys.readouterr().out
    assert auth.Store().api_keys() == {}
    assert cli.main(["status"]) == 1


def test_list_models_reads_both_data_and_models_shapes(monkeypatch):
    monkeypatch.setattr(auth, "get_json",
                        lambda url, token=None, timeout=5: {"data": [{"id": "gpt-x"}, {"object": "model"}]})
    assert auth.list_models("sk-test") == [{"slug": "gpt-x", "name": "gpt-x"}]

    monkeypatch.setattr(auth, "get_json", lambda url, token=None, timeout=5: {"models": [
        {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "visibility": "list"},
        {"slug": "internal-x", "display_name": "X", "visibility": "hide"},
    ]})
    assert auth.list_models("sk-test") == [{"slug": "gpt-6.1-sol", "name": "GPT-6.1 Sol"}]


def test_error_code_extracts_nested_and_flat_codes():
    assert auth.error_code('{"error": {"code": "invalid_api_key"}}') == "invalid_api_key"
    assert auth.error_code('{"error": {"type": "authentication_error"}}') == "authentication_error"
    assert auth.error_code('{"error": "bad_request"}') == "bad_request"
    assert auth.error_code('{"code": "quota_exceeded"}') == "quota_exceeded"
    assert auth.error_code("not json") is None


def test_the_home_is_private_to_its_owner_even_if_an_older_version_left_it_open(tmp_path, monkeypatch):
    fresh = tmp_path / "fresh"
    monkeypatch.setenv("FREEHAND_HOME", str(fresh))
    assert auth.home() == fresh
    if os.name != "nt":
        assert stat.S_IMODE(fresh.stat().st_mode) == 0o700
    old = tmp_path / "old"
    old.mkdir(mode=0o755)
    old.chmod(0o755)
    monkeypatch.setenv("FREEHAND_HOME", str(old))
    auth.home()
    if os.name != "nt":
        assert stat.S_IMODE(old.stat().st_mode) == 0o700
