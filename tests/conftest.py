import argparse
import hashlib
from pathlib import Path

import pytest


def shard(value):
    try:
        index, count = (int(part) for part in value.split("/"))
        if 1 <= index <= count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("shard must be INDEX/COUNT with 1 <= INDEX <= COUNT")


def pytest_addoption(parser):
    parser.addoption("--shard", type=shard, help="Run one deterministic shard, e.g. 1/3")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    partition = config.getoption("--shard")
    if not partition:
        return
    index, count = partition
    selected, deselected = [], []
    for item in items:
        bucket = int.from_bytes(hashlib.sha256(item.nodeid.encode()).digest()[:8], "big") % count
        (selected if bucket == index - 1 else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def pytest_sessionstart(session):
    import signal
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never read or write the real ~/.freehand (a real sign-in must not reach the fake servers)."""
    home = tmp_path / "freehand-home"
    monkeypatch.setenv("FREEHAND_HOME", str(home))
    monkeypatch.delenv("FREEHAND_AUTH_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("freehand.session.auto_titles", lambda: False)
    monkeypatch.setattr("freehand.session.CATALOG_AUTO", False)
    return home


@pytest.fixture()
def default_profile(tmp_path_factory, monkeypatch, isolated_home):
    """Exercise shared personal skills without ever touching the developer's home directory."""
    profile = tmp_path_factory.mktemp("profile")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    monkeypatch.setenv("FREEHAND_HOME", str(profile / ".freehand"))
    return profile / ".freehand"
