"""Release plumbing: one version everywhere, and `freehand update` picks the tool that installed Freehand."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

import freehand
from freehand import cli
from freehand.runtime import agent


def test_runtime_version_matches_the_package():
    assert agent.VERSION == freehand.__version__


def test_update_uses_the_installer(tmp_path):
    pkg = tmp_path / "lib" / "python3.12" / "site-packages" / "freehand" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    pip = [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall"]
    assert cli.update_command(tmp_path, pkg) == pip + ["git+https://github.com/microsoft/FreeHand"]
    (tmp_path / "pipx_metadata.json").write_text("{}")
    assert cli.update_command(tmp_path, pkg) == ["pipx", "upgrade", "freehand-ai"]
    (tmp_path / "uv-receipt.toml").write_text("")
    assert cli.update_command(tmp_path, pkg) == ["uv", "tool", "upgrade", "freehand-ai"]
    assert cli.update_command(tmp_path, Path(freehand.__file__)) is None     # this source checkout


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux; Windows has install.ps1")
def test_install_sh_says_how_to_reach_freehand_when_its_directory_is_not_on_path(tmp_path):
    # uv's installer puts its directory on PATH for new shells only; "next: freehand login" in this one would fail.
    import os
    import subprocess
    fake = tmp_path / "fake-bin"
    tools = tmp_path / "tools-bin"
    fake.mkdir()
    tools.mkdir()
    (tools / "env").write_text("export PATH=...\n")
    uv = fake / "uv"
    uv.write_text(f'#!/bin/sh\n[ "$1 $2" = "tool dir" ] && echo "{tools}"\nexit 0\n')
    uv.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "install.sh"
    run = lambda path: subprocess.run(["/bin/sh", str(script)], capture_output=True, text=True,
                                      env={**os.environ, "PATH": path}).stdout
    told = run(f"{fake}:/usr/bin:/bin")
    assert f'. "{tools}/env"' in told and "not on this shell's PATH yet" in told
    assert "not on" not in run(f"{fake}:{tools}:/usr/bin:/bin")


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux; Windows has install.ps1")
def test_install_sh_builds_from_the_github_source_unless_told_otherwise(tmp_path):
    # Freehand is not on PyPI yet, so the one-line install must not ask uv for a package it cannot find there.
    import os
    import subprocess
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    log = tmp_path / "uv-args"
    uv = fake / "uv"
    uv.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n[ "$1 $2" = "tool dir" ] && echo "{tmp_path}"\nexit 0\n')
    uv.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "install.sh"
    env = {k: v for k, v in os.environ.items() if k != "FREEHAND_INSTALL_SPEC"}
    run = lambda **extra: subprocess.run(["/bin/sh", str(script)], capture_output=True, text=True, check=True,
                                         env={**env, "PATH": f"{fake}:/usr/bin:/bin", **extra})
    run()
    assert "tool install --upgrade --python 3.12 git+https://github.com/microsoft/FreeHand" in log.read_text()
    log.unlink()
    run(FREEHAND_INSTALL_SPEC=str(tmp_path / "checkout"))
    assert f"tool install --upgrade --python 3.12 {tmp_path / 'checkout'}" in log.read_text()


def test_powershell_install_adds_tool_bin_to_this_session_only():
    import shutil
    import subprocess
    shell = shutil.which('pwsh') or shutil.which('powershell')
    if not shell:
        pytest.skip('PowerShell is not installed')
    script = Path(__file__).resolve().parents[1] / 'install.ps1'
    # Model Windows' case-insensitive environment and semicolon-separated PATH on any PowerShell host.
    command = r'''
    $ErrorActionPreference = 'Stop'
    $env:Path = 'C:\Existing'
    $source = Split-Path -Parent $env:TEST_INSTALLER
    $global:LASTEXITCODE = 0
    function git {}
    function uv {
        if (($args -join ' ') -eq 'tool dir --bin') { return 'C:/Freehand Tools' }
        if ($args.Count -ne 6 -or $args[5] -ne $source -or $args[2] -ne '--reinstall') {
            throw 'Incorrect installation source'
        }
    }
    & $env:TEST_INSTALLER
    & $env:TEST_INSTALLER
    if ($env:Path -ne 'C:\Freehand Tools;C:\Existing') { throw 'Expected the new directory exactly once' }
    '''
    subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', command], check=True,
                   env={**os.environ, 'TEST_INSTALLER': str(script), 'POWERSHELL_TELEMETRY_OPTOUT': '1'})


@pytest.mark.parametrize("installer", ["uv", "pipx", "pip", "source", "checkout", "desktop"])
def test_windows_update_respects_installer_without_replacing_a_running_exe(tmp_path, monkeypatch, capsys, installer):
    from importlib import metadata
    from types import SimpleNamespace

    origin = '{"url":"file:///C:/Test%20Folder", "dir_info":{}}' if installer == "checkout" else None
    monkeypatch.setattr(metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda path: origin))
    root = tmp_path / "Freehand Tools"
    site = root / "Lib" / "site-packages" / "freehand"
    site.mkdir(parents=True)
    for key, marker in (("uv", "uv-receipt.toml"), ("pipx", "pipx_metadata.json")):
        if installer == key or (installer == "checkout" and key == "uv"):
            (root / marker).touch()
    if installer != "source":
        monkeypatch.setattr(freehand, "__file__", str(site / "__init__.py"))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "prefix", str(root))
    monkeypatch.setattr(sys, "frozen", installer == "desktop", raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\User's Files\python.exe")
    monkeypatch.setattr(cli.subprocess, "call", lambda *a, **k: pytest.fail("must wait for freehand.exe to exit"))
    assert cli.cmd_update(None) == 0
    message = capsys.readouterr().out
    expected = {"uv": "uv tool upgrade freehand-ai", "pipx": "pipx upgrade freehand-ai",
                "pip": r"& 'C:\User''s Files\python.exe' -m pip install --upgrade freehand-ai",
                "source": "git pull", "checkout": r".\install.ps1", "desktop": "Desktop"}
    if installer == "checkout":
        assert "upgrade" not in message and "file:///" not in message
    assert expected[installer] in message
    assert "--force-reinstall" not in message
