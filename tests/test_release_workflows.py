"""Publishing must validate the release ref, not rely on an unrelated green main build."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def job(source, name):
    match = re.search(rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", source)
    assert match, f"Missing workflow job: {name}"
    return match.group(1)


def test_publishers_require_the_shared_checks_on_the_release_ref():
    source = (WORKFLOWS / "release.yml").read_text()
    checks = job(source, "checks")
    assert checks.strip() == "uses: ./.github/workflows/ci.yml"
    publishing = job(source, "pypi")
    assert "    needs: checks\n" in publishing
    assert not re.search(r"^    (if|continue-on-error):", publishing, re.MULTILINE)
    assert "ref:" not in source


def test_shared_checks_cover_supported_platforms_browser_runtime_and_install():
    source = (WORKFLOWS / "ci.yml").read_text()
    assert "  workflow_call:\n" in source
    tests = job(source, "core")
    assert "os: [ubuntu-latest, macos-latest, windows-latest]" in tests
    assert 'python: ["3.10", "3.14"]' in tests
    assert "pytest -q --suite=core" in tests
    quality = job(source, "quality")
    for command in ("pyflakes src tests .github/scripts", "node --check", "uv build", "actionlint"):
        assert command in quality
    browser = job(source, "browser")
    assert "--suite=browser --require-browser" in browser
    entries = re.findall(r"- \{os: ([\w-]+), shard: (\d+), total: (\d+)\}", browser)
    expected = [(os, str(index), str(count))
                for os, count in [('ubuntu-latest', 3), ('macos-latest', 4), ('windows-latest', 1)]
                for index in range(1, count + 1)]
    assert sorted(entries) == sorted(expected)
    assert "--shard=${{ matrix.shard }}/${{ matrix.total }}" in browser
    assert "--python 3.9" in job(source, "runtime-python39")
    assert 'sh install.sh' in job(source, "install-script")
    assert "continue-on-error" not in source


def test_workflows_declare_least_privilege_permissions_and_pin_third_party_actions():
    sha_ref = re.compile(r"uses:\s+[\w.-]+/[\w.-]+@[0-9a-f]{40}\b")
    for path in sorted(WORKFLOWS.glob("*.yml")):
        source = path.read_text()
        assert re.search(r"(?m)^permissions:\n  contents: read\n", source), path.name
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("- uses:") or stripped.startswith("uses:"):
                if "./.github/" in stripped:
                    continue
                assert sha_ref.search(stripped), (path.name, stripped)


def test_one_required_result_checks_skips_and_failures_without_skipping_the_workflow():
    source = (WORKFLOWS / "ci.yml").read_text()
    assert "paths-ignore:" not in source and "paths:" not in source.split("jobs:")[0]
    assert "cancel-in-progress:" in source and "github.event_name == 'pull_request'" in source
    assert "group: ci-${{ github.workflow }}-" in source
    result = job(source, "result")
    assert "name: CI result" in result and "if: always()" in result
    checks = re.findall(r"^  ([\w-]+):$", source.split("jobs:", 1)[1], re.MULTILINE)
    needs = re.search(r"needs: \[([^]]+)\]", result).group(1).split(", ")
    assert set(needs) == set(checks) - {"result"}
    assert "toJSON(needs)" in result and "ci.py result" in result
    for name in set(needs) - {"scope", "quality"}:
        source_job = job(source, name)
        assert "needs: [scope, quality]" in source_job
        assert "if: needs.scope.outputs.full == 'true'" in source_job
    for name in ("core", "browser"):
        source_job = job(source, name)
        assert "--durations=20" in source_job and "--junitxml=" in source_job
        assert "if: always()" in source_job and "actions/upload-artifact@" in source_job


def test_windows_install_and_browser_are_part_of_the_required_jobs():
    workflow = (WORKFLOWS / 'ci.yml').read_text()
    install = job(workflow, 'install-script')
    assert 'windows-latest' in install and 'install.ps1' in install
    assert 'FREEHAND_INSTALL_SPEC' not in install.split('shell: powershell')[1] and 'UV_TOOL_DIR' in install
    browser = job(workflow, 'browser')
    assert 'windows-latest' in browser
    assert 'test_drive_paths' in browser and 'test_terminal_does_not_send' in browser
    assert 'test_image_actions_copy' in browser and '--require-browser' in browser


def test_every_install_guide_names_the_first_release_with_windows_support():
    for suffix in ("", ".zh-CN"):
        readme = (ROOT / f"README{suffix}.md").read_text(encoding="utf-8")
        assert "docs/windows.md" in readme and "install.ps1" in readme, suffix
        assert "0.2.0" in readme and "0.1.6" not in readme and "Git for Windows" in readme, suffix
        assert "uv tool install --python 3.12 freehand-ai" in readme, suffix
