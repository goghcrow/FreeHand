"""Routing may save work, but it must never omit a test or turn an incomplete release green."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

import conftest

ROOT = Path(__file__).resolve().parents[1]
ci = SimpleNamespace(**runpy.run_path(str(ROOT / '.github/scripts/ci.py')))
BASE = 'a' * 40


@pytest.mark.parametrize('path', [
    'SUPPORT.md', 'THIRD_PARTY_NOTICES.md', '.github/PULL_REQUEST_TEMPLATE.md',
    'README.md', 'README.zh-CN.md', 'CONTRIBUTING.md', 'CHANGELOG.md', 'LICENSE',
    'docs/fork/branches.md', 'docs/fork/kernel.md', 'docs/images/preview.png',
])
def test_documentation_allowlist(path):
    assert ci.documentation(path)


@pytest.mark.parametrize('path', [
    'src/freehand/repl.py', 'src/freehand/prompt.md', '.github/workflows/ci.yml',
    'tests/test_ci.py', 'pyproject.toml', 'uv.lock', 'AGENTS.md', 'docs/script.py',
    'README.py', 'new-file', '.github/CODEOWNERS',
])
def test_unknown_and_executable_paths_require_full_checks(path):
    assert not ci.documentation(path)


def route(paths, event_name='push', ref='refs/heads/main', workflow='CI', base=BASE):
    event = {'before': base, 'pull_request': {'base': {'sha': base}}}
    return ci.full_checks(event_name, ref, workflow, event, lambda _: paths)


@pytest.mark.parametrize('event', ['push', 'pull_request'])
def test_docs_only_changes_skip_heavy_checks_but_mixed_changes_do_not(event):
    assert not route(['README.md', 'docs/fork/branches.md'], event_name=event)
    assert route(['README.md', 'src/freehand/repl.py'], event_name=event)
    assert route([], event_name=event)


def results(full='true'):
    needs = {name: {'result': 'success'} for name in ci.CHECKS}
    needs['scope']['outputs'] = {'full': full}
    return needs


def test_complete_checks_pass_and_documented_skips_are_accepted():
    assert ci.failures(results()) == []
    needs = results('false')
    for name in ci.CHECKS:
        if name not in {'scope', 'quality'}:
            needs[name]['result'] = 'skipped'
    assert ci.failures(needs) == []


@pytest.mark.parametrize('name', ci.CHECKS)
@pytest.mark.parametrize('result', ['failure', 'cancelled', 'skipped', 'timed_out', 'unknown'])
def test_full_ci_fails_closed_for_every_incomplete_check(name, result):
    needs = results()
    needs[name]['result'] = result
    assert ci.failures(needs)


def test_gate_and_workflow_account_for_the_same_jobs():
    import re
    source = (ROOT / '.github/workflows/ci.yml').read_text().split('jobs:', 1)[1]
    assert set(re.findall(r'^  ([\w-]+):$', source, re.MULTILINE)) == {*ci.CHECKS, 'result'}


@pytest.mark.parametrize('value', ['0/3', '4/3', '1/0', '-1/3', 'one/3', '1', '1/2/3', ''])
def test_invalid_shards_are_usage_errors(value):
    with pytest.raises(argparse.ArgumentTypeError, match='INDEX/COUNT'):
        conftest.shard(value)


def test_shard_numbers_are_one_based():
    assert conftest.shard('1/3') == (1, 3)
    assert conftest.shard('3/3') == (3, 3)


def test_real_collection_partitions_every_test_once():
    def collect(*args):
        result = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', *args],
                                cwd=ROOT, env={**os.environ, 'PYTHONHASHSEED': 'random'},
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        return {line for line in result.stdout.splitlines() if line.startswith('tests/') and '::' in line}
    all_tests = collect()
    shards = [collect(f'--shard={index}/3') for index in range(1, 4)]
    assert all(shards) and set.union(*shards) == all_tests
    assert sum(map(len, shards)) == len(all_tests)
    assert shards[0] == collect('--shard=1/3')


@pytest.mark.parametrize('failed', [False, True])
def test_result_entrypoint_sets_exit_status_and_writes_the_job_summary(tmp_path, monkeypatch, failed):
    needs = results()
    if failed:
        needs['core']['result'] = 'failure'
    summary = tmp_path / 'summary.md'
    monkeypatch.setenv('CI_NEEDS', json.dumps(needs))
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(summary))
    result = subprocess.run([sys.executable, str(ROOT / '.github/scripts/ci.py'), 'result'],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == int(failed), result.stderr
    assert '| core | ' + ('failure' if failed else 'success') + ' |' in summary.read_text()
