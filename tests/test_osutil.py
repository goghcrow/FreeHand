"""POSIX OS helpers (runtime/osutil.py): bash execution, process-group kill, advisory file locks, and file IO."""
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from freehand.runtime import osutil


def wait_for(condition, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return bool(condition())


# ---- bash ---------------------------------------------------------------------------------------------------------- #
def test_a_command_starts_in_the_directory_it_was_given_and_kill_tree_ends_what_it_started(tmp_path):
    bash = osutil.find_bash()
    assert bash, "the tests need bash"
    late = tmp_path / "late.txt"
    # The background sleep is a grandchild: ending only bash would leave it to write the file.
    script = "pwd > here.txt; (sleep 3; echo late > late.txt) & sleep 60"
    proc = osutil.popen([bash, "-lc", script], cwd=str(tmp_path), stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=osutil.bash_env(dict(os.environ)))
    try:
        assert wait_for((tmp_path / "here.txt").exists)
        assert wait_for(lambda: (tmp_path / "here.txt").read_text().strip() != "")
        here = (tmp_path / "here.txt").read_text().strip()
        assert here.replace("\\", "/").rstrip("/").lower().endswith(tmp_path.name.lower())
    finally:
        osutil.kill_tree(proc)
    assert proc.wait(15) != 0
    osutil.kill_tree(proc)                      # already gone: nothing is raised
    time.sleep(4)
    assert not late.exists()


EXACT = [
    (r"""printf '%s\n' 'a\b' 'a\\b' 'end\' 'end\\' '"C:\\\\Users\\\\me"' '\\"' 'a\"b' "q\"q" """,
     r"""a\b|a\\b|end\|end\\|"C:\\\\Users\\\\me"|\\"|a\"b|q"q|"""),
    (r"""printf '%s\n' '*.md' '@x' '{a,b}' '~' '?' '[a]' '""' "''" 'two  spaces' """,
     r"""*.md|@x|{a,b}|~|?|[a]|""|''|two  spaces|"""),
    (r"""printf '%s\n' '中文 ünï ✓'""", "中文 ünï ✓|"),
    ("cat <<'EOF'\n" + r"""{"p": "C:\\\\Users\\\\x\\\\image.png", "q": "a\\"b"}""" + "\ntrailing backslash\\\nEOF",
     r"""{"p": "C:\\\\Users\\\\x\\\\image.png", "q": "a\\"b"}|trailing backslash\|"""),
    (r"""echo 'x' | sed 's/x/a\\b"c/'""", r"""a\b"c|"""),
    ("""echo "[${__FREEHAND_COMMAND-unset}][${__FREEHAND_COMMAND_FILE-unset}]"; env | grep -c '^__FREEHAND'; exit 7""",
     "[unset][unset]|0|"),
]


def run_bash(argv_for, command, cwd):
    env = osutil.bash_env(dict(os.environ))
    done = subprocess.run(argv_for(osutil.find_bash(), command, env), cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.returncode, done.stdout.decode("utf-8")


@pytest.mark.parametrize("command,lines", EXACT, ids=[str(i) for i in range(len(EXACT))])
def test_bash_gets_a_command_exactly_as_written_backslashes_and_quotes_included(tmp_path, command, lines):
    want = (7 if "exit 7" in command else 0, lines.replace("|", "\n"))
    assert run_bash(osutil.bash_argv, command, tmp_path) == want


def test_a_background_command_outlives_the_command_that_started_it(tmp_path):
    """`nohup server &` is how a session starts something that keeps running: stopping is for what is still attached."""
    bash = osutil.find_bash()
    proc = osutil.popen([bash, "-lc", "(sleep 2; echo done > survived.txt) > /dev/null 2>&1 &"], cwd=str(tmp_path),
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=osutil.bash_env(dict(os.environ)))
    assert proc.wait(30) == 0
    del proc
    assert wait_for((tmp_path / "survived.txt").exists)


# ---- locks and files ----------------------------------------------------------------------------------------------- #
def test_a_lock_is_held_between_handles_and_released(tmp_path):
    assert osutil.can_lock()
    path = tmp_path / "x.lock"
    with open(path, "a+") as first, open(path, "a+") as second:
        osutil.lock(first, blocking=False)
        with pytest.raises(BlockingIOError):
            osutil.lock(second, blocking=False)
        with pytest.raises(BlockingIOError):
            osutil.lock(second.fileno(), exclusive=False, blocking=False)
        osutil.unlock(first)
        osutil.lock(second, exclusive=False, blocking=False)
        osutil.lock(first, exclusive=False, blocking=False)        # readers share
        osutil.unlock(first)
        osutil.unlock(second)
    with open(path, "a+") as third:
        osutil.lock(third, blocking=False)                          # closing released whatever was left


def test_a_lock_held_by_another_process_is_seen_and_waited_for(tmp_path):
    path = tmp_path / "x.lock"
    code = ("import sys, time; from freehand.runtime import osutil; f = open(sys.argv[1], 'a+'); osutil.lock(f); "
            "print('locked', flush=True); time.sleep(1.5)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with open(path, "a+") as mine:
            with pytest.raises(BlockingIOError):
                osutil.lock(mine, blocking=False)
            started = time.monotonic()
            osutil.lock(mine)                                       # blocks until the holder ends
            assert time.monotonic() - started > 0.3
            osutil.unlock(mine)
    finally:
        holder.wait(20)


def test_files_read_as_bytes_keep_unix_line_endings(tmp_path):
    from freehand import session
    from freehand.snapshots import Snapshots
    d = session.create(tmp_path, interactive=True)
    assert b"\r" not in (d / "prompt.md").read_bytes()
    work = tmp_path / "repo"
    work.mkdir()
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    (work / "a.txt").write_text("a\n")
    (tmp_path / "s1").mkdir()
    store = Snapshots(tmp_path / "s1", work)
    assert store.checkpoint("first")
    assert b"\r" not in (store.git_dir / "objects" / "info" / "alternates").read_bytes()


def test_a_state_file_is_read_while_another_thread_keeps_replacing_it(tmp_path):
    path, stop, failed = tmp_path / "messages.json", threading.Event(), []
    records = [{"n": n, "text": "x" * 200} for n in range(50)]
    path.write_text(json.dumps(records), encoding="utf-8")

    def write():
        n = 0
        while not stop.is_set():
            n += 1
            tmp = tmp_path / f"messages.json.{n % 4}.tmp"
            tmp.write_text(json.dumps(records), encoding="utf-8")
            osutil.replace(tmp, path)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        end = time.time() + 1.5
        while time.time() < end:
            try:
                assert json.loads(osutil.read_text(path)) == records
            except OSError as exc:
                failed.append(exc)
                break
    finally:
        stop.set()
        writer.join(10)
    assert not failed


def test_a_file_that_is_not_there_is_said_at_once(tmp_path):
    began = time.time()
    with pytest.raises(FileNotFoundError):
        osutil.read_text(tmp_path / "none.json")
    assert time.time() - began < 0.2


def test_utf8_stdin_including_bom_and_crlf(monkeypatch):
    import io
    from freehand import cli
    stream = io.TextIOWrapper(io.BytesIO('任务\r\n'.encode('utf-8-sig')), encoding='cp1252')
    with monkeypatch.context() as m:
        m.setattr(sys, 'stdin', stream)
        cli.utf8_when_redirected()
    assert stream.read() == '任务\n'
