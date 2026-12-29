"""The worker without a terminal and the display that shows it (v9lib/node.py), the start checks of v9/run.sh, and a
checkout that changes under a live worker. The real run.sh and worker loop; GPUs and torchrun are the stand-ins of
test_gpu_fault."""
import json
import os
from pathlib import Path
import pty
import shutil
import signal
import subprocess
import sys
import time

import pytest

from test_gpu_fault import Node, REPO, node  # noqa: F401 - fixture
from v9lib import source

RUN = str(REPO / "scripts" / "run.sh")
SAVES = ("def stop(*a):\n    open(os.environ['V8_EXIT_FILE'], 'w').write(json.dumps({'exit_code': 75}))\n    os._exit(1)\n"
         "signal.signal(signal.SIGTERM, stop)\nF = os.environ['FAKE_DIR']\n")
WAITS = SAVES + ("print('step 1', flush=True)\nwhile not os.path.exists(F + '/go'): time.sleep(0.05)\ndone()")


def wait_for(ready, seconds=40, what=""):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, f"not in time: {what}"
        time.sleep(0.05)


def on_terminal(env):
    """run.sh with a controlling terminal: (pid, descriptor of the terminal's other end)."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execvpe("bash", ["bash", RUN, "x1"], env)
    return pid, fd


def start(node, **extra):
    return subprocess.Popen(["bash", RUN, "x1"], env=node.env(**extra), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def logs(node):
    return list((node.v9 / "logs").glob("worker-*.log"))


def test_a_closed_terminal_does_not_stop_the_worker(node):
    node.torchrun(WAITS)
    pid, fd = on_terminal(node.env())
    try:
        wait_for(lambda: node.launches() == 1, what="first task")
        worker = node.worker()
        os.close(fd)                                     # the terminal is gone: SIGHUP, then EIO at every write
        os.waitpid(pid, 0)
        time.sleep(1.0)
        assert Path(f"/proc/{worker}").exists() and node.launches() == 1
        (node.path / "go").touch()
        wait_for(lambda: all((node.path / f"done-t{k}").exists() for k in range(3)), what="all tasks")
        wait_for(lambda: not node.left(), what="end of the worker")
    finally:
        (node.path / "go").touch()
    assert node.launches() == 3 and not (node.v9 / ".state" / "failures").exists() and len(logs(node)) == 1


def test_a_screen_that_is_not_read_does_not_hold_the_task(node):
    node.torchrun(SAVES + "for k in range(20000): print('step %d of 20000 ' % k + 'x' * 80)\n"
                  "print('end', flush=True); open(F + '/printed', 'w').close(); time.sleep(300)")
    pid, fd = on_terminal(node.env())
    wait_for((node.path / "printed").exists, what="the task's output while nobody reads the screen")
    os.write(fd, b"\x03")                                # Ctrl-C still stops the node
    wait_for(lambda: not [p for p in node.left() if p != pid], what="end of the worker")
    text = b""
    try:
        while data := os.read(fd, 65536):
            text += data
    except OSError:
        pass
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 75
    assert b"step 19999 of 20000" in text and b"stopped by signal" in text and node.record("t0") is None


def test_the_screen_shows_the_same_lines_as_the_log(node):
    node.torchrun("print('step 1', flush=True); done()")
    p = start(node)
    out = p.communicate(timeout=90)[0]
    (log,) = logs(node)
    assert p.returncode == 0 and out == log.read_text() and "[v9] worker start" in out and "step 1\n" in out
    assert out.count("[v9] worker start") == 1


def test_a_second_start_shows_the_live_worker(node):
    node.torchrun(WAITS)
    first = start(node)
    wait_for(lambda: node.launches() == 1, what="first task")
    second = start(node)
    wait_for(lambda: len(node.left()) >= 4, what="second display")
    time.sleep(1.5)
    assert node.launches() == 1 and first.poll() is None and second.poll() is None
    (node.path / "go").touch()
    a, b = first.communicate(timeout=60)[0], second.communicate(timeout=60)[0]
    assert (first.returncode, second.returncode) == (0, 0) and node.launches() == 3 and len(logs(node)) == 1
    assert "a worker already runs on this node" in b and "nothing more is ready" in a and "nothing more is ready" in b


def test_ctrl_c_in_the_second_screen_stops_the_worker(node):
    node.torchrun(WAITS)
    first = start(node)
    wait_for(lambda: node.launches() == 1, what="first task")
    pid, fd = on_terminal(node.env())
    text = b""
    while b"already runs" not in text or b"step 1" not in text:
        text += os.read(fd, 4096)
    os.write(fd, b"\x03")
    first.communicate(timeout=60)
    os.waitpid(pid, 0)
    os.close(fd)
    assert first.returncode == 75 and node.launches() == 1 and node.record("t0") is None and node.left() == {}


def test_two_starts_at_the_same_moment_give_one_worker(node):
    node.torchrun("print('step 1', flush=True); time.sleep(0.5); done()")
    both = [start(node), start(node)]
    out = [p.communicate(timeout=90)[0] for p in both]
    assert [p.returncode for p in both] == [0, 0], out
    assert node.launches() == 3 and len(logs(node)) == 1, out


def test_a_start_after_ctrl_c_waits_for_the_worker_that_saves_and_then_runs(node):
    node.torchrun("F = os.environ['FAKE_DIR']\n"
                  "if os.path.exists(F + '/go'): done(); sys.exit(0)\n"
                  "def stop(*a):\n    open(os.environ['V8_EXIT_FILE'], 'w').write(json.dumps({'exit_code': 75}))\n"
                  "    open(F + '/saving', 'w').close(); time.sleep(2); os._exit(1)\n"
                  "signal.signal(signal.SIGTERM, stop); print('step 1', flush=True); time.sleep(300)")
    first = start(node)
    wait_for(lambda: node.launches() == 1 and "step 1" in logs(node)[0].read_text(), what="first task")
    first.send_signal(signal.SIGINT)
    wait_for((node.path / "saving").exists, what="save")
    (node.path / "go").touch()
    second = start(node)
    out = second.communicate(timeout=60)[0]
    first.communicate(timeout=20)
    assert first.returncode == 75 and second.returncode == 0 and node.launches() == 4, out
    assert "was asked to stop and still saves" in out


def test_the_log_of_an_earlier_worker_with_the_same_pid_is_not_shown(tmp_path, monkeypatch, capfd):
    """A restarted container gives the same pids again, and /tmp still holds the record of the last worker."""
    from v9lib import node as display
    monkeypatch.setenv("V9_NODE_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    (tmp_path / "old.log").write_text("line of the earlier worker\n")
    (tmp_path / "early").write_text("")

    def spawn(args):
        proc = subprocess.Popen(["sleep", "0.5"])
        (tmp_path / "gpu-0.lock").write_text(json.dumps({"pid": proc.pid, "began": "1", "log": str(tmp_path / "old.log")}))
        return proc, tmp_path / "early"
    monkeypatch.setattr(display, "spawn", spawn)
    monkeypatch.setitem(display.STOPPED, "target", None)
    assert display.run_own(["x1"]) == 0 and "earlier worker" not in capfd.readouterr().out


# ---------------------------------------------------------------- start checks
@pytest.mark.parametrize("word", ["noimport", "cpu"])
def test_no_interpreter_with_torch_starts_no_task(node, word):
    code, out = node.run(",".join(f"{k}:{word}" for k in range(4)))
    assert code == 2 and node.launches() == 0 and "CANNOT START" in out, out
    assert not (node.v9 / ".state" / "failures").exists() and node.left() == {}


def test_a_missing_environment_is_not_replaced_by_the_system_python(node, tmp_path):
    worker = node.path / "worker-python"
    (node.path / "bin" / "python3").symlink_to(worker)   # the system's python3 can run the worker
    env = node.env(V9_PYTHON=str(tmp_path / "gone" / "python"))
    env.pop("V8_PYTHON")
    p = subprocess.run(["bash", RUN, "x1"], env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=90)
    assert p.returncode == 2 and node.launches() == 0 and "no Python at" in p.stdout, p.stdout + p.stderr
    env["V8_PYTHON"] = str(node.path / "cohort-python")  # every cohort has its own interpreter: works as before
    node.torchrun("done()")
    p = subprocess.run(["bash", RUN, "x1"], env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=90)
    assert p.returncode == 0 and node.launches() == 3, p.stdout + p.stderr


@pytest.fixture
def volume(tmp_path):
    work = tmp_path / "gv" / "someone" / "offpolicy-misranking"
    (work / "v9").mkdir(parents=True)
    (work / "v8").mkdir()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("V8_", "V9_", "OM_", "CUDA"))}
    return work, dict(clean, GROUP_VOLUME=str(tmp_path / "gv"), V9_PYTHON=sys.executable, V8_CODE_ROOT=str(REPO),
                      CUDA_VISIBLE_DEVICES="", V9_NODE_LOCK_DIR=str(tmp_path / "lock"))


def run(env, *args):
    return subprocess.run(["bash", RUN, *args], env=env, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=60)


@pytest.mark.parametrize("bad", [{"OM_USER": "tpyo"}, {"OM_WORK": "{gv}/someone/offpolicy-misrankin"},
                                 {"OM_USER": "someone", "V9_ROOT": "{gv}/someone/offpolicy-misranking/v99"},
                                 {"OM_USER": "someone", "V8_ROOT": "{gv}/old/v8"}])
@pytest.mark.parametrize("word", ["status", "x1", "report"])
def test_a_misspelled_folder_is_refused_and_not_created(volume, tmp_path, bad, word):
    work, env = volume
    before = sorted(map(str, (tmp_path / "gv").rglob("*")))
    p = run(dict(env, **{k: v.format(gv=tmp_path / "gv") for k, v in bad.items()}), word)
    assert p.returncode == 2 and "refusing to run" in p.stderr and f"found: {work}" in p.stderr, p.stdout + p.stderr
    assert sorted(map(str, (tmp_path / "gv").rglob("*"))) == before


@pytest.mark.parametrize("have", ["v8", "v9"])
def test_a_folder_with_results_works_as_before(volume, tmp_path, have):
    work, env = volume
    shutil.rmtree(work / ("v8" if have == "v9" else "v9"))
    p = run(dict(env, OM_USER="someone"), "status")
    assert p.returncode == 0 and "OM_USER" in p.stderr and str(work) in p.stderr, p.stderr


# ---------------------------------------------------------------- git pull under a live worker
@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    skip = shutil.ignore_patterns("__pycache__", "inputs", "bench_data", "outputs")
    for name in source.FOLDERS:
        shutil.copytree(REPO / name, root / name, ignore=skip)
    return root


def run_checkout(node, checkout, **extra):
    return subprocess.Popen(["bash", str(checkout / "scripts" / "run.sh"), "x1"], text=True, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=node.env(V9_SETTLE_SECONDS="0.3", V9_STORAGE_SECONDS="0.3", CHECKOUT=str(checkout), **extra))


def test_the_worker_starts_again_when_the_checkout_changed(node, checkout):
    node.torchrun("f = os.environ['CHECKOUT'] + '/v9/v9lib/plaintext.py'\n"
                  "if os.environ['SRGC_PROGRESS_DIR'].endswith('t0'): open(f, 'a').write('# newer\\n')\ndone()")
    p = run_checkout(node, checkout)
    out = p.communicate(timeout=100)[0]
    assert p.returncode == 0 and node.launches() == 3 and len(logs(node)) == 1, out
    assert out.count("starts again from the new files") == 1 and out.count("[v9] worker start") == 2
    # t0 ended under the old files, nothing else started before the restart
    assert out.index("task=t0") < out.index("starts again") < out.index("task=t1")


def test_files_that_do_not_load_are_waited_out(node, checkout):
    f = checkout / "v9" / "v9lib" / "stages.py"
    good = f.read_text()
    node.torchrun("f = os.environ['CHECKOUT'] + '/v9/v9lib/stages.py'\n"
                  "if os.environ['SRGC_PROGRESS_DIR'].endswith('t0'): open(f, 'a').write('def (\\n')\ndone()")
    p = run_checkout(node, checkout)
    wait_for(lambda: logs(node) and "cannot be loaded" in logs(node)[0].read_text(), what="refusal of the broken file")
    assert node.launches() == 1 and p.poll() is None
    f.write_text(good + "# mended\n")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and node.launches() == 3, out


def test_a_failure_during_a_pull_is_not_counted(node, checkout):
    node.torchrun("f = os.environ['CHECKOUT'] + '/v9/v9lib/plaintext.py'\n"
                  "if not os.path.exists(os.environ['FAKE_DIR'] + '/pulled'):\n"
                  "    open(os.environ['FAKE_DIR'] + '/pulled', 'w').close(); open(f, 'a').write('# newer\\n')\n"
                  "    print('ImportError: cannot import name x', flush=True); sys.exit(1)\ndone()")
    p = run_checkout(node, checkout)
    out = p.communicate(timeout=100)[0]
    assert p.returncode == 0 and node.launches() == 4 and node.record("t0") is None, out


def test_a_task_of_newer_files_ends_with_75(tmp_path):
    marker = tmp_path / "exit.json"
    env = dict(os.environ, V8_EXIT_FILE=str(marker), V8_CODE_ROOT=str(REPO), V9_ROOT=str(tmp_path))
    cmd = [sys.executable, str(REPO / "v9" / "child.py"), "--cohort", "olmo_math", "--task-file", str(tmp_path / "none.json"),
           "--root", str(tmp_path)]
    p = subprocess.run(cmd, env=dict(env, V9_SOURCE_SHA="0" * 64), capture_output=True, text=True, timeout=60)
    assert p.returncode == 75 and json.loads(marker.read_text())["exit_code"] == 75, p.stderr
    p = subprocess.run(cmd, env=dict(env, V9_SOURCE_SHA=source.digest()), capture_output=True, text=True, timeout=60)
    assert p.returncode == 1 and "none.json" in p.stderr         # the same files: goes on to its task


def test_a_folder_that_cannot_be_listed_is_no_change(checkout, monkeypatch):
    src, real = source.Source(checkout), os.scandir

    def scandir(path):
        if str(path).endswith("v10lib"):
            raise OSError(116, "Stale file handle", str(path))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    assert not src.changed()


def test_source_ignores_documents_tests_and_touched_files(checkout):
    src = source.Source(checkout)
    (checkout / "v9" / "README.md").write_text("x")
    (checkout / "v9" / "tests" / "test_measure.py").write_text("x")
    os.utime(checkout / "v9" / "child.py")
    assert not src.changed()
    (checkout / "v11" / "frozen" / "spec.json").write_text("{}")
    assert src.changed()
