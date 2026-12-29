"""A broken GPU must cost neither tasks nor nodes: the real v9/run.sh, worker loop and gpu_check processes. Only torch
(tests/fake_gpu), nvidia-smi, the stage plan and torchrun are replaced; no real GPU is touched."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from v9lib import gpu_check, orchestrate as o, status_view

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# The interpreter of a cohort: a stand-in for `-m torch.distributed.run`, else this Python with the fake torch.
COHORT_PYTHON = """#!/bin/sh
if [ "$1" = -m ]; then
  echo x >> "$FAKE_DIR/launches"
  if [ -n "$FAKE_GPU_AFTER" ]; then echo "$FAKE_GPU_AFTER" > "$FAKE_DIR/gpus"; fi
  exec {python} "$FAKE_DIR/torchrun.py"
fi
[ ! -f "$FAKE_DIR/gpus" ] || FAKE_GPU=$(cat "$FAKE_DIR/gpus")
export FAKE_GPU PYTHONPATH={fake}
exec {python} "$@"
"""
# The worker with a plan of three tasks; done = the stand-in for torchrun wrote its file.
WORKER = """#!{python}
import os, sys
sys.argv = sys.argv[2:]
sys.path.insert(0, os.getcwd())
if sys.argv[0] == "v9lib.node":                          # the display; it starts this script again as the worker
    import runpy
    runpy.run_module("v9lib.node", run_name="__main__", alter_sys=True)
from pathlib import Path
from v9lib import orchestrate as o, stages
from v9lib.common import item
def plan(stage):
    tasks = [("t%d" % k, c) for k, c in enumerate(("olmo_math", "qwen_math", "olmo_mbpp"))] if stage == "x1" else []
    return [item(stage, c, t, "done" if Path(os.environ["FAKE_DIR"], "done-" + t).exists() else "ready",
                 task={{"run_id": t, "task_id": t}}) for t, c in tasks]
for s in stages.PLANNERS:
    stages.PLANNERS[s] = lambda s=s: plan(s)
o.run_collect = lambda: True
o.LEFT_SECONDS = 0.5
o.ORPHAN_SECONDS = 1.0
o.SILENT_END_SECONDS = float(os.environ.get("FAKE_SILENT", "0"))
raise SystemExit(o.main(sys.argv[1:]))
"""


class Node:
    def __init__(self, path):
        self.path, self.v9 = path, path / "v9"
        for name, text in (("cohort-python", COHORT_PYTHON), ("worker-python", WORKER)):
            self.script(name, text.format(python=sys.executable, fake=HERE / "fake_gpu"))
        (path / "bin").mkdir()
        self.script("bin/nvidia-smi", "#!/bin/sh\nexit 15\n")
        self.torchrun("print('step 1')")

    def script(self, name, text):
        (self.path / name).write_text(text)
        (self.path / name).chmod(0o755)

    def torchrun(self, body):
        (self.path / "torchrun.py").write_text("import json, os, signal, subprocess, sys, time\n"
                                               "def done():\n    t = os.path.basename(os.environ['SRGC_PROGRESS_DIR'])\n"
                                               "    open(os.environ['FAKE_DIR'] + '/done-' + t, 'w').close()\n" + body + "\n")

    def env(self, gpus="", **extra):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("V8_", "V9_", "OM_", "CUDA", "PYTEST"))}
        return {**clean, "PATH": f"{self.path}/bin:{os.environ['PATH']}", "OM_ALLOW_ANY_WORK": "1", "OM_WORK": str(self.path),
                "V9_PYTHON": str(self.path / "worker-python"), "V8_PYTHON": str(self.path / "cohort-python"),
                "V8_CODE_ROOT": str(REPO), "V9_AUTO_RETRIES": "0", "V9_WAIT_SECONDS": "1",
                "FAKE_DIR": str(self.path), "FAKE_GPU_DIR": str(self.path), "FAKE_GPU": gpus, "GPU_CHECK_SECONDS": "2",
                "GPU_CHECK_AGAIN": "0", "V9_NODE_LOCK_DIR": str(self.path / "lock"), **extra}

    def run(self, gpus="", *args, **extra):
        p = subprocess.run(["bash", str(REPO / "scripts" / "run.sh"), *(args or ("x1",))], env=self.env(gpus, **extra),
                           stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=100)
        return p.returncode, p.stdout + p.stderr

    def launches(self):
        f = self.path / "launches"
        return len(f.read_text().split()) if f.exists() else 0

    def record(self, tid):
        f = self.v9 / ".state" / "failures" / f"{tid}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def worker(self):
        """Pid of the live worker (not of the display, which is scripts/run.sh)."""
        rec = json.loads((self.path / "lock" / "gpu-0.lock").read_text())
        assert rec["exit"] is None
        return rec["pid"]

    def left(self):
        """Processes of this test that still run."""
        mark = f"FAKE_DIR={self.path}".encode()
        return {p: Path(f"/proc/{p}/cmdline").read_bytes() for p in o.with_environment(lambda e: mark in e)}


@pytest.fixture
def node(tmp_path):
    n = Node(tmp_path)
    yield n
    for pid in n.left():
        os.kill(pid, signal.SIGKILL)


# ---------------------------------------------------------------- A: before the first task
@pytest.mark.parametrize("gpus,words", [
    ("2:hang", "GPU 2"), ("1:ecc", "uncorrectable ECC"), ("3:lost", "No CUDA GPUs"), ("0:wrong", "wrong result"),
    ("1:weak", "large matrix product"),
    ("3:nolink", "do not work together"), ("2:linkhang", "do not work together"), ("1:held", "another program holds"),
])
def test_a_broken_node_takes_no_task(node, gpus, words):
    code, out = node.run(gpus)
    assert code == gpu_check.NODE_FAULT_EXIT and node.launches() == 0, out
    last = out.strip().splitlines()[-1]
    assert "NODE BROKEN" in last and words in last and "Use another node" in last
    assert not (node.v9 / ".state" / "failures").exists() and node.left() == {}


def test_status_names_the_broken_node(node):
    assert node.run("2:ecc")[0] == 5
    code, out = node.run("2:ecc", "status")
    assert code == 0 and "NODE STOPPED" in out and "GPU fault: GPU 2" in out, out


def test_a_good_node_finishes_the_queue_with_a_hanging_nvidia_smi(node):
    node.script("bin/nvidia-smi", "#!/bin/sh\nexec sleep 300\n")
    node.torchrun("done()")
    code, out = node.run()
    assert code == 0 and node.launches() == 3 and "NODE" not in out, out


def test_fewer_gpus_than_a_task_needs_is_refused(node):
    code, out = node.run(CUDA_VISIBLE_DEVICES="0,1,3")
    assert code == 5 and node.launches() == 0 and "needs 4 GPUs" in out


# ---------------------------------------------------------------- D: what says nothing about a GPU
@pytest.mark.parametrize("gpus", ["0:cpu,1:cpu", "0:noimport", "1:once-ecc", "3:once-hang"])
def test_a_good_node_is_not_refused(node, gpus):
    node.torchrun("done()")
    code, out = node.run(gpus)
    assert code == 0 and node.launches() == 3 and "NODE" not in out, out


@pytest.mark.parametrize("body", ["exit 7", "exec sleep 300", "echo 'BROKEN' >&2; exit 4", "kill -9 $$"])
def test_an_error_of_the_check_itself_stops_nothing(node, monkeypatch, body):
    node.script("cohort-python", f"#!/bin/sh\n{body}\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(o, "interpreters", lambda first=(): [str(node.path / "cohort-python"), "/no/such/python"])
    monkeypatch.setattr(o, "CHECK_SECONDS", 1.0)
    monkeypatch.setattr(o, "say", lambda text: None)
    assert o.gpu_fault(idle=True) is None
    monkeypatch.setattr(o, "run_gpu_check", lambda *a, **k: 1 / 0)
    assert o.gpu_fault() is None


def test_an_interpreter_that_cannot_use_the_gpus_does_not_decide_alone(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(o, "interpreters", lambda first=(): ["a", "b"])
    old = ["GPU 0 on n: RuntimeError: The NVIDIA driver on your system is too old"]
    for answers, want in (({"a": (old, False), "b": ([], True)}, None), ({"a": (old, False), "b": ([], False)}, old[0]),
                          ({"a": ([], False), "b": (["GPU 1 on n: no answer in 180 s"], False)}, "GPU 1 on n: no answer in 180 s"),
                          ({"a": (["GPU 1 on n: no answer in 180 s"], False), "b": ([], True)}, "GPU 1 on n: no answer in 180 s")):
        monkeypatch.setattr(o, "run_gpu_check", lambda py, ids, idle: answers[py])
        assert o.gpu_fault() == want


# ---------------------------------------------------------------- B: a task fails on a node that broke meanwhile
@pytest.mark.parametrize("gpus", ["2:hang", "1:ecc", "0:nolink"])
def test_a_fault_of_the_node_is_not_counted_against_the_task(node, gpus):
    node.torchrun("print('RuntimeError: something', flush=True); sys.exit(1)")
    code, out = node.run(FAKE_GPU_AFTER=gpus)
    assert code == 5 and node.launches() == 1, out
    rec = node.record("t0")
    assert rec["count"] == 0 and rec["errors"][-1]["node_fault"] and "something" in rec["errors"][-1]["error"]
    assert "NODE STOPPED" in out.strip().splitlines()[-1]
    assert not list((node.v9 / ".state" / "running").glob("*.json")) and node.left() == {}
    (node.path / "gpus").unlink()                       # a good node: the task goes on, nothing was used up
    node.torchrun("done()")
    assert node.run()[0] == 0 and node.launches() == 4


def test_an_error_that_names_the_gpu_is_enough(node):
    node.torchrun("print('[rank2]: RuntimeError: CUDA error: uncorrectable ECC error encountered', flush=True)\n"
                  "print('[rank0]: ValueError: later', flush=True); sys.exit(1)")
    code, out = node.run()
    assert code == 5 and node.launches() == 1 and "ECC" in node.record("t0")["errors"][-1]["node_fault"]


def test_a_hanging_task_on_a_hanging_gpu(node):
    node.torchrun("print('step 1', flush=True); time.sleep(300)")
    code, out = node.run(FAKE_GPU_AFTER="3:hang", FAKE_SILENT="1.5")
    assert code == 5 and node.launches() == 1, out
    rec = node.record("t0")
    assert rec["count"] == 0 and "no output for" in rec["errors"][-1]["error"] and node.left() == {}


# ---------------------------------------------------------------- C: errors of the code count as before
@pytest.mark.parametrize("error", ["KeyError: 'x'", "torch.OutOfMemoryError: CUDA out of memory",
                                   "RuntimeError: CUDA error: device-side assert triggered"])
def test_a_bug_is_counted(node, error):
    node.torchrun(f"print({error!r}, flush=True); sys.exit(1)")
    # after the failure: memory that is still full and errors that a second try does not show say nothing
    code, out = node.run(FAKE_GPU_AFTER="0:full,1:oom,2:cpu")
    assert code == 1 and node.launches() == 3 and "3 different tasks failed in a row" in out
    assert [node.record(t)["count"] for t in ("t0", "t1", "t2")] == [1, 1, 1]
    assert not any("node_fault" in e for t in ("t0", "t1", "t2") for e in node.record(t)["errors"])


def test_node_faults_on_three_hosts_count(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    monkeypatch.setitem(o.CODE, "commit", "aaa1111")
    count = lambda: o.failures("t")["count"]  # noqa: E731

    def fault(host):
        monkeypatch.setattr(o.socket, "gethostname", lambda: host)
        o.record_failure("t", "exit code 1", node_fault="GPU 0: no answer")
    for host in ("a", "a", "b", "a"):
        fault(host)
    assert count() == 0
    o.record_failure("t", "KeyError")
    assert count() == 1                                  # a real failure in between counts at once
    fault("c")
    assert count() == 6 >= o.MAX_FAILURES                # the third host: the five faults count now
    fault("d")
    assert count() == 6                                  # and each only once
    monkeypatch.setitem(o.CODE, "commit", "bbb2222")
    fault("e")
    assert count() == 0 and o.failures("t")["history_count"] == 6


def test_a_record_stays_readable_for_nodes_on_older_code(tmp_path, monkeypatch):
    """They read `code`, `count` and `by_code`, and write the record back with the entries they found."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    monkeypatch.setitem(o.CODE, "commit", "aaa1111")
    o.failure_file("t").parent.mkdir(parents=True)
    o.failure_file("t").write_text(json.dumps({"count": 1, "code": "old0000", "errors": [{"host": "x", "error": "e", "code": "old0000"}]}))
    o.record_failure("t", "exit code 1", node_fault="GPU 0: no answer")
    rec = json.loads(o.failure_file("t").read_text())
    assert (rec["code"], rec["count"], rec["by_code"]["old0000"]["count"]) == ("aaa1111", 0, 1) and len(rec["errors"]) == 2


# ---------------------------------------------------------------- E: nothing is left on the GPUs
RANK = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"


def test_ranks_do_not_outlive_a_killed_torchrun(node):
    """The ranks have their own session and hold the output pipe, on which the worker would wait for ever."""
    node.torchrun(f"subprocess.Popen([sys.executable, '-c', {RANK!r}], start_new_session=True)\n"
                  "print('step 1', flush=True); os.kill(os.getpid(), 9)")
    code, out = node.run()
    assert code == 1 and node.launches() == 3 and "torchrun left behind" in out and node.left() == {}


def test_a_process_that_cannot_be_killed_does_not_hold_the_worker(node, monkeypatch):
    """A rank stuck in the driver survives SIGKILL and keeps the pipe open."""
    monkeypatch.setattr(o, "kill_left", lambda found: list(found))
    monkeypatch.setattr(o, "LEFT_SECONDS", 0.2)
    monkeypatch.setattr(o, "say", lambda text: None)
    code = (f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {RANK!r}], start_new_session=True)\n"
            "print('last \\u2713', flush=True)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                         env={**node.env(), "V8_FAILURE_TOKEN": "tok-1"})
    heard = {"at": time.time()}
    import threading
    threading.Thread(target=o.end_left, args=(p, "tok-1", heard), daemon=True).start()
    began = time.monotonic()
    assert list(o.output_lines(p.stdout, heard)) == ["last \u2713\n"]
    assert time.monotonic() - began < 10 and len(node.left()) == 1


def test_output_lines_reads_what_the_text_pipe_did():
    p = subprocess.Popen([sys.executable, "-c", "import os; os.write(1, b'a\\rb\\r\\nc\\xff\\n\\nend')"], stdout=subprocess.PIPE)
    assert list(o.output_lines(p.stdout, {})) == ["a\n", "b\n", "c\ufffd\n", "\n", "end"]
    p.wait()


def test_a_new_start_removes_what_a_killed_worker_left(node):
    node.torchrun(f"subprocess.Popen([sys.executable, '-c', {RANK!r}], start_new_session=True)\n"
                  "open(os.environ['FAKE_DIR'] + '/up', 'w').close(); time.sleep(300)")
    worker = subprocess.Popen(["bash", str(REPO / "scripts" / "run.sh"), "x1"], env=node.env(), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not (node.path / "up").exists():
        assert worker.poll() is None
        time.sleep(0.1)
    os.kill(node.worker(), signal.SIGKILL)
    assert worker.wait(timeout=20) == 128 + signal.SIGKILL
    old = set(node.left())
    assert len(old) == 2
    node.torchrun("done()")
    code, out = node.run()
    assert code == 0 and "a killed worker left" in out and node.left() == {}, out


def test_a_start_waits_for_the_worker_that_is_still_saving(tmp_path, monkeypatch):
    """The terminal was closed and the command given again: the memory is held by a worker that is about to end."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(o, "say", lambda text: None)
    old = subprocess.Popen(["sleep", "1"])
    o.workers_dir().mkdir(parents=True)
    f = o.workers_dir() / "old.json"
    f.write_text(json.dumps({"host": o.socket.gethostname(), "pid": old.pid, "at": time.time(), "state": "working"}))
    import threading
    threading.Thread(target=old.wait, daemon=True).start()
    monkeypatch.setattr(o, "gpu_fault", lambda idle: "GPU 0: only 8 GB free; another program holds this GPU"
                        if old.returncode is None else None)
    assert o.node_unusable(["x1"]) is None
    old = subprocess.Popen(["sleep", "60"])              # one that stays: this start takes nothing
    try:
        f.write_text(json.dumps({"host": o.socket.gethostname(), "pid": old.pid, "at": time.time(), "state": "working"}))
        monkeypatch.setattr(o, "PEER_SECONDS", 0.5)
        assert "another program holds" in o.node_unusable(["x1"])
        assert o.node_unusable(["collect"]) is None and o.node_unusable(["freeze-tau"]) is None
    finally:
        old.kill()
        old.wait()


def test_a_stop_during_the_check_leaves_no_gpu_process(node):
    worker = subprocess.Popen(["bash", str(REPO / "scripts" / "run.sh"), "x1"],
                              env=node.env("0:hang,1:stubborn", GPU_CHECK_SECONDS="60"),
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    while sum(b"GPUCHECK" in c for c in node.left().values()) < 2:
        assert worker.poll() is None
        time.sleep(0.1)
    worker.send_signal(signal.SIGTERM)
    out = worker.communicate(timeout=30)[0]
    assert worker.returncode == 75 and node.launches() == 0 and node.left() == {}, out


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_stop_during_the_check_after_a_failure_counts_nothing(node, sig):
    """The GPU hangs and the check has not said so yet: the failure must not go to the task."""
    node.torchrun("print('RuntimeError: something', flush=True); sys.exit(1)")
    worker = subprocess.Popen(["bash", str(REPO / "scripts" / "run.sh"), "x1"],
                              env=node.env(FAKE_GPU_AFTER="0:hang", GPU_CHECK_SECONDS="60"),
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    while not (node.launches() and any(b"GPUCHECK" in c for c in node.left().values())):
        assert worker.poll() is None
        time.sleep(0.1)
    worker.send_signal(sig)
    out = worker.communicate(timeout=30)[0]
    assert worker.returncode == 75 and node.launches() == 1 and node.record("t0") is None and node.left() == {}, out


def test_a_process_name_that_is_not_utf8_does_not_stop_the_worker():
    """The kernel cuts a name at 15 bytes, also inside a character."""
    code = ("import ctypes, time; ctypes.CDLL(None).prctl(15, 'a\ud55c\uae00\ud55c\uae00\ud55c'.encode()); "
            "print(1, flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    try:
        p.stdout.readline()
        with pytest.raises(UnicodeDecodeError):
            Path(f"/proc/{p.pid}/stat").read_bytes().decode()
        assert p.pid in o.process_table() and p.pid in o.child_pids(os.getpid())
        o.end_orphans()
    finally:
        p.kill()
        p.wait()
        p.stdout.close()


def test_a_slow_disk_is_not_waited_for_once_per_interpreter(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(o, "interpreters", lambda first=(): ["a", "b", "c"])
    monkeypatch.setattr(o, "say", lambda text: None)
    monkeypatch.setattr(gpu_check, "IMPORT_SECONDS", 0.2)
    asked = []

    def slow(py, ids, idle):
        asked.append(py)
        time.sleep(0.3)
        return [], False
    monkeypatch.setattr(o, "run_gpu_check", slow)
    assert o.gpu_fault() is None and asked == ["a"]


def test_gpu_rows_ends_with_a_hanging_nvidia_smi(node, monkeypatch):
    monkeypatch.setenv("PATH", f"{node.path}/bin:{os.environ['PATH']}")
    node.script("bin/nvidia-smi", "#!/bin/sh\nprintf '98\\n0\\n'\n")
    assert status_view.gpu_rows() == [98, 0]
    node.script("bin/nvidia-smi", "#!/bin/sh\necho 98; exit 15\n")
    assert status_view.gpu_rows() == []
