"""Queue: exit code 0 without an accepted output, storage faults, a missing interpreter, tasks another node gave up."""
import errno
import json
import os
import time

import pytest

from test_broken_node import HOST, Queue, tasks
from v9lib import orchestrate as o, storage


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(storage, "SECONDS", 0.0)
    monkeypatch.setattr(storage, "PROBE_MB", 1)
    monkeypatch.setitem(storage._said, "text", None)
    monkeypatch.setitem(o.CODE, "commit", "aaa1111")
    o.NO_PYTHON.clear()
    yield
    o.NO_PYTHON.clear()


def test_exit_0_without_an_accepted_output_is_a_failure(tmp_path, monkeypatch, capsys):
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: 0)

    def launch(stage, it):
        q.starts.append(it["task"]["task_id"])
        if len(q.starts) >= 50:
            o.STOP["flag"] = True
        return 0                                         # and the planner still calls the task ready
    monkeypatch.setattr(o, "launch", launch)
    assert o.work(["x1"])
    assert len(q.starts) == o.MAX_FAILURES * (1 + o.AUTO_RETRIES) and q.stopped() == ["x1.a"]
    assert "missing or not accepted" in o.failures("x1.a")["errors"][-1]["error"]
    assert not (o.done_times_dir() / "x1.a.json").exists()
    assert "FAILED rc=70" in capsys.readouterr().out


def test_a_finished_task_is_recorded_once_the_planner_accepts_it(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(2), lambda t: 0)
    assert o.work(["x1", "x2", "x5"]) == [] and len(q.done) == 6 == len(q.starts)
    assert (o.done_times_dir() / "x1.t0.json").exists()


def test_a_task_released_by_another_node_is_the_next_one(tmp_path, monkeypatch):
    held = {"x1.t0"}
    q = Queue(tmp_path, monkeypatch, tasks(5, ("olmo_math",)), lambda t: 75 if t in held else 0)
    real = q.launch

    def launch(stage, it):
        rc = real(stage, it)
        if rc == 0:
            held.clear()                                 # the other node ended while t1 ran here
        return rc
    monkeypatch.setattr(o, "launch", launch)
    o.work(["x1"])
    assert q.starts == ["x1.t0", "x1.t1", "x1.t0", "x1.t2", "x1.t3", "x1.t4"]


@pytest.mark.parametrize("where", ["plan", "launch"])
@pytest.mark.parametrize("code", [errno.ESTALE, errno.ENOSPC, errno.EIO, errno.EDQUOT])
def test_a_storage_fault_is_waited_out(tmp_path, monkeypatch, capsys, where, code):
    q = Queue(tmp_path, monkeypatch, tasks(2), lambda t: 0)
    left = [3]

    def faulty(real):
        def call(*a):
            if left[0]:
                left[0] -= 1
                raise OSError(code, "the shared volume")
            return real(*a)
        return call
    if where == "launch":
        monkeypatch.setattr(o, "launch", faulty(q.launch))
    else:
        from v9lib import stages
        monkeypatch.setitem(stages.PLANNERS, "x1", faulty(lambda: q.items("x1")))
    assert o.work(["x1", "x2", "x5"]) == [] and len(q.done) == 6
    assert not any(o.failures(t)["count"] for t in q.cohorts)
    assert not (o.env.v9_root() / ".state" / "stage-failures.jsonl").exists()
    assert capsys.readouterr().out.count("storage fault") == 1          # one line, not one per try


def test_a_stop_during_a_storage_fault_ends_the_worker(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(1), lambda t: 0)
    from v9lib import stages

    def gone():
        raise OSError(errno.ESTALE, "stale")
    monkeypatch.setitem(stages.PLANNERS, "x1", gone)
    assert o.work(["x1"]) == [] and q.naps == 6 and o.STOP["flag"]


def test_a_task_that_met_a_full_volume_is_not_counted(tmp_path, monkeypatch):
    full = [2]

    def outcome(tid):
        if tid == "x1.t0" and full[0]:
            full[0] -= 1
            o.CRASH.update(error="OSError: [Errno 28] No space left on device")
            return 1
        return 0
    q = Queue(tmp_path, monkeypatch, tasks(1), outcome)
    assert o.work(["x1", "x2", "x5"]) == [] and len(q.done) == 3
    assert o.failures("x1.t0")["count"] == 0 and q.starts.count("x1.t0") == 3


def test_a_task_that_always_names_the_storage_is_counted_in_the_end(tmp_path, monkeypatch):
    """The volume takes data again after every end: a full folder of this node or a damaged file, not the volume. Without a
    limit the only task left was started for ever."""
    def outcome(tid):
        o.CRASH.update(error="OSError: [Errno 28] No space left on device")
        return 1
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, outcome)
    q.on_nap = lambda n: setattr(q, "naps", 0) if len(q.starts) < 40 else None
    assert o.work(["x1"])
    assert len(q.starts) == o.STORAGE_ENDS + o.MAX_FAILURES * (1 + o.AUTO_RETRIES) and q.stopped() == ["x1.a"]


def test_the_write_test_is_as_large_as_a_checkpoint(tmp_path, monkeypatch):
    """A nearly full volume takes 1 MB, and then ends every task: three of them stopped the worker (NODE STOPPED)."""
    monkeypatch.setattr(storage, "PROBE_MB", 8)
    sizes = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (sizes.append(os.fstat(fd).st_size), real(fd)))
    storage.until_writable(tmp_path / "state")
    assert sizes == [8 << 20] and not list((tmp_path / "state").iterdir())


def test_a_cohort_whose_python_has_no_torch_gets_no_task_here(tmp_path, monkeypatch):
    monkeypatch.setattr(o.env, "cohort_python", lambda cohort, fallback: "bad" if cohort.startswith("olmo_") else "good")
    monkeypatch.setattr(o, "NO_TORCH", {"bad": "cannot import torch: ImportError: libcudnn"})
    assert o.without_python() is None and set(o.NO_PYTHON) == {"olmo_math", "olmo_mbpp"}
    q = Queue(tmp_path, monkeypatch, tasks(2), lambda t: 1 if t.startswith("x1.") else 0)
    assert o.work(["x1", "x2", "x5"]) == [] and q.done == {t for t in q.cohorts if not t.startswith("x1.")}
    assert not any(o.failures(t)["count"] for t in q.cohorts)


@pytest.mark.parametrize("line,none", [("ModuleNotFoundError: No module named 'torch'", True),
                                       ("OSError: [Errno 116] Stale file handle", False)])
def test_a_volume_that_does_not_answer_is_no_missing_torch(tmp_path, monkeypatch, line, none):
    py = tmp_path / "python"
    py.write_text(f"#!/bin/sh\necho \"GPU 0: not tested (cannot import torch: {line}); it stays in use\" >&2\n")
    py.chmod(0o755)
    monkeypatch.setattr(o, "NO_TORCH", {})
    monkeypatch.setattr(o, "say", lambda text: None)
    monkeypatch.setitem(o.STOP, "flag", False)
    o.run_gpu_check(str(py), ["0"], idle=True)
    assert (str(py) in o.NO_TORCH) is none


def test_a_restarted_worker_keeps_the_end_of_its_allocation(monkeypatch):
    """H100_EXPECTED_LIFETIME_SECONDS counts from the start of the process; the new files must not begin it again."""
    monkeypatch.setenv("H100_EXPECTED_LIFETIME_SECONDS", "3600")
    monkeypatch.setenv("H100_DEADLINE_EPOCH", "")
    monkeypatch.setattr(o.operations.ops, "_STARTED", time.time() - 3000)
    for name in ("V9_DETACHED", "V9_WORKER_LOG"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(o.say, "log_only", True)
    monkeypatch.setattr(o.say, "path", o.Path("/dev/null"))
    monkeypatch.setattr(o, "SETTLE_SECONDS", 0.0)
    monkeypatch.setitem(o.STOP, "flag", False)
    monkeypatch.setattr(o.subprocess, "run", lambda *a, **k: o.subprocess.CompletedProcess(a, 0, "", ""))

    class Began(Exception):
        pass

    def execvp(py, cmd):
        raise Began
    monkeypatch.setattr(o.os, "execvp", execvp)
    with pytest.raises(Began):
        o.restart("all")
    assert abs(float(o.os.environ["H100_DEADLINE_EPOCH"]) - time.time() - 600) < 60


def test_a_missing_interpreter_stops_only_its_cohort(tmp_path, monkeypatch):
    real = o.launch
    q = Queue(tmp_path, monkeypatch, tasks(2), lambda t: 0)
    monkeypatch.setattr(o.say, "path", tmp_path / "worker.log")
    monkeypatch.setattr(o.env, "cohort_python", lambda cohort, fallback: str(tmp_path / "gone" / "python"))
    monkeypatch.setattr(o, "launch", lambda stage, it: real(stage, it) if it["cohort"] == "olmo_math" else q.launch(stage, it))
    failed = o.work(["x1", "x2", "x5"])
    assert failed == ["x1:olmo_math"] and q.done == {t for t, c in q.cohorts.items() if c != "olmo_math"}
    assert not any(o.failures(t)["count"] for t in q.cohorts)
    row = json.loads((o.env.v9_root() / ".state" / "stage-failures.jsonl").read_text())
    assert row["stage"] == "x1" and "does not start" in row["error"] and row["host"] == HOST


def test_a_task_that_cannot_be_started_does_not_end_the_worker(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(1), lambda t: 0)

    def launch(stage, it):
        if stage == "x1":
            raise PermissionError(errno.EACCES, "lease folder")
        return q.launch(stage, it)
    monkeypatch.setattr(o, "launch", launch)
    assert set(o.work(["x1", "x2", "x5"])) == {"x1:x1.t0"} and q.done == {"x2.t0", "x5.t0"}
    assert o.failures("x1.t0")["count"] == 0


def test_a_network_error_of_a_task_is_no_storage_fault():
    assert not storage.TEXT.search("ConnectionError: [Errno 110] Connection timed out")
    assert storage.TEXT.search("OSError: [Errno 116] Stale file handle")


def test_a_full_volume_does_not_end_a_running_task(tmp_path, monkeypatch):
    """The log cannot be written while the task runs: its lines are lost, the task and its exit code are not."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setitem(o.STOP, "flag", False)
    script = tmp_path / "torchrun"
    script.write_text("#!/bin/sh\nfor i in 1 2 3; do echo line $i; done\nexit 0\n")
    script.chmod(0o755)
    monkeypatch.setattr(o.env, "cohort_python", lambda *a: str(script))
    monkeypatch.setattr(o.say, "path", o.Path("/dev/full"))
    tfile = tmp_path / "t.json"
    tfile.write_text("{}")
    assert o._run_child("x1", "olmo_math", "t", tfile) == 0


def test_damaged_state_records_do_not_end_the_worker(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(1), lambda t: 0)
    o.workers_dir().mkdir(parents=True)
    for name, text in (("a", "null"), ("b", "[1]"), ("c", '{"at": null}'), ("d", '{"at": "x"}'), ("e", "{")):
        (o.workers_dir() / f"{name}.json").write_text(text)
    o.failure_file("x1.t0").parent.mkdir(parents=True)
    o.failure_file("x1.t0").write_text("[1]")
    o.failure_file("x2.t0").write_text('{"count": null, "errors": []}')
    assert o.work(["x1", "x2", "x5"]) == [] and len(q.done) == 3
    assert o.live_workers(time.time()) == []
