"""A node where every task fails (broken GPU) must not stop the tasks of the whole queue (2026-12-23)."""
import json
import time

import pytest

from v9lib import orchestrate as o
from v9lib.common import item

HOST = "bad"


class Queue:
    """Ready tasks of three stages; `outcome(tid)` gives the exit code of a start on this node."""

    def __init__(self, tmp_path, monkeypatch, cohorts, outcome):
        monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
        monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
        self.root, self.outcome = tmp_path, outcome
        self.cohorts, self.starts, self.done, self.naps = cohorts, [], set(), 0
        self.on_nap = lambda n: None
        from v9lib import stages
        for s in ("x1", "x2", "x5"):
            monkeypatch.setitem(stages.PLANNERS, s, lambda s=s: self.items(s))
        monkeypatch.setattr(o.socket, "gethostname", lambda: HOST)
        monkeypatch.setattr(o, "launch", self.launch)
        monkeypatch.setattr(o, "nap", self.nap)
        monkeypatch.setitem(o.STOP, "flag", False)
        monkeypatch.setitem(o.BEAT, "beat", None)

    def items(self, stage):
        return [item(stage, c, t, "done" if t in self.done else "ready", task={"run_id": t, "task_id": t})
                for t, c in self.cohorts.items() if t.startswith(stage + ".")]

    def launch(self, stage, it):
        tid = it["task"]["task_id"]
        self.starts.append(tid)
        rc = self.outcome(tid)
        if rc == 0:
            self.done.add(tid)
        return rc

    def nap(self, seconds):
        self.naps += 1
        self.on_nap(self.naps)
        if self.naps >= 6:
            o.STOP["flag"] = True

    def peer(self, host="good", **fields):
        d = o.workers_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{host}-1.json").write_text(json.dumps({"host": host, "pid": 1, "at": time.time(), "state": "working",
                                                      **fields}))

    def stopped(self):
        return [t for t in self.cohorts if o.failures(t)["count"] >= o.MAX_FAILURES]


def tasks(n=4, cohorts=("olmo_math", "qwen_math", "llama_math")):
    return {f"{s}.t{i}": c for s, c in zip(("x1", "x2", "x5"), cohorts) for i in range(n)}


@pytest.mark.parametrize("peer", [True, False])
def test_node_stops_after_three_different_tasks_failed_in_a_row(tmp_path, monkeypatch, capsys, peer):
    q = Queue(tmp_path, monkeypatch, tasks(), lambda t: 1)
    if peer:
        q.peer()
    assert o.work(["x1", "x2", "x5"])
    assert len(q.starts) == len(set(q.starts)) == 3 and q.stopped() == [] and q.naps == 0
    assert not any(o.failures(t).get("auto_retries") for t in q.cohorts)
    assert "NODE STOPPED: 3 different tasks failed in a row on bad" in capsys.readouterr().out
    rec = json.loads((o.env.v9_root() / ".state" / "stage-failures.jsonl").read_text().splitlines()[-1])
    assert rec["stage"] == "node" and "takes no more work" in rec["error"]


def test_failed_task_is_left_to_a_live_node_until_this_one_finished_a_task(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: 1)
    q.peer()
    o.work(["x1"])
    assert q.starts == ["x1.a"] and q.naps == 6          # waits, does not use the second attempt
    q.starts.clear()
    o.STOP["flag"], q.naps = False, 0
    q.cohorts["x2.b"] = "qwen_math"
    o.failure_file("x1.a").unlink()
    fails = iter([1, 0, 0])                              # a fails, b finishes: the node is good, a is tried again here
    q.outcome = lambda t: next(fails)
    o.work(["x1", "x2"])
    assert q.starts == ["x1.a", "x2.b", "x1.a"] and q.done == {"x1.a", "x2.b"}


def test_waiting_ends_when_the_other_node_is_gone(tmp_path, monkeypatch):
    fails = iter([1, 0])
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: next(fails))
    q.peer(state="waiting")                              # live but idle: it may take the task
    q.on_nap = lambda n: n == 2 and q.peer(at=time.time() - 9999)
    o.work(["x1"])
    assert q.naps == 2 and q.starts == ["x1.a", "x1.a"] and q.done == {"x1.a"}


def test_only_a_node_that_takes_the_stage_counts(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: 1)
    q.peer(stages=["x12"])
    assert not o.other_nodes("x1") and o.other_nodes("x12")
    q.peer(host=HOST)                                    # another worker on this host: the same GPUs
    assert not o.other_nodes("x1")


def test_errors_of_one_cohort_do_not_stop_a_good_node(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(), lambda t: 1 if t.startswith("x1.") else 0)
    q.peer()
    q.on_nap = lambda n: None
    o.work(["x1", "x2", "x5"])
    assert q.done == {t for t in q.cohorts if not t.startswith("x1.")}
    assert q.starts[:3] == ["x1.t0", "x1.t1", "x2.t0"]


def test_automatic_restarts_are_not_used_by_a_failing_node(tmp_path, monkeypatch):
    two = {"x1.a": "olmo_math", "x2.b": "qwen_math"}
    q = Queue(tmp_path, monkeypatch, two, lambda t: 1)   # alone, two tasks: both attempts, then no restart budget used
    o.work(["x1", "x2"])
    assert sorted(q.stopped()) == sorted(two) and len(q.starts) == 4
    assert not any(o.failures(t).get("auto_retries") for t in two)


def test_a_single_flaky_task_alone_still_restarts_by_itself(tmp_path, monkeypatch):
    fails = iter([1, 1, 1, 0])
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: next(fails))
    o.work(["x1"])
    assert q.done == {"x1.a"} and len(o.failures("x1.a")["auto_retries"]) == 1


def test_restart_of_stopped_tasks_is_left_to_the_healthy_node(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, {"x1.a": "olmo_math"}, lambda t: 1)
    h = o.NodeHealth()
    assert h.may_restart_stopped()
    h.failure("x1.a", "olmo_math")
    assert h.may_restart_stopped()                       # nobody else
    q.peer(failed_in_a_row=1)
    assert h.may_restart_stopped()                       # the other one is no better: no deadlock
    q.peer(failed_in_a_row=0)
    assert not h.may_restart_stopped()
    h.success()
    assert h.may_restart_stopped()


def test_interrupted_or_busy_tasks_do_not_count(tmp_path, monkeypatch):
    q = Queue(tmp_path, monkeypatch, tasks(), lambda t: 75)
    q.peer()
    o.work(["x1", "x2", "x5"])
    assert len(q.starts) >= 12 and q.stopped() == [] and not o.failure_file("x1.t0").is_file()


def test_heartbeat_names_stages_and_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    b = o.Beat()
    monkeypatch.setitem(o.BEAT, "beat", b)
    b.rec["stages"] = ["x1"]
    h = o.NodeHealth()
    h.failure("t", "c")
    b.set(state="choosing")
    rec = json.loads(b.path.read_text())
    assert rec["stages"] == ["x1"] and rec["failed_in_a_row"] == 1
    b.close()


@pytest.mark.parametrize("full", [True, False])
def test_status_names_the_stopped_node(tmp_path, monkeypatch, full):
    from v9lib import status_view
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))

    def screen():
        lines = []
        status_view.render(lambda s: [item("x1", "olmo_math", "s5.staged", "ready", task={"run_id": "t"})] if s == "x1"
                           else [], lambda t: t["run_id"], out=lines.append, full=full)
        return "\n".join(lines)
    assert "NODE STOPPED" not in screen()
    with monkeypatch.context() as m:
        m.setattr(o.socket, "gethostname", lambda: "bad-node")
        o.record_stage_failure("node", "3 different tasks failed in a row")
    text = screen()
    assert "NODE STOPPED" in text and "bad-node" in text and "do not add up" not in text, text
    d = o.workers_dir()
    d.mkdir(parents=True, exist_ok=True)                 # started again there: no longer listed
    (d / "bad-node-1.json").write_text(json.dumps({"host": "bad-node", "pid": 1, "at": time.time(), "state": "waiting"}))
    assert "NODE STOPPED" not in screen()
