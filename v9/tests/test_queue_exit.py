"""An idle worker is not proof that the requested experiments finished."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from v9lib import orchestrate as worker, status_view
from v9lib.common import item


def test_blocked_command_is_incomplete_but_read_only_status_succeeds(tmp_path):
    # No V8 inputs or frozen tau. X1 cannot start any GPU task.
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OM_ALLOW_ANY_WORK="1", OM_WORK=str(tmp_path),
               V8_ROOT=str(tmp_path / "v8"), V9_ROOT=str(tmp_path / "v9"), V9_PYTHON=sys.executable,
               V9_NODE_LOCK_DIR=str(tmp_path / "lock"))
    for action, code in (("x1", 3), ("status", 0)):
        result = subprocess.run(["bash", "scripts/run.sh", action], cwd=root, env=env,
                                text=True, capture_output=True, timeout=30)
        assert result.returncode == code, (result.stdout, result.stderr)
        assert ("INCOMPLETE: unfinished stages: x1;" in result.stdout) == (code == 3)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    monkeypatch.setattr(worker, "say", lambda text: None)
    monkeypatch.setitem(worker.STOP, "flag", False)
    monkeypatch.setattr(status_view, "gpu_rows", lambda: [])
    monkeypatch.setattr(worker, "run_collect", lambda: True)
    rows = {"x1": [item("x1", "olmo_math", "s5.staged", "done")],
            "e4": [item("e4", "olmo_math", "all", "blocked", "not needed", gate="closed")],
            "collect": [item("collect", "all", "files", "done", "previous report")]}
    monkeypatch.setattr(worker, "plan", lambda stage: rows.get(stage, []))
    return rows


def test_scope_and_closed_gate_use_same_snapshot_as_status(queue):
    queue["x2"] = [item("x2", "olmo_math", "all", "blocked", "missing inputs")]
    assert worker._main_work("x1", ["x1"]) == 0
    assert worker._main_work("e4", ["e4"]) == 0
    assert worker._main_work("all", ["x1", "x2", "e4", "collect"]) == 3
    queue["x2"][0]["state"] = "done"
    assert worker._main_work("all", ["x1", "x2", "e4", "collect"]) == 0


def test_previous_report_cannot_cover_a_blocked_collection(queue, monkeypatch):
    monkeypatch.setattr(worker, "run_collect", lambda: False)
    assert worker._main_work("all", ["x1", "collect"]) == 3


@pytest.mark.parametrize("full", [False, True])
def test_unreadable_stage_never_looks_complete(queue, full, tmp_path):
    (tmp_path / "v9").mkdir()

    def plan(stage):
        if stage == "x2":
            raise RuntimeError("cannot read inputs")
        return queue.get(stage, [])

    lines = []
    status_view.render(plan, worker.task_id, out=lines.append, full=full)
    output = "\n".join(lines)
    assert "ALL DONE" not in output and "All experiments: finished" not in output
    assert "planned tasks only" in lines[-2] and "Completion unknown" in lines[-1]
    records = (tmp_path / "v9/progress/lines.txt").read_text()
    assert "progress x2 ->" not in records
    assert "x2: planning error (excluded from totals)" in records


@pytest.mark.parametrize("state", ["ready", "retrying", "running", "failed", "blocked"])
def test_unfinished_state_keeps_worker_from_returning_success(queue, state, monkeypatch):
    monkeypatch.setattr(worker, "work", lambda stages: [])
    monkeypatch.setattr(worker, "status", lambda: ([{"stage": "x1", "state": state}], []))
    assert worker._main_work("x1", ["x1"]) == 3


def test_planning_and_worker_errors_keep_their_failure_code(queue, monkeypatch):
    monkeypatch.setattr(worker, "status", lambda: ([], [("x2", "missing plan")]))
    assert worker._main_work("x1", ["x1"]) == 0
    assert worker._main_work("x2", ["x2"]) == 1
    monkeypatch.setattr(worker, "work", lambda stages: ["x1:run"])
    assert worker._main_work("x1", ["x1"]) == 1


@pytest.mark.parametrize("action", ["all", "collect", "freeze-tau"])
def test_signal_during_final_check_wins_over_success(queue, monkeypatch, action):
    def stop(*args):
        worker.STOP["flag"] = True
        return True

    monkeypatch.setattr(worker, "run_collect", stop)
    monkeypatch.setattr(worker, "run_freeze_tau", stop)
    assert worker._main_work(action, ["x1", "collect"]) == 75
