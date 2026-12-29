"""CPU checks for interruption at a process boundary or between scoring blocks."""
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest

import child
from v9lib import eval_resume, orchestrate, step_resume


def test_rank_exit_wait_ignores_a_reused_pid(monkeypatch):
    killed = []
    first = {41: (1, "a"), 42: (1, "changed")}
    tables = iter([first, first, {41: (1, "new")}])
    monkeypatch.setattr(orchestrate, "process_table", lambda: next(tables))
    monkeypatch.setattr(orchestrate.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    assert orchestrate.kill_left({41: "a", 42: "b"}) == [41]
    assert killed == [(41, signal.SIGKILL)]
    assert next(tables, None) is None


class Backend:
    rank, world = 0, 2
    train_parameters = ()

    def __init__(self):
        self.generated = []

    def evaluate(self, ids, *, seed, responses):
        return self._gather({p: self._rollout(p, responses, seed)[1].mean()
                             for p in ids[self.rank::self.world]})

    def _rollout(self, prompt, responses, seed):
        self.generated.append(prompt)
        return None, np.array([(int(prompt) + seed + n) % 3 == 0 for n in range(responses)]), None

    def _gather(self, local):
        return local


def test_rank_killed_at_gather_does_not_repeat_evaluation(tmp_path):
    # SIGKILL prevents normal exception handlers and finally blocks from saving anything.
    run = """import os, signal, sys
from test_node_stop import Backend, eval_resume
class Killed(Backend):
    def _gather(self, local):
        os.kill(os.getpid(), signal.SIGKILL)
eval_resume.resumable_class(Killed, sys.argv[1])().evaluate(list(map(str, range(24))), seed=7, responses=4)
"""
    folder = Path(__file__).resolve().parent
    result = subprocess.run([sys.executable, "-c", run, str(tmp_path)], cwd=folder,
                            env=dict(os.environ, PYTHONPATH=str(folder.parent), V9_SAVE_SECONDS="3600"), timeout=30)
    assert result.returncode == -signal.SIGKILL
    ids = list(map(str, range(24)))
    fresh = eval_resume.resumable_class(Backend, tmp_path)()
    assert fresh.evaluate(ids, seed=7, responses=4) == Backend().evaluate(ids, seed=7, responses=4)
    assert fresh.generated == []
    assert len(eval_resume.read_lines(tmp_path / "rank0of2.jsonl")) == 12


def test_stop_after_cache_block_saves_the_completed_prompts(tmp_path, monkeypatch):
    from switching.runner import Interrupted
    monkeypatch.setenv("V9_SAVE_SECONDS", "3600")
    wrapped = step_resume.resumable_class(Backend, tmp_path)
    ids = list(map(str, range(24)))
    ctx = type("Context", (), {"backend": wrapped()})()

    def train(task, ctx):
        ctx.backend.evaluate(ids, seed=7, responses=4)
        raise Interrupted("interrupted in the next training step")

    with pytest.raises(Interrupted):
        child.dispatch_factory(train)({"kind": "train"}, ctx)
    fresh = wrapped()
    fresh.cost_meter = type("Meter", (), {"clock": staticmethod(lambda: 0)})()
    assert fresh.evaluate(ids, seed=7, responses=4) == Backend().evaluate(ids, seed=7, responses=4)
    assert fresh.generated == []
    assert len(eval_resume.read_lines(tmp_path / "rank0of2.jsonl")) == 12


@pytest.mark.parametrize("rc,crashes,exits", [
    (-signal.SIGTERM, [], []), (1, ["SIGHUP"], [(1, -signal.SIGHUP)]), (1, [], [(2, 75)]),
    (1, [], [(3, -signal.SIGINT)]),
])
def test_stop_without_a_rank_zero_marker(rc, crashes, exits):
    assert orchestrate.classify_exit(rc, None, crashes, False, exits)[0] == 75


@pytest.mark.parametrize("crashes,exits", [
    (["SIGTERM"], [(2, 1)]), (["SIGKILL", "SIGTERM"], []), ([], [(1, -9), (0, 75)]), ([], []),
])
def test_real_failures_are_not_classed_as_node_stops(crashes, exits):
    assert orchestrate.classify_exit(1, None, crashes, False, exits)[0] not in (0, 75)


def test_explicit_interruption_overrides_launcher_success():
    assert orchestrate.classify_exit(0, 75, [], False) == (75, None)


def test_launcher_does_not_record_interrupted_work_as_done(tmp_path, monkeypatch):
    from v9lib.common import item
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    monkeypatch.setattr(orchestrate.say, "path", tmp_path / "worker.log")
    script = tmp_path / "torchrun"
    script.write_text("#!/bin/sh\necho '{\"exit_code\":75}' > \"$V8_EXIT_FILE\"\nexit 0\n")
    script.chmod(0o700)
    monkeypatch.setattr(orchestrate.env, "cohort_python", lambda *args: str(script))
    task = item("x1", "qwen_math", "train", "ready", task={"run_id": "stopped"})
    assert orchestrate.launch("x1", task) == 75
    assert not (orchestrate.done_times_dir() / "stopped.json").exists()
    assert not orchestrate.failure_file("stopped").exists()


def test_hangup_reaches_training_stop_handler():
    # Use a separate process: neither the test runner nor a live worker receives a signal.
    code = """import signal, child
from switching import runner
child.install_hangup_handler()
runner.install_stop_handlers()
try:
    signal.raise_signal(signal.SIGHUP)
except runner.StopRequested:
    raise SystemExit(75)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], timeout=30)
    assert result.returncode == 75
