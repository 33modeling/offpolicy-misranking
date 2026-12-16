"""V9-003: an evaluation killed part-way continues from its finished questions and gives the same result."""
import json
import time

import pytest

from v9lib import eval_resume, orchestrate, status_view
from v9lib.common import item

from test_status_view import fake_plan, render

TASK = {"kind": "evaluate", "snapshot_sha256": "a" * 64, "evaluation_spec_hash": "b" * 64}


class Killed(RuntimeError):
    pass


def tiny():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from switching import backends
    records, _ = backends.tiny_problem(n_candidates=24, n_val=8, n_eval=6)
    return backends.tiny_backend(records), sorted(records)


def resumable(backend, directory):
    import cluster_child
    backend.__class__ = eval_resume.resumable_class(cluster_child.protected_backend_class(type(backend)), directory)
    return backend


def count_generation(backend, monkeypatch, stop_after=None):
    """Counts the rollouts the real backend generates; raises Killed before rollout number stop_after + 1."""
    from srgc_rebuttal.torch_backend import TorchBackend
    calls = []
    original = TorchBackend._rollout

    def _rollout(self, prompt_id, responses, seed):
        if stop_after is not None and len(calls) >= stop_after:
            raise Killed(prompt_id)
        calls.append(prompt_id)
        return original(self, prompt_id, responses, seed)
    monkeypatch.setattr(TorchBackend, "_rollout", _rollout)
    return calls


def test_killed_evaluation_continues_and_equals_the_uninterrupted_one(tmp_path, monkeypatch):
    backend, ids = tiny()
    reference = backend.evaluate(ids, seed=1234, responses=8)
    directory = eval_resume.partial_dir(tmp_path, TASK)
    backend = resumable(backend, directory)
    with monkeypatch.context() as m:
        count_generation(backend, m, stop_after=11)
        with pytest.raises(Killed):
            backend.evaluate(ids, seed=1234, responses=8)
    path = directory / "rank0of1.jsonl"
    assert len(path.read_text().splitlines()) == 11
    with open(path, "a") as fh:
        fh.write('{"question": "t0')                      # a write cut by the kill
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        resumed = backend.evaluate(ids, seed=1234, responses=8)
    assert resumed == reference                           # identical per-question means
    assert len(calls) == len(ids) - 11 and not set(calls) & set(ids[:11])
    with monkeypatch.context() as m:                      # every question stored: nothing is generated again
        calls = count_generation(backend, m)
        assert backend.evaluate(ids, seed=1234, responses=8) == reference and calls == []


def test_stored_rewards_of_another_seed_count_or_verifier_are_not_used(tmp_path, monkeypatch):
    backend, ids = tiny()
    ids = ids[:6]
    directory = eval_resume.partial_dir(tmp_path, TASK)
    backend = resumable(backend, directory)
    backend.evaluate(ids, seed=1, responses=8)
    for kwargs in (dict(seed=2, responses=8), dict(seed=1, responses=4)):
        with monkeypatch.context() as m:
            calls = count_generation(backend, m)
            backend.evaluate(ids, **kwargs)
            assert calls == ids
    monkeypatch.setattr(eval_resume, "verifier_packages", lambda: {"sympy": "other"})
    calls = count_generation(backend, monkeypatch)
    backend.evaluate(ids, seed=1, responses=8)
    assert calls == ids


def test_install_only_for_evaluations_and_can_be_turned_off(tmp_path, monkeypatch):
    class Module:
        @staticmethod
        def protected_backend_class(base):
            return base
    assert not eval_resume.install(Module, tmp_path, {"kind": "train"})
    monkeypatch.setenv("V9_EVAL_RESUME", "0")
    assert not eval_resume.install(Module, tmp_path, TASK)
    monkeypatch.delenv("V9_EVAL_RESUME")
    assert eval_resume.install(Module, tmp_path, TASK) and eval_resume.install(Module, tmp_path, TASK)

    class Base:
        def evaluate(self, ids, *, seed, responses=8):
            return {}
    assert Module.protected_backend_class(Base).__name__ == "EvalResumeBase"


def test_status_lists_a_task_started_again_and_again(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    for _ in range(2):
        orchestrate.record_start("llama-s6")
    assert "never finishes" not in render(fake_plan("none"), full=False)
    orchestrate.record_start("llama-s6")
    rows = status_view.starts("llama-s6")
    assert len(rows) == 3 and rows[-1]["at"] <= time.time()
    text = render(fake_plan("none"), full=False)
    assert "Llama MATH s6.on.train" in text and "never finishes" in text and "started 3 times" in text
    for _ in range(5):                                    # a finished task is not listed, however often it started
        orchestrate.record_start("done-task")

    def plan(stage):
        if stage == "x2":
            return [item("x2", "olmo_math", "s5.sr@B", "done", task={"run_id": "done-task"})]
        return fake_plan("none")(stage)
    assert "OLMo MATH s5.sr@B" not in render(plan, full=False)
