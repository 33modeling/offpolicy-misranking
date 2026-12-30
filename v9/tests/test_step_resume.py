"""V9-005: a long scoring or cache block inside an update continues after a kill, with equal results and cost."""
import json

import numpy as np
import pytest

from v9lib import eval_resume, orchestrate, status_view, step_resume
from v9lib.common import item
from v9lib.resume_rows import seal

from test_eval_resume import Killed, count_generation, tiny
from test_status_view import fake_plan, render


def wrapped(tmp_path, events=None):
    import cluster_child
    backend, ids = tiny()
    if events is not None:
        backend.cost_meter.record = events.append
    backend.__class__ = step_resume.resumable_class(cluster_child.protected_backend_class(type(backend)),
                                                    step_resume.partial_dir(tmp_path, "run"))
    return backend, ids


def score(backend, ids, seed=11):
    return backend.score_gradients(ids, responses=8, group_size=4, seed=seed)


def test_killed_scoring_block_continues_with_equal_gradients(tmp_path, monkeypatch):
    plain, ids = tiny()
    ids = ids[:20]
    reference = score(plain, ids)
    assert any(np.any(v) for v in reference.values())
    backend, _ = wrapped(tmp_path)
    with monkeypatch.context() as m:
        count_generation(backend, m, stop_after=9)
        with pytest.raises(Killed):
            score(backend, ids)
    path = step_resume.partial_dir(tmp_path, "run") / "rank0of1.jsonl"
    assert len(path.read_text().splitlines()) == 9
    with open(path, "a") as fh:
        fh.write('{"key": {')
    backend, _ = wrapped(tmp_path)                      # a new process
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        got = score(backend, ids)
    assert calls == ids[9:]
    assert list(got) == list(reference) and all(np.array_equal(got[i], reference[i]) for i in ids)


def test_killed_cache_rebuild_continues_and_is_charged_in_full(tmp_path, monkeypatch):
    plain, ids = tiny()
    reference = plain.evaluate(ids, seed=5, responses=8)
    backend, _ = wrapped(tmp_path)
    with monkeypatch.context() as m:
        count_generation(backend, m, stop_after=15)
        with pytest.raises(Killed):
            backend.evaluate(ids, seed=5, responses=8)
    path = step_resume.partial_dir(tmp_path, "run") / "rank0of1.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        r["seconds"] = 100.0
        context = r.pop("context")
        del r["checksum"]
        r.update(seal(r, context, 0, 1))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    events = []
    backend, _ = wrapped(tmp_path, events)
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        with backend.cost_meter.phase("cache_refresh", 25, 0):
            assert backend.evaluate(ids, seed=5, responses=8) == reference
    assert calls == ids[15:]
    done = events[-1]
    assert done["state"] == "finished" and 1500 <= done["wall_seconds"] < 1600     # 15 x 100 s + the rest
    assert sum(s["rank_wall_seconds"] for s in done["stages"].values()) == pytest.approx(done["wall_seconds"])


def test_rows_of_another_policy_seed_or_small_blocks(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_SAVE_SECONDS", "0")
    import torch
    backend, ids = wrapped(tmp_path)
    ids = ids[:14]
    score(backend, ids)
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        score(backend, ids)
        assert calls == []
        score(backend, ids, seed=12)
        assert calls == ids
    with torch.no_grad():
        backend.train_parameters[0][1].add_(0.5)
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        score(backend, ids)
        assert calls == ids
    path = step_resume.partial_dir(tmp_path, "run") / "rank0of1.jsonl"
    assert len(path.read_text().splitlines()) == 14                                 # the old policy's rows are gone
    backend.evaluate(ids[:4], seed=1, responses=8)
    backend.train(ids[:4], responses=8, objective="grpo", seed=3)
    assert len(path.read_text().splitlines()) == 14


def test_install_only_for_trainings(tmp_path, monkeypatch):
    class Module:
        @staticmethod
        def protected_backend_class(base):
            return base
    assert not step_resume.install(Module, tmp_path, {"kind": "evaluate", "run_id": "r"})
    monkeypatch.setenv("V9_EVAL_RESUME", "0")
    assert not step_resume.install(Module, tmp_path, {"kind": "train", "run_id": "r"})
    monkeypatch.delenv("V9_EVAL_RESUME")
    assert step_resume.install(Module, tmp_path, {"kind": "train", "run_id": "r"})
    assert eval_resume.install(Module, tmp_path, {"kind": "bench", "task_id": "t", "snapshot_sha256": "a"})


def test_status_shows_saved_questions_of_an_evaluation_that_is_started_often(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    task = {"kind": "evaluate", "task_id": "x20-s5", "run_id": "x20-s5", "snapshot_sha256": "a" * 64,
            "evaluation_spec_hash": "b" * 64}
    for _ in range(4):
        orchestrate.record_start("x20-s5")

    def plan(stage):
        if stage == "x20":
            return [item("x20", "qwen_mbpp", "s5.sr", "ready", task=task)]
        return fake_plan("none")(stage)
    assert "never finishes" in render(plan, full=False)
    d = eval_resume.partial_dir(tmp_path / "v9" / "qwen_mbpp", task)
    d.mkdir(parents=True)
    from test_cache_layout import Backend
    backend = eval_resume.resumable_class(Backend, d, task)
    ids = list(map(str, range(300)))
    for rank in range(4):
        b = backend(rank, 4)
        rollout = b._rollout

        def interrupt(p, responses, seed):
            if len(b.generated) == 30:
                raise Killed(p)
            return rollout(p, responses, seed)
        b._rollout = interrupt
        with pytest.raises(Killed):
            b.evaluate(ids, seed=5, responses=8)
    text = render(plan, full=False)
    assert "120 of 300 (40%)" in text and "continues" in text and "never finishes" not in text


def test_status_shows_saved_updates_of_a_training_that_is_started_often(tmp_path, monkeypatch):
    import os
    import time
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    task = {"kind": "train", "run_id": "olmo_math.v9_x15.s6.bank_sr_t025.aaaa", "horizon": 275}
    for _ in range(4):
        orchestrate.record_start(task["run_id"])

    def plan(stage):
        if stage == "x15":
            return [item("x15", "olmo_math", "s6.sr.train", "ready", task=task)]
        return fake_plan("none")(stage)
    text = render(plan, full=False)
    assert "never finishes" in text and "saved no update (saved update: none)" in text
    a = tmp_path / "v9" / "olmo_math" / "runs" / task["run_id"] / "attempts" / "a1"
    a.mkdir(parents=True)
    (a / "updates.jsonl").write_text("".join(json.dumps({"completed_updates": u}) + "\n" for u in range(26, 91)))
    text = render(plan, full=False)
    assert "update 90 of 275 saved" in text and "continues" in text and "never finishes" not in text
    old = time.time() - 86400   # the records are older than the last three starts: nothing was saved since
    os.utime(a / "updates.jsonl", (old, old))
    text = render(plan, full=False)
    assert "never finishes" in text and "saved update: 90 of 275" in text


def test_gather_saves_once_per_block_even_before_an_hour_has_passed(tmp_path, monkeypatch):
    backend, ids = wrapped(tmp_path)
    ids, path = ids[:14], step_resume.partial_dir(tmp_path, "run") / "rank0of1.jsonl"
    first = score(backend, ids)
    assert len(path.read_text().splitlines()) == 14
    calls = count_generation(backend, monkeypatch)
    assert all(np.array_equal(score(backend, ids)[i], first[i]) for i in ids) and calls == []
    assert len(path.read_text().splitlines()) == 14
    backend._v9_last -= 3601
    score(backend, ids, seed=12)
    assert len(path.read_text().splitlines()) == 28 and not backend._v9_waiting


def test_bounded_host_copy_preserves_frozen_projection(tmp_path):
    """Simulate the transfer boundary without needing CUDA."""
    torch = pytest.importorskip("torch")
    from srgc_rebuttal.torch_backend import TorchBackend

    class FakeDevice:
        is_cuda = True
        copies = 0

        def __init__(self, values):
            self.values = values

        def numel(self):
            return self.values.numel()

        def detach(self):
            return self

        def cpu(self):
            self.copies += 1
            return self.values

    backend, _ = tiny()
    values = torch.arange(262144 * 3 + 7, dtype=torch.float32)
    expected = TorchBackend._project(backend, "probe", values)
    backend.__class__ = step_resume.resumable_class(type(backend), tmp_path)
    staged = FakeDevice(values)
    assert np.array_equal(backend._project("probe", staged), expected)
    assert staged.copies == 1
