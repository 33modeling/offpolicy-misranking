"""Half sums inside the real scorer (frozen TorchBackend on a random 4-layer model; CPU software checks)."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v9" / "tests"))
pytest.importorskip("torch")
pytest.importorskip("peft")

from test_eval_resume import Killed, count_generation, tiny  # noqa: E402
from v9lib import step_resume  # noqa: E402
from v10lib import halves  # noqa: E402


def score(backend, ids, seed=11, split=True):
    if hasattr(backend, "v10_split"):
        backend.v10_split = split
    try:
        return backend.score_gradients(ids, responses=8, group_size=4, seed=seed)
    finally:
        if hasattr(backend, "v10_split"):
            backend.v10_split = False


def half_backend(directory=None, step_dir=None):
    import cluster_child
    backend, ids = tiny()
    cls = halves.half_class(cluster_child.protected_backend_class(type(backend)), directory)
    cls._v10_mode, cls._v10_checked = "tap", False
    if step_dir is not None:
        cls = step_resume.resumable_class(cls, step_dir)
    backend.__class__ = cls
    return backend, ids


def reference_half(ids, monkeypatch, seed=11):
    """Half A by definition: the unchanged scorer with the advantages of half B set to zero."""
    import srgc_rebuttal.torch_backend as tb
    plain, _ = tiny()
    real = tb.loo_advantages

    def only_a(rewards, group_size):
        adv = np.array(real(rewards, group_size), dtype=np.float64, copy=True)
        adv[len(adv) // 2:] = 0
        return adv
    with monkeypatch.context() as m:
        m.setattr(tb, "loo_advantages", only_a)
        return score(plain, ids, seed)


def test_full_vectors_unchanged_and_half_a_exact(monkeypatch):
    plain, ids = tiny()
    want = score(plain, ids)
    backend, _ = half_backend()
    got = score(backend, ids)
    assert list(got) == list(want) and all(np.array_equal(got[i], want[i]) for i in ids)
    last = backend.v10_last
    ref = reference_half(ids, monkeypatch)
    assert set(last["half_a"]) == set(ids)
    assert all(np.array_equal(last["half_a"][i], ref[i]) for i in ids)
    assert last["modes"]["vector"] > 0 and sum(last["modes"].values()) == len(ids)
    assert last["extra_backward"] == 0 and last["separate"] == 0 and last["taps"] > 0
    assert type(backend)._v10_checked
    # half B is the rest, and is itself the scorer's value with half A zeroed (up to float addition order)
    import srgc_rebuttal.torch_backend as tb
    real = tb.loo_advantages

    def only_b(rewards, group_size):
        adv = np.array(real(rewards, group_size), dtype=np.float64, copy=True)
        adv[:len(adv) // 2] = 0
        return adv
    with monkeypatch.context() as m:
        m.setattr(tb, "loo_advantages", only_b)
        ref_b = score(tiny()[0], ids)
    for i in ids:
        assert np.allclose(got[i] - last["half_a"][i], ref_b[i], rtol=1e-4, atol=1e-5)
    # without the flag the wrapper is the plain scorer and keeps no result
    backend.v10_last = None
    again = score(backend, ids, split=False)
    assert backend.v10_last is None and all(np.array_equal(again[i], want[i]) for i in ids)


def test_separate_projection_gives_the_same_halves(monkeypatch):
    backend, ids = half_backend()
    tapped = dict(score(backend, ids)), backend.v10_last
    type(backend)._v10_mode = "separate"
    full = score(backend, ids)
    last = backend.v10_last
    assert last["separate"] > 0 and last["taps"] == 0
    assert all(np.array_equal(full[i], tapped[0][i]) for i in ids)
    assert all(np.array_equal(last["half_a"][i], tapped[1]["half_a"][i]) for i in ids)


def test_unaudited_projection_falls_back(monkeypatch, capsys):
    """A scorer that draws its sketch in another way is detected; half A is then projected separately."""
    import srgc_rebuttal.torch_backend as tb
    backend, ids = half_backend()
    want = dict(score(backend, ids)), backend.v10_last["half_a"]
    type(backend)._v10_mode, type(backend)._v10_checked = "tap", False

    def other_project(self, name, gradient):
        rng = np.random.default_rng(tb.stream_seed(self.projection_seed, 0, name))
        flat = gradient.detach().reshape(-1).float().cpu().numpy()
        signs = rng.choice([-1.0, 1.0], size=len(flat))          # signs first: not the audited order
        buckets = rng.integers(self.projection_dim, size=len(flat))
        return np.bincount(buckets, weights=flat * signs, minlength=self.projection_dim).astype(np.float64)
    monkeypatch.setattr(tb.TorchBackend, "_project", other_project)
    got = score(backend, ids)
    last = backend.v10_last
    assert type(backend)._v10_mode == "separate" and last["separate"] > 0
    assert "projected separately" in capsys.readouterr().out
    plain = score(tiny()[0], ids)
    assert all(np.array_equal(got[i], plain[i]) for i in ids)
    ref = reference_half(ids, monkeypatch)
    assert all(np.array_equal(last["half_a"][i], ref[i]) for i in ids)
    del want


def test_micro_batch_across_the_halves_costs_one_more_backward(monkeypatch):
    plain, ids = tiny()
    plain.logprob_micro_batch = 8
    want = score(plain, ids)
    backend, _ = half_backend()
    backend.logprob_micro_batch = 8
    got = score(backend, ids)
    last = backend.v10_last
    assert all(np.array_equal(got[i], want[i]) for i in ids)
    assert last["extra_backward"] > 0
    ref = reference_half(ids, monkeypatch)
    for i in ids:
        assert np.allclose(last["half_a"][i], ref[i], rtol=1e-4, atol=1e-5)


def test_killed_scoring_block_keeps_the_halves(tmp_path, monkeypatch):
    """Step-resume above the half split: prompts a killed attempt finished are not scored again and their halves
    come from the file written before the kill."""
    whole, ids = half_backend()
    ids = ids[:20]
    want = dict(score(whole, ids)), whole.v10_last["half_a"]
    step_dir = step_resume.partial_dir(tmp_path, "run")
    backend, _ = half_backend(step_dir, step_dir)
    with monkeypatch.context() as m:
        count_generation(backend, m, stop_after=9)
        with pytest.raises(Killed):
            score(backend, ids)
    assert len((step_dir / "rank0of1.jsonl").read_text().splitlines()) == 9
    assert len((step_dir / "v10-half-rank0of1.jsonl").read_text().splitlines()) >= 9
    backend, _ = half_backend(step_dir, step_dir)              # a new process
    with monkeypatch.context() as m:
        calls = count_generation(backend, m)
        got = score(backend, ids)
    assert calls == ids[9:]
    assert all(np.array_equal(got[i], want[0][i]) for i in ids)
    assert all(np.array_equal(backend.v10_last["half_a"][i], want[1][i]) for i in ids)
    assert backend.v10_last["reused"] == 9


def test_missing_half_of_a_reused_prompt_drops_the_partial_block(tmp_path, monkeypatch):
    step_dir = step_resume.partial_dir(tmp_path, "run")
    backend, ids = half_backend(step_dir, step_dir)
    ids = ids[:20]
    with monkeypatch.context() as m:
        count_generation(backend, m, stop_after=9)
        with pytest.raises(Killed):
            score(backend, ids)
    (step_dir / "v10-half-rank0of1.jsonl").unlink()
    backend, _ = half_backend(step_dir, step_dir)
    with pytest.raises(RuntimeError, match="scores it again"):
        score(backend, ids)
    assert not (step_dir / "rank0of1.jsonl").exists()
    backend, _ = half_backend(step_dir, step_dir)              # the next attempt scores the block from the start
    got = score(backend, ids)
    plain = score(tiny()[0], ids)
    assert all(np.array_equal(got[i], plain[i]) for i in ids)


def test_extra_cost_of_the_split_is_small_on_the_tiny_model():
    """Software check of the accounting only; the real-model cost is recorded per check in seq_checks.jsonl."""
    backend, ids = half_backend()
    score(backend, ids)                    # first call pays the one-time comparison
    began = time.perf_counter()
    score(backend, ids, seed=12)
    total = time.perf_counter() - began
    assert 0 <= backend.v10_last["extra_seconds"] < total


def test_changed_world_pairs_full_and_half_projections(tmp_path, monkeypatch):
    from srgc_rebuttal.torch_backend import TorchBackend

    backend, ids = half_backend(tmp_path, tmp_path)
    ids = ids[:16]
    backend.rank, backend.world = 0, 4

    def stop_before_collective(self, local):
        raise Killed("other ranks absent")

    with monkeypatch.context() as m:
        m.setattr(TorchBackend, "_gather", stop_before_collective)
        with pytest.raises(Killed):
            score(backend, ids)
    # Only rank 0 is present in this CPU simulation. Remove one companion vector.
    import json
    path = tmp_path / "v10-half-rank0of4.jsonl"
    lines = path.read_text().splitlines()
    assert json.loads(lines[0])["prompt"] == ids[0]
    path.write_text("\n".join(lines[1:]) + "\n")
    actual, _ = half_backend(tmp_path, tmp_path)
    with monkeypatch.context() as m:
        calls = count_generation(actual, m)
        got = score(actual, ids)
    assert calls == [p for p in ids if p not in ids[4::4]]
    plain, _ = half_backend()
    want = score(plain, ids)
    assert actual.v10_last["reused"] == 3
    for p in ids:
        assert np.array_equal(got[p], want[p])
        assert np.array_equal(actual.v10_last["half_a"][p], plain.v10_last["half_a"][p])
