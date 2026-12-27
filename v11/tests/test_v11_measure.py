import json

import numpy as np
import pytest

import toyrun
from switching import matrix as mx
from v10lib import hooks, rule as v10
from v10lib.engine import read_checks
from v11lib import measure, split

WIDE = {"n": [20, 40, 80], "responses": [4, 8, 16], "validation": [20, 50, 100], "dims": [16, 64]}


def gram_task(env, snap, u=25, wide=None, **kw):
    return {"kind": "v11_grams", "task_id": f"g.{u}", "cohort_id": "smoke_toy", "training_seed": env["seed"], "completed_update": u,
            "snapshot_path": snap["path"], "snapshot_sha256": snap["sha256"], "source": {}, "candidates": 80 if wide else 40,
            "dims": wide["dims"] if wide else [64], "candidate_responses": 32, "validation_responses": 16, "assignments": 4,
            "exact_prompts": 6 if wide else 0, "wide": wide, "out_dir": f"g{u}", **kw}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = toyrun.setup(tmp_path_factory.mktemp("m"))
    e["main"] = toyrun.seq(e)
    toyrun.run(e, e["main"])
    return e


def test_the_double_split_is_the_check_of_the_run(env):
    out = measure.execute(gram_task(env, env["prefix"], wide=WIDE), env["ctx"])
    r = json.loads(open(out["path"]).read())
    first = read_checks(env["root"] / "runs" / env["main"]["run_id"])[0]
    assert r["candidate_ids"][:40] == first["candidate_ids"]
    assert r["statistics"]["D"]["double"] == pytest.approx(first["D"], rel=1e-5)
    assert r["statistics"]["gain_alignment_minus_cached_top_k"]["picked_alignment"] == [
        first["candidate_ids"].index(i) for i in first["alignment_selected"]]
    assert {f"D_{x}" for x in ("full", "half")} <= set(r["statistics"]["reference"]["2x"])
    rows = r["statistics"]["wide"]
    base = [x for x in rows if x["value"] in (40, 8, 50, 64) and x["k"] == 4]
    assert all(x["D"] == pytest.approx(first["D"], rel=1e-5) and x["top_k_overlap"] == 1 for x in base)
    assert not [x for x in rows if x.get("status")]
    assert len(r["exact"]) == 6 and all(set(v["sketched"]) == {"16", "64"} for v in r["exact"].values())
    assert not (env["root"] / "g25" / "parts").exists() and (env["root"] / "g25" / "grams.npz").is_file()
    assert measure.execute(gram_task(env, env["prefix"], wide=WIDE), env["ctx"])["status"] == "skipped_complete"


def test_measurements_continue_after_a_kill(env, monkeypatch):
    snap = mx.parent_from_snapshot(env["root"], env["main"]["run_id"], 50)
    whole = measure.execute(gram_task(env, snap, 50), env["ctx"])
    part, calls = gram_task(env, snap, 50, out_dir="g50b"), []
    original = measure.ToyGradients.responses

    def dies(self, *a):
        calls.append(a)
        if len(calls) == 90:
            raise KeyboardInterrupt
        return original(self, *a)
    monkeypatch.setattr(measure.ToyGradients, "responses", dies)
    with pytest.raises(KeyboardInterrupt):
        measure.execute(part, env["ctx"])
    kept = len(list((env["root"] / "g50b" / "parts").glob("[!.]*.npz")))
    assert kept > 20
    calls.clear()
    monkeypatch.setattr(measure.ToyGradients, "responses", lambda self, *a: calls.append(a) or original(self, *a))
    again = measure.execute(part, env["ctx"])
    assert len({a[0] for a in calls}) == 140 - kept
    a, b = (json.loads(open(x["path"]).read())["statistics"] for x in (whole, again))
    assert a == b


def test_rates_continue_after_a_kill(env, monkeypatch):
    ids = env["ctx"].data["candidate_ids"][:70]
    task = {"kind": "v11_rates", "task_id": "r", "cohort_id": "smoke_toy", "training_seed": 5, "completed_update": 0, "snapshot_path": None,
            "prompt_ids": ids, "responses": 8, "purpose": "x", "out_dir": "r1"}
    backend = env["ctx"].backend
    a = json.loads(open(measure.execute(task, env["ctx"])["path"]).read())["rate"]
    original, seen = backend.evaluate, []

    def dies(chunk, **kw):
        if len(seen) == 2:
            raise KeyboardInterrupt
        seen.append(chunk)
        return original(chunk, **kw)
    monkeypatch.setattr(backend, "evaluate", dies)
    with pytest.raises(KeyboardInterrupt):
        measure.execute({**task, "out_dir": "r2"}, env["ctx"])
    seen.clear()
    monkeypatch.setattr(backend, "evaluate", lambda chunk, **kw: seen.append(chunk) or original(chunk, **kw))
    assert json.loads(open(measure.execute({**task, "out_dir": "r2"}, env["ctx"])["path"]).read())["rate"] == a
    assert len(seen) == 2


def test_whole_centring_and_reward_mix_are_computed_as_defined():
    r = np.asarray([[1, 0, 0, 0, 1, 1, 1, 1.0]])
    assert np.allclose(split.loo(r, 4), [[1, -1 / 3, -1 / 3, -1 / 3, 0, 0, 0, 0]])
    assert np.allclose(split.loo(r, 8)[0, 0], 1 - 4 / 7)
    x = [3.0, 1.0, 2.0, 2.0]
    assert split.spearman(x, x) == pytest.approx(1.0)
    assert split.cov([1, 2, 3], [2, 4, 6]) == pytest.approx(v10.covariance([1, 2, 3], [2, 4, 6]))


def test_torch_sketch_and_gradients_equal_the_scorer():
    """The per-response gradients weighted by the scorer's advantages are the scorer's projected gradient."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from switching import backends
    records, data = backends.tiny_problem()
    b = backends.tiny_backend(records, projection_dim=16)
    ids = data["candidate_ids"][:12]
    want = b.score_gradients(ids, responses=8, group_size=4, seed=11)
    g, used = measure.TorchGradients(b, [16, 32]), 0
    with g.scoring():
        for i in ids:
            rewards, lengths, dense = g.responses(i, 8, 11)
            assert len(lengths) == 8 and min(lengths) >= 1
            adv, got = split.loo(np.asarray(rewards), 4), np.zeros(16)
            if len(set(rewards)) > 1:
                used += 1
                for a, x in zip(adv, dense()):
                    got += a / 8 * g.sketch(x)[16]
            assert np.allclose(got, want[i], atol=1e-5 + 1e-4 * np.abs(want[i]).max())
    assert used and torch.is_grad_enabled()
    assert hooks.wanted({"kind": "v10_score"})
