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
    path = env["root"] / "r1" / "rows.jsonl"
    original_rows = path.read_bytes().splitlines(keepends=True)
    damaged = b"".join(original_rows[:-2] + [original_rows[-3], b'{"torn"'])
    path.write_bytes(damaged)
    seen.clear()
    assert measure.execute(task, env["ctx"])["status"] == "measured"
    assert seen == [ids[60:]]
    assert next(path.parent.glob("rows.invalid-*.jsonl")).read_bytes() == damaged
    assert measure.execute(task, env["ctx"])["status"] == "skipped_complete"
    assert json.loads((path.parent / "summary.json").read_text())["rate"] == a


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


def test_wide_exact_check_reuses_first_draw_and_survives_restarts(env, monkeypatch):
    from pathlib import Path
    from v9lib.completion import _check_v11
    task = gram_task(env, env["prefix"], wide=WIDE, out_dir="wide_reuse")
    task["exact_prompts"] = 8
    original = measure.ToyGradients.responses
    log = []
    def observe(self, *args):
        log.append(args)
        return original(self, *args)
    monkeypatch.setattr(measure.ToyGradients, "responses", observe)
    ref = measure.execute(task, env["ctx"])
    expected = json.loads(Path(ref["path"]).read_text())
    assert len(log) == len(set(log)) == 520
    assert len(expected["exact"]) == 8
    _check_v11(Path(ref["path"]).parent, task, expected)
    # Drop all process state during validation accumulation, candidate checking,
    # and after the last prompt but before matrix assembly.
    replay = dict(task, out_dir="wide_replay")
    log.clear()
    publish = measure._publish
    targets = iter(["val-003.npz", "cand-005.npz", "cand-079.npz"])
    stop = next(targets)
    def interrupt(path, arrays):
        publish(path, arrays)
        if path.name == stop:
            raise KeyboardInterrupt
    monkeypatch.setattr(measure, "_publish", interrupt)
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            measure.execute(replay, env["ctx"])
        stop = next(targets, None)
    assert measure.saved(env["root"], replay) == (180, 181)
    result = measure.execute(replay, env["ctx"])
    assert len(log) == len(set(log)) == 520
    actual = json.loads(Path(result["path"]).read_text())
    assert actual["exact"] == expected["exact"]
    assert actual["statistics"] == expected["statistics"]
    assert measure.saved(env["root"], replay) == (181, 181)
    out = Path(result["path"]).parent
    with np.load(Path(ref["path"]).parent/"grams.npz") as a, np.load(out/"grams.npz") as b:
        for key in a.files:
            assert np.array_equal(a[key], b[key])
    (out/"grams.npz").write_bytes(b"torn")
    with pytest.raises(ValueError, match="incomplete V11 matrices"):
        _check_v11(out, replay, actual)


def test_batched_derivatives_match_individual_ones_and_fall_back(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from switching import backends
    records, data = backends.tiny_problem()
    backend = backends.tiny_backend(records, projection_dim=16)
    grad = measure.TorchGradients(backend, [16])
    original = backend._logps_batch
    sizes = []
    def count(group, start):
        sizes.append(len(group))
        return original(group, start)
    monkeypatch.setattr(backend, "_logps_batch", count)
    with grad.scoring():
        _, _, dense = grad.responses(data["candidate_ids"][0], 8, 19)
        grad.batch = 1
        ref = [grad.sketch(x)[16] for x in dense()]
        assert sizes == [1] * 8
        sizes.clear()
        grad.batch = 2
        current = [grad.sketch(x)[16] for x in dense()]
        assert sizes == [2] * 4
        np.testing.assert_allclose(current, ref, atol=1e-5, rtol=1e-4)
        def unsupported(group, start):
            if len(group) > 1:
                raise RuntimeError("vmap unsupported")
            return original(group, start)
        monkeypatch.setattr(backend, "_logps_batch", unsupported)
        np.testing.assert_array_equal([grad.sketch(x)[16] for x in dense()], ref)
        assert grad.batch == 1


def test_repair_result_without_reusing_invalid_completion(env):
    from pathlib import Path
    from types import SimpleNamespace
    from v11lib import stages
    ctx = env["ctx"]
    g = SimpleNamespace(root=env["root"], cohort="smoke_toy")
    task = gram_task(env, env["prefix"], out_dir="repair")
    path = Path(measure.execute(task, ctx)["path"]).parent / "grams.npz"
    assert stages._measure("f2", g, task, "g")["state"] == "done"
    with np.load(path) as archive:
        arrays = dict(archive)
    np.savez(path, **dict(arrays, cv64=np.ones(1)))
    assert stages._measure("f2", g, task, "g")["state"] == "ready"
    assert measure.saved(g.root, task) == (0, 141)
    assert measure.execute(task, ctx)["status"] == "measured"
    with np.load(path) as repaired:
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], repaired[key])
    assert measure.execute(task, ctx)["status"] == "skipped_complete"
    with pytest.raises(ValueError, match="identity"):
        measure.execute(dict(task, task_id="other"), ctx)
    assert stages._measure("f2", g, task, "g")["state"] == "done"
