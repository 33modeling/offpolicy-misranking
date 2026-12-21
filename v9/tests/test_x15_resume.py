"""X15 SR arm (16 prompts per update, 160 candidates, SR from the update-25 state of the X15 trajectory): a run killed
inside an update continues from its saved update and ends in the same state as a run that was never killed, and every
restart begins at a later update (12-21: OLMo MATH s6.sr.train was started again and again without finishing)."""

import dataclasses
import shutil

import pytest

from v9lib import stages

H, P = 37, 25


class Killed(BaseException):
    """A kill inside an update: no handler of the runner sees it (as with SIGKILL, nothing is saved by the dying run)."""


def _ctx(out, seed, parts):
    from switching import smoke
    srgc, PE, feat, ans, data = parts
    ctx = smoke.toy_ctx(out, seed, srgc, PE, feat, ans, data, H)
    o = stages.X15_OVERRIDES   # the fake child applies the task's plan_overrides the same way
    ctx.config = dataclasses.replace(ctx.config, training_prompts=o["training_prompts"],
                                     scoring_prompts=o["scoring_prompts_per_set"])
    return ctx


def _trajectory(out, seed, parts, c):
    """The X15 trajectory from the initial model to the shared prefix (update 25)."""
    from switching.runner import execute_train
    traj = stages.x15_task(c, seed=seed, method_id="on_continued", parent=stages.X15_INITIAL, horizon=P, interval=25)
    assert execute_train(traj, _ctx(out, seed, parts))["completed_updates"] == P
    return traj


def _sr_task(out, traj, seed, c):
    """The SR task from the trajectory's update-25 state, as stages._x15_cohort plans it."""
    from switching import matrix as mx
    pre = mx.parent_from_snapshot(out, traj["run_id"], P)
    assert pre is not None
    sr = stages.x15_task(c, seed=seed, method_id=f"bank_sr_t{P:03d}", parent=pre, horizon=H, interval=25,
                         deps=[traj["run_id"]])
    assert sr["plan_overrides"] == {"training_prompts": 16, "scoring_prompts_per_set": 160}
    assert sr["latest_every"] == 1   # the state is saved after every update
    return sr


def _updates(out, rid):
    """Per-update records of the surviving lineage: for each update the record of the attempt that completed it last."""
    from switching.common import read_json, read_jsonl
    order = [a["attempt_id"] for a in read_json(out / "runs" / rid / "manifest.json")["attempts"]]
    rows = {}
    for attempt in order:
        for r in read_jsonl(out / "runs" / rid / "attempts" / attempt / "updates.jsonl"):
            rows[r["completed_updates"]] = (r["train_ids"], r["metrics"], r["selector"])
    return rows


def test_x15_sr_killed_twice_resumes_to_the_uninterrupted_result(tmp_path):
    from switching import backends, coderepo
    from switching.common import read_json, read_jsonl
    from switching.engine import make_engine_class
    from switching.runner import execute_train
    try:
        srgc = coderepo.srgc()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"code repository not available: {exc}")
    feat, ans, data = backends.toy_problem(0)
    parts = (srgc, make_engine_class(srgc), feat, ans, data)
    c = stages.x15_cfg("olmo_math")
    assert c["training"]["prompts_per_update"] == 16 and c["training"]["scoring_prompts_per_set"] == 160
    seed = 6

    base, whole, cut = tmp_path / "base", tmp_path / "whole", tmp_path / "cut"
    traj = _trajectory(base, seed, parts, c)
    shutil.copytree(base, whole)           # both runs branch from the same prefix bytes
    shutil.copytree(base, cut)
    one = _sr_task(whole, traj, seed, c)
    done = execute_train(one, _ctx(whole, seed, parts))
    assert done["completed_updates"] == H and done["status"] == "completed_horizon"

    task = _sr_task(cut, traj, seed, c)
    assert task["run_id"] == one["run_id"]   # same parent bytes, same protocol: the same run
    saved = []
    for kill_in_call in (4, 6):            # killed inside update 28 -> 29, then inside 33 -> 34
        ctx = _ctx(cut, seed, parts)       # a new context, as a new process on another node
        train, calls = ctx.backend.train, {"n": 0}

        def killing_train(ids, *a, _train=train, _calls=calls, _kill=kill_in_call, **k):
            assert len(ids) == 16
            out = _train(ids, *a, **k)     # the optimizer step is done, the update is not recorded yet
            _calls["n"] += 1
            if _calls["n"] == _kill:
                raise Killed()
            return out
        ctx.backend.train = killing_train
        with pytest.raises(Killed):
            execute_train(task, ctx)
        m = read_json(cut / "runs" / task["run_id"] / "manifest.json")
        assert m["status"] not in ("completed_horizon", "completed_budget", "failed")
        last = max(r["completed_updates"] for a in m["attempts"] for r in
                   read_jsonl(cut / "runs" / task["run_id"] / "attempts" / a["attempt_id"] / "updates.jsonl"))
        saved.append(last)
    assert saved == [P + 3, P + 8]   # the update the kill fell into is lost, every earlier one is kept
    got = execute_train(task, _ctx(cut, seed, parts))
    assert got["completed_updates"] == H and got["status"] == "completed_horizon"

    m = read_json(cut / "runs" / task["run_id"] / "manifest.json")
    begun = [a["start_update"] for a in m["attempts"]]
    assert begun == [P, P + 3, P + 8]             # progress grows across restarts; never back to 25 or 0
    assert [a["start"] for a in m["attempts"]] == ["fork", f"resume@{P + 3}", f"resume@{P + 8}"]
    a, b = _updates(whole, one["run_id"]), _updates(cut, task["run_id"])
    assert sorted(a) == list(range(P + 1, H + 1)) == sorted(b)
    assert a == b                                   # the same prompts and the same training rewards at every update
    end = lambda out: {r["completed_update"]: r for r in read_jsonl(out / "runs" / one["run_id"] / "snapshots.jsonl")}[H]  # noqa: E731
    # the learner state (weights, optimizer, selection state); the file bytes also hold wall-clock costs
    assert end(whole)["identity"]["state_hash"] == end(cut)["identity"]["state_hash"]

