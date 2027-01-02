import numpy as np
import pytest

import toyrun
from switching import matrix as mx, snapshots
from v10lib.engine import read_checks
from v11lib import rules, tasks

INITIAL = {"kind": "initial", "completed_update": 0, "sha256": None, "path": None, "run_id": None}


def make(env, arm, base="on_continued", block=None, seq=False, parent=None, horizon=None, **kw):
    return tasks.train(env["cfg"], role="t", seed=env["seed"], arm=arm, base=base, parent=parent or env["prefix"],
                       horizon=horizon or env["H"], stage="test", block=block, seq=seq, **kw)


def same(env, a, b):
    x, y = toyrun.final_state(env, a), toyrun.final_state(env, b)
    assert np.array_equal(x["backend"]["weights"], y["backend"]["weights"])
    assert np.array_equal(x["backend"]["m"], y["backend"]["m"])


def history(env, task):
    """Full update records (the log files keep a fixed set of keys, the saved state keeps all of them)."""
    return toyrun.final_state(env, task)["history"]


def both_ways(tmp_path, build, stop):
    """An interrupted and resumed run ends in the state of an uninterrupted one."""
    envs = [toyrun.setup(tmp_path / k) for k in ("one", "two")]
    ts = [build(e) for e in envs]
    assert toyrun.run(envs[0], ts[0]) == "completed_horizon"
    assert toyrun.run(envs[1], ts[1], stop_after=stop) == "interrupted"
    assert toyrun.run(envs[1], ts[1]) == "completed_horizon"
    a, b = (toyrun.final_state(e, t) for e, t in zip(envs, ts))
    assert np.array_equal(a["backend"]["weights"], b["backend"]["weights"])
    ua, ub = (history(e, t) for e, t in zip(envs, ts))
    assert len(ua) == ts[0]["horizon"] - ts[0]["parent"]["completed_update"]
    assert [r["train_ids"] for r in ua] == [r["train_ids"] for r in ub]
    return envs[0], ts[0], ua


@pytest.mark.parametrize("name", ["T", "N", "B"])
def test_online_rule_is_its_replay_and_resumes(tmp_path, name):
    block = {"rule": name, **({"kappa": 20.0} if name == "B" else {})}
    env, task, _ = both_ways(tmp_path, lambda e: make(e, name.lower() + "3", block=block, seq=True), 137)
    rows = read_checks(env["root"] / "runs" / task["run_id"])
    path = [(r["update"], r["rule_value"]) for r in rows]
    at = rules.first(path, rules.ONLINE[name])
    assert at == next((r["update"] for r in rows if r["decision"] == "switch"), None)
    if name == "B":
        assert all(r["rule_value"] == pytest.approx(r["D"] - r["lambda_fixed"]) for r in rows)


def test_budget_rule_without_cost_is_the_main_arm(tmp_path):
    env = toyrun.setup(tmp_path)
    main, zero = toyrun.seq(env), make(env, "b3", block={"rule": "B", "kappa": 0.0}, seq=True)
    toyrun.run(env, main), toyrun.run(env, zero)
    same(env, main, zero)
    d = [[(r["update"], r["D"], r["S"], r["V"], r["decision"]) for r in read_checks(env["root"] / "runs" / t["run_id"])] for t in (main, zero)]
    assert d[0] == d[1]


@pytest.mark.parametrize("batch", [{"kind": "observed", "rate": 0.5}, {"kind": "mixture", "epsilon": 0.25}, {"kind": "periodic", "period": 100},
                                   {"kind": "difficulty"}])
def test_low_cost_selectors_resume(tmp_path, batch):
    env, task, rows = both_ways(tmp_path, lambda e: make(e, "cheap", base="sr_early", block={"batch": batch}, parent=INITIAL), 60)
    assert len(rows) == env["H"] and all(len(set(r["train_ids"])) == 4 for r in rows)
    if batch["kind"] == "observed":
        assert all(r["observed_cache"]["same_rollouts"] for r in rows)
        rate = toyrun.final_state(env, task)["v11"]["rate"]
        assert any(rate[i] != np.mean(env["ctx"].data["cached_rewards"][i]) for i in rate)
    if batch["kind"] == "periodic":
        assert [r["checkpoint"] for r in rows if r["selection_refreshed"]] == [0, 100, 200]
        assert {r["checkpoint"] // 25 % 4 for r in rows if r["selector"] == "on_policy"} == {0}


@pytest.mark.parametrize("seq", [True, False])
def test_prompt_mix_changes_inside_the_window_only(tmp_path, seq):
    block = {"stress": [[125, 200, 0.9]]}
    env, task, rows = both_ways(tmp_path, lambda e: make(e, "x", base="on_continued" if seq else "bank_sr_t025", block=block, seq=seq), 150)
    shares = {r["checkpoint"]: r["stress_hard_share"] for r in rows if r["stress_hard_share"] is not None}
    assert {t for t, x in shares.items() if x == 0.9} == {t for t in shares if 125 <= t < 200} and len(shares) >= 10
    plain = toyrun.seq(env) if seq else toyrun.plain(env, "bank_sr_t025")
    toyrun.run(env, plain)
    assert [r["train_ids"] for r in rows[:100]] == [r["train_ids"] for r in toyrun.updates(env, plain)[:100]]


@pytest.mark.parametrize("every", [5, 50])
def test_rescoring_interval_changes_only_the_refreshes(tmp_path, every):
    def build(e):
        a = toyrun.plain(e, "on_continued")
        toyrun.run(e, a)
        check = max(25, every)
        return make(e, f"every{every}", block={"config": {"selection_interval": every, "check_interval": check, "first_check": check}},
                    parent=mx.parent_from_snapshot(e["root"], a["run_id"], 50), horizon=150,
                    extra={"check_interval": check, "first_check": check, "monitor": False})
    _, _, rows = both_ways(tmp_path, build, 77)
    assert [r["checkpoint"] for r in rows if r["selection_refreshed"]] == list(range(50, 150, every))


def test_rloo_trains_and_resumes(tmp_path):
    env, task, _ = both_ways(tmp_path, lambda e: make(e, "rloo", base="sr_early", parent=INITIAL, block={"config": {"objective": "rloo"}}), 40)
    grpo = make(env, "grpo", base="sr_early", parent=INITIAL, block={})
    toyrun.run(env, grpo)
    assert toyrun.final_state(env, task)["config"]["objective"] == "rloo"
    assert not np.array_equal(toyrun.final_state(env, task)["backend"]["weights"], toyrun.final_state(env, grpo)["backend"]["weights"])


def test_branches_after_the_switch_are_the_uninterrupted_policy(tmp_path):
    """Cached after the switch = an independent Cached branch from the saved state (E04), and a refreshed run extended
    from its last state keeps its cache."""
    env = toyrun.setup(tmp_path)
    main = make(env, "forced", block={"rule": "N"}, seq=True)
    old = rules.ONLINE["N"]
    rules.ONLINE["N"] = lambda ds: len(ds) == 3
    try:
        toyrun.run(env, main)
    finally:
        rules.ONLINE["N"] = old
    snap = mx.parent_from_snapshot(env["root"], main["run_id"], 75)
    branch = make(env, "bank_sr_t075", base="bank_sr_t075", parent=snap)
    toyrun.run(env, branch)
    same(env, main, branch)
    refreshed = make(env, "refreshed", base="bank_srrefresh_t150", block={}, parent=mx.parent_from_snapshot(env["root"], main["run_id"], 150))
    toyrun.run(env, refreshed)
    logged = [r["metrics"].get("cache_top100_replaced") for r in toyrun.updates(env, refreshed)]
    assert logged[0] is not None and 0 <= logged[0] <= 1 and logged[1:] == [None] * (len(logged) - 1)
    last = mx.parent_from_snapshot(env["root"], refreshed["run_id"], env["H"])
    more = make(env, "more", base="bank_sr_t275", block={"keep_cache": True}, parent=last, horizon=300)
    toyrun.run(env, more)
    assert toyrun.final_state(env, more)["sr_ranked_ids"] == toyrun.final_state(env, refreshed)["sr_ranked_ids"]


def test_plain_runs_do_not_change(tmp_path):
    env = toyrun.setup(tmp_path)
    a, b = toyrun.plain(env, "on_continued"), make(env, "again", block={})
    toyrun.run(env, a), toyrun.run(env, b)
    same(env, a, b)


def test_longer_training_is_the_uninterrupted_main_rule(tmp_path):
    """f15: a main-rule run that had not switched at its last update goes on with its sum. The continuation is the run
    that was planned with the longer horizon from the start, before and after the switch; without the parent's D values
    it would decide on another sum."""
    env = toyrun.setup(tmp_path)
    old = rules.ONLINE["N"]
    whole = make(env, "whole", block={"rule": "N"}, seq=True, horizon=350)
    head = make(env, "head", block={"rule": "N"}, seq=True, horizon=150)
    rules.ONLINE["N"] = lambda ds: len(ds) == 9                 # switch at the ninth check of the whole path: update 225
    try:
        toyrun.run(env, whole), toyrun.run(env, head)
        rest = make(env, "rest", block={"rule": "N", "keep_sum": True}, seq=True, horizon=350,
                    parent=mx.parent_from_snapshot(env["root"], head["run_id"], 150))
        assert toyrun.run(env, rest, stop_after=190) == "interrupted"
        toyrun.run(env, rest)
    finally:
        rules.ONLINE["N"] = old
    same(env, whole, rest)
    a, b = ([(r["update"], r["n"], r["S"], r["decision"]) for r in read_checks(env["root"] / "runs" / t["run_id"])] for t in (whole, rest))
    assert b == [r for r in a if r[0] >= 150] and b[-1][0] == 225 and b[-1][3] == "switch"
    with pytest.raises(Exception, match="keep_sum"):
        toyrun.run(env, make(env, "late", block={"keep_sum": True}, seq=True, horizon=375,
                             parent=mx.parent_from_snapshot(env["root"], rest["run_id"], 350)))


def test_rotation_draws_from_the_best_prompts_and_resumes(tmp_path):
    """f18: same scoring passes as Alignment, 4 of the 12 best at every update; also stopped inside a block."""
    env, task, rows = both_ways(tmp_path, lambda e: make(e, "top12", block={"rotate": {"top": 12}}), 137)
    plain = toyrun.plain(env, "on_continued")
    toyrun.run(env, plain)
    first = history(env, plain)[0]
    assert rows[0]["on_ids"] == first["on_ids"] and rows[0]["ranking_scores"] == first["ranking_scores"]
    assert rows[0]["selected_on_ids"] == first["selected_on_ids"]
    for k in range(0, len(rows), 25):
        block = rows[k:k + 25]
        assert block[0]["selection_refreshed"] and not any(r["selection_refreshed"] for r in block[1:])
        order = sorted(block[0]["ranking_scores"], reverse=True)
        best = {i for i, s in zip(block[0]["on_ids"], block[0]["ranking_scores"]) if s >= order[11]}
        used = {i for r in block for i in r["train_ids"]}
        assert used <= best and len(used) > 4 and all(len(set(r["train_ids"])) == 4 for r in block)


def test_rotation_over_four_prompts_is_alignment(tmp_path):
    env = toyrun.setup(tmp_path)
    task, plain = make(env, "top04", block={"rotate": {"top": 4}}), toyrun.plain(env, "on_continued")
    toyrun.run(env, task), toyrun.run(env, plain)
    assert [set(r["train_ids"]) for r in history(env, task)] == [set(r["train_ids"]) for r in history(env, plain)]
    with pytest.raises(Exception, match="rotate"):
        toyrun.run(env, make(env, "top41", block={"rotate": {"top": 41}}))


def test_observed_rates_start_from_the_initial_cache_at_the_switch(tmp_path):
    """f17: the branch of a saved Alignment state is Cached until a rate has moved, and resumes."""
    def build(e):
        a = toyrun.plain(e, "on_continued")
        toyrun.run(e, a)
        return make(e, "s3_observed", base="bank_sr_t100", block={"batch": {"kind": "observed", "rate": 0.5}},
                    parent=mx.parent_from_snapshot(e["root"], a["run_id"], 100))
    env, task, rows = both_ways(tmp_path, build, 160)
    cached = make(env, "cached", base="bank_sr_t100", block={}, parent=task["parent"])
    toyrun.run(env, cached)
    assert set(rows[0]["train_ids"]) == set(history(env, cached)[0]["train_ids"])
    assert all(r["observed_cache"]["same_rollouts"] for r in rows)
    assert [r["train_ids"] for r in rows] != [r["train_ids"] for r in history(env, cached)]
