"""X23-X24: learning-rate override, curve records (training-batch vs held-out kept apart), tables, stage wiring."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import child  # noqa: E402
from v9lib import env, x23_x24  # noqa: E402
from v9lib.common import item  # noqa: E402


def test_stages_registered_and_ordered():
    from v9lib import stages, status_view
    k = env.STAGES.index("x23")
    assert env.STAGES[k:k + 2] == ("x23", "x24") and env.STAGES[k - 1] == "x20" and env.STAGES[-1] == "collect"
    for s in env.X23_X24_STAGES:
        assert s in stages.PLANNERS and s in status_view.STAGE_TITLES
    assert "olmo_math" not in env.X23_COHORTS  # X4 already has OLMo-3 MATH seeds 10-14
    assert all("." not in tag for tag, _ in env.X24_LR)  # status keys split on '.'


def test_lr_override_survives_state_load():
    import torch
    p = torch.nn.Parameter(torch.zeros(3))
    saved = torch.optim.AdamW([p], lr=1e-5).state_dict()       # parent checkpoint at the original rate
    child.install_lr_override(3e-5)
    try:
        opt = torch.optim.AdamW([p], lr=1e-5)                 # the trainer hard-codes 1e-5
        assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)
        opt.load_state_dict(saved)                            # fork / resume restores lr 1e-5 from the state
        assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)
        p.grad = torch.ones(3)
        opt.step()                                            # first AdamW step moves by ~lr
        assert float(p.detach().abs().max()) == pytest.approx(3e-5, rel=1e-3)
    finally:
        child.LR_STATE["lr"] = None
    with pytest.raises(SystemExit):
        child.install_lr_override(5.0)


def test_lr_task_ids_differ_by_rate_and_record_the_rate():
    from switching import matrix as mx
    from v9lib.common import cfg
    c = cfg("olmo_math")
    parent = {"kind": "snapshot", "completed_update": 25, "sha256": "ab" * 32, "path": "/x", "run_id": "p"}
    base = mx.train_task(c, role="v9_x1", seed=5, method_id="on_continued", parent=parent, horizon=275, stage="s")
    a = x23_x24.lr_task(c, "lrx3", 3e-5, seed=5, method_id="on_continued", parent=parent, horizon=275)
    b = x23_x24.lr_task(c, "lrx03", 3e-6, seed=5, method_id="on_continued", parent=parent, horizon=275)
    assert len({base["run_id"], a["run_id"], b["run_id"]}) == 3
    assert a["learning_rate_override"] == 3e-5 and a["method"]["x24_learning_rate"] == 3e-5
    assert a["retain_updates"] == list(range(50, 276, 25))  # snapshot every 25 updates
    assert a["equivalence_key"] == base["equivalence_key"] and a["role"] != base["role"]  # dedupe is per role


def test_segments_stitch_branch_after_switch():
    runs = {"alignment": {"run_id": "T"}, "sr": {"run_id": "S"}, "staged": {"run_id": "B50"}, "staged_t100": None}
    assert x23_x24.segments("staged", runs, 50, 25, 275) == [("T", 25, 50), ("B50", 50, 275)]
    assert x23_x24.segments("staged_t100", runs, 50, 25, 275) == [("T", 25, 100)]
    assert x23_x24.segments("sr", runs, 50, 25, 275) == [("S", 25, 275)]


def _run(root, rid, stats=None, updates=None):
    d = root / "runs" / rid
    d.mkdir(parents=True)
    if stats is not None:
        (d / "training_stats.jsonl").write_text("".join(
            json.dumps({"completed_update": u, "reward_sum": v * 32, "valid_response_count": 32}) + "\n"
            for u, v in stats.items()))
    if updates is not None:
        (d / "attempts" / "a1").mkdir(parents=True)
        (d / "attempts" / "a1" / "updates.jsonl").write_text("".join(
            json.dumps({"completed_updates": u, "metrics": {"sample_reward": v}}) + "\n" for u, v in updates.items()))


def test_training_curve_rows_every_25_and_unmeasured(tmp_path):
    _run(tmp_path, "T", stats={u: 0.25 for u in range(1, 101)})          # trajectory incl. parent updates
    _run(tmp_path, "B", updates={u: 0.5 for u in range(51, 76)})         # branch still running (updates.jsonl)
    rows = x23_x24.curve_rows(tmp_path, [("T", 25, 50), ("B", 50, 275)], 25, 275, arm="staged")
    by = {r["update"]: r for r in rows}
    assert sorted(by) == list(range(50, 276, 25))
    assert by[50]["window_mean"] == pytest.approx(0.25) and by[50]["window_updates_recorded"] == 25
    assert by[75]["window_mean"] == pytest.approx(0.5) and by[75]["reward_at_update"] == pytest.approx(0.5)
    assert by[100]["status"] == "unmeasured" and by[100]["window_mean"] is None   # never filled from the trajectory
    assert all(r["measure"] == "training_batch_reward" for r in rows)


def test_tables_pending_until_every_seed_and_heldout_separate(monkeypatch):
    monkeypatch.setattr(x23_x24, "curve_rows", lambda *a, **k: [])
    seeds_items = []
    for s in env.X23_SEEDS:
        for arm, v in (("alignment", 0.40), ("sr", 0.42), ("staged", 0.43), ("random", 0.38)):
            if arm == "random" and s == 14:
                seeds_items.append(item("x23", "olmo_mbpp", f"s{s}.{arm}.eval", "ready", seed=s, arm=arm))
                continue
            seeds_items.append(item("x23", "olmo_mbpp", f"s{s}.{arm}.eval", "done", value=v + 0.001 * s,
                                    seed=s, arm=arm, run_id=f"r{s}{arm}"))
    lr_items = []
    for s in (5, 6, 7, 8, 9):
        for arm in ("alignment", "sr", "staged", "staged_t100", "staged_t150"):
            lr_items.append(item("x24", "olmo_math", f"s{s}.lrx3.{arm}.eval", "done",
                                 value=0.4 + (0.02 if arm == "staged" else 0) + 0.001 * s, seed=s, arm=arm,
                                 lr_tag="lrx3"))
        lr_items.append(item("x24", "olmo_math", f"s{s}.lrx3.alignment.u100.eval", "done", value=0.1, seed=s,
                             arm="alignment", update=100, lr_tag="lrx3", curve=True, late=True))
    x1 = {"olmo_mbpp": {"per_seed": {a: {s: 0.4 for s in (5, 6, 7, 8, 9)} for a in ("alignment", "sr", "staged",
                                                                                     "random")}},
          "olmo_math": {"per_seed": {a: {s: 0.4 + (0.01 if a == "staged" else 0) for s in (5, 6, 7, 8, 9)}
                                     for a in ("alignment", "sr", "staged")}}}
    res, files, train, held = x23_x24.tables(50, seeds_items, lr_items, x1, [])
    r = res["seeds"]["olmo_mbpp"]
    assert r["staged_minus_alignment"]["status"] == "measured"
    assert r["staged_minus_alignment"]["mean_delta_pp"] == pytest.approx(3.0)
    assert r["staged_minus_alignment_pooled_5_14"]["n_training_seeds"] == 10
    assert r["staged_minus_random"]["status"] == "pending"     # seed 14 Random not measured
    assert res["seeds"]["qwen_mbpp"]["staged_minus_sr"]["status"] == "pending"
    lr = res["lr"]["lrx3"]
    assert lr["staged_minus_alignment"]["mean_delta_pp"] == pytest.approx(2.0)   # curve value at 100 not mixed in
    assert lr["interaction_staged_minus_alignment"]["mean_delta_pp"] == pytest.approx(1.0)
    assert lr["rule_tau_275"] == 50
    assert res["lr"]["lrx03"]["staged_minus_alignment"]["status"] == "pending"
    assert "x23_seeds.tex" in files and "x24_lr.tex" in files and "\\pending{X23-X24}" in files["x24_lr.tex"]
    assert all(h["measure"].startswith("heldout") for h in held)
    unmeasured = [h for h in held if h["status"] == "unmeasured"]
    assert len(unmeasured) == 1 and unmeasured[0]["reward_fraction"] is None
    assert {h["update"] for h in held if h["stage"] == "x24"} == {100, 275}
