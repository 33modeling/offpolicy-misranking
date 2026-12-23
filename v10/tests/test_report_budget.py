from v10lib import report, rule


def test_check_series_needs_every_state():
    ok = [(25, {"check": {"D": 0.1, "D_budget_aware": -0.2}}), (50, {"check": {"D": -0.3, "D_budget_aware": -0.4}})]
    assert report.check_series(ok, "D_budget_aware") == [(25, -0.2), (50, -0.4)]
    assert report.check_series(ok + [(75, None)], "D") is None
    assert report.check_series(ok + [(75, {"check": {"D": 0.0}})], "D_budget_aware") is None


def test_budget_aware_series_can_switch_where_d_does_not():
    ok = [(25, {"check": {"D": 0.1, "D_budget_aware": -0.2}}), (50, {"check": {"D": 0.05, "D_budget_aware": -0.4}})]
    assert rule.rule_seq(report.check_series(ok, "D")) is None
    assert rule.rule_seq(report.check_series(ok, "D_budget_aware")) == 50


def test_e1_check_without_kappa_is_completed_from_the_source_run(tmp_path, monkeypatch):
    """A scoring task loads its state as a fork (no update records), so its check has no D - lambda; the report
    completes it from the recorded pass and the training seconds per update of the run that made the state."""
    import json

    class S:
        cohort, root, P, every = "olmo_math", tmp_path, 25, 25
        loc = {"seeds": {"5": {"prefix_path": str(tmp_path / "prefix.pt")}}}
    run = tmp_path / "runs" / "traj" / "attempts" / "a1"
    run.mkdir(parents=True)
    rows = [{"event_id": f"t{u}", "source_phase": "training", "completed_update": u, "gpu_seconds": 10.0 + (u >= 50)}
            for u in range(25, 75)]
    rows += [{"event_id": "s25", "source_phase": "selection", "completed_update": 25, "gpu_seconds": 999.0},
             {"event_id": "x", "source_phase": "training", "completed_update": 30, "gpu_seconds": 5.0,
              "attribution": "exclusive_stage", "parent_event_id": "t30"}]
    (run / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(report, "run_root", lambda cohort, run_id: tmp_path if run_id == "traj" else None)
    monkeypatch.setattr("switching.runner.run_events", lambda rdir, **k: [json.loads(x) for x in
                                                                        (rdir / "attempts" / "a1" / "events.jsonl")
                                                                        .read_text().splitlines()])
    assert report.training_seconds_from_ledger(tmp_path, "traj", 50) == 10.0          # updates 26..50 only
    assert report.training_seconds_from_ledger(tmp_path, "traj", 75) == 10.5
    assert report.training_seconds_from_ledger(tmp_path, "traj", 25) is None
    check = {"D": 0.3, "selection_gpu_seconds": 100.0, "mean_mbar": 0.5, "gain_cached": 0.2, "D_budget_aware": None}
    summary = {"check": check, "source": {"kind": "alignment_trajectory", "run_id": "traj"}}
    want = 0.3 - rule.budget_lambda(100.0 / 10.0, 25, 0.5, 0.2, 1.694)
    assert report.budget_value(S, 5, 50, summary, 1.694) == want
    # a recorded value is kept as it is
    assert report.budget_value(S, 5, 75, {"check": {**check, "D_budget_aware": -7.0}}, 1.694) == -7.0
    # the prefix state: no run of this tree made it, its own update records give the seconds
    monkeypatch.setattr(report, "training_seconds_from_state", lambda path: 20.0 if path.endswith("prefix.pt") else None)
    got = report.budget_value(S, 5, 25, {"check": check, "source": {"kind": "prefix", "run_id": None}}, 1.694)
    assert got == 0.3 - rule.budget_lambda(100.0 / 20.0, 25, 0.5, 0.2, 1.694)
    # nothing to complete it from: stays open
    assert report.budget_value(S, 6, 50, {"check": check, "source": {"run_id": "gone"}}, 1.694) is None
    assert report.budget_value(S, 6, 75, {"check": {"D": 0.1}, "source": {"run_id": "traj"}}, 1.694) is None
