import numpy as np
import pytest

from v11lib import decision, simulate, stages


def table(**settings):
    return {g: {p: {s: v for s in range(5)} for p, v in t.items()} for g, t in settings.items()}


def test_worked_example_of_the_plan():
    t = table(g1=dict(A=70, C=72, S3=73, F50=72, T19=70), g2=dict(A=50, C=50, S3=49.6, F50=49.6, T19=49))
    assert decision.losses(t, "S3")["g1"] == pytest.approx(-1)
    assert decision.worst(t, "S3") == (pytest.approx(0.4), "g2")
    out = decision.decide(t, t, {g: range(5) for g in t}, draws=200)
    assert out["A"] is False and out["verdict"] == "not supported"            # W(S3) = W(F50): a tie fails
    t["g2"]["F50"] = {s: 49.5 for s in range(5)}
    good = decision.decide(t, t, {g: range(5) for g in t}, draws=200)
    assert good["A"] is True and good["B"] is True and good["verdict"] == "supported"
    assert good["A_uncertainty"]["bootstrap"]["W(S3)-W(F50)"]["share_below_0"] == 1.0


def test_a_missing_cell_withholds_the_verdict():
    t = table(g1=dict(A=70, C=72, S3=73, F50=72, T19=70))
    del t["g1"]["T19"][3]
    out = decision.decide(t, t, {"g1": range(5)}, draws=50)
    assert out["A"] == "withheld" and out["verdict"] == "withheld" and out["missing"]["update_275"] == ["g1 T19 seed 3"]


def test_paired_statistics():
    d = decision.paired({s: v for s, v in enumerate([1, 2, 3, 4, 5.0])}, {s: 0.0 for s in range(5)})
    assert d["sign_flip_p"] == 0.0625 and (d["win"], d["tie"], d["loss"]) == (5, 0, 0)
    assert d["high"] - d["mean"] == pytest.approx(2.7764451 * np.std([1, 2, 3, 4, 5], ddof=1) / 5 ** .5)
    assert decision.holm({"a": .01, "b": .04, "c": None}) == {"a": .02, "b": .04}


def test_minimax_time_prefers_the_earlier_of_two_equal_times():
    rewards = {"x": {25: 1.0, 50: 2.0, 75: 2.0, None: 1.5}, "y": {25: 3.0, 50: 3.0, 75: 3.0, None: 1.0}}
    assert decision.minimax_time(rewards, [25, 50, 75, None])[0] == 50


def test_equal_budget_counts():
    rows = [(25, 0.0, "r", "x"), (50, 10.0, "r", "x"), (75, 20.0, "r", "x")]
    assert stages.endpoint(rows, 20.0)[0] == 75 and stages.endpoint(rows, 19.9)[0] == 50


def test_simulation():
    d = np.asarray([[-1, -1, 1], [5, -1, -1], [0, 0, 0.0]])
    assert simulate.seq_times(d).tolist() == [1, 3, 3]
    rows = {(r["law"], r["effect"]): r for r in simulate.stopping_table()}
    assert len(rows) == 30 and rows["normal", -1.0]["never"] < 0.05 < rows["normal", 0.0]["stopped_too_early"] + rows["normal", 0.0]["never"]
    assert rows["normal", 1.0]["stopped_too_early"] < rows["normal", 0.5]["stopped_too_early"]
    e = simulate.sign_flip_example()
    assert e["covariance_difference"] > 0 > e["top_k_difference"]
    assert simulate.seeds_needed(1.0, 1.0) in range(9, 12)
    assert all(r["last_evaluated_update"] <= r["whole_updates"] <= r["continuous_updates"] for r in simulate.cost_discretisation())


def test_student_t_without_scipy():
    for df, q in ((1, 12.7062), (2, 4.30265), (3, 3.18245), (4, 2.77645), (9, 2.26216), (30, 2.04227)):
        assert simulate.t_quantile(df) == pytest.approx(q, abs=1e-4)
    assert simulate.t_tail(2.0, 4) == pytest.approx(0.116117, abs=1e-6)


def test_sign_of_numpy_values_is_a_number():
    import numpy as np
    from v11lib import analysis
    assert [analysis.sign(x) for x in np.asarray([-2.0, 0.0, 3.0])] == [-1, 0, 1]
    assert analysis.sign(-1) == -1 and analysis.sign(0.5) == 1


def test_rescoring_table_reads_the_last_state_within_the_cheapest_cost(monkeypatch):
    from types import SimpleNamespace
    from v11lib import analysis, runs
    g = SimpleNamespace(root="root", seeds=[5, 6], cohort="olmo_math", name="DEV", key="DEV:olmo_math")
    items = [{"cohort": "olmo_math", "arm": f"every{e}", "seed": s, "run_id": f"e{e}s{s}", "value": u / 1000, **({} if u == 150 and e != 25 else {"update": u})}
             for e in (5, 25, 50) for s in (5, 6) for u in (75, 100, 125, 150)]          # a final evaluation names no update
    per = {"e5": 5, "e25": 2, "e50": 1}
    cost = lambda root, rid, u: per[rid.split("s")[0]] * (u if rid.startswith("e25") else u - 50)      # noqa: E731
    monkeypatch.setattr(analysis.env, "X8_COHORTS", ["olmo_math"])
    monkeypatch.setattr(analysis, "DEV", ())
    monkeypatch.setattr(analysis, "_group", lambda key: g)
    monkeypatch.setattr(analysis, "_done", lambda stage: items)
    monkeypatch.setattr(analysis, "_done_v9", lambda stage: [])
    monkeypatch.setattr(runs, "alignment_run", lambda group, seed: ("root", f"e25s{seed}"))
    monkeypatch.setattr(runs, "segment_cost", cost)
    res = {}
    analysis.e09(res)
    got = res["E09"]["rescoring"]["olmo_math"]
    assert got["at_150"] == {5: 15.0, 25: 15.0, 50: 15.0}
    assert got["equal_time"] == {5: None, 25: 10.0, 50: 15.0}                 # budget 100: 25 pays 2 per update after update 50
    items[:] = [i for i in items if not (i["arm"] == "every50" and i["seed"] == 6)]
    analysis.e09(res)
    assert res["E09"]["rescoring"]["olmo_math"]["equal_time"] == {}           # a missing seed leaves the comparison open
