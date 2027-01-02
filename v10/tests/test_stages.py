"""Planners, gate and report against a fake work tree (toy backend)."""

import json

import pytest

from v9lib import env, stages as v9_stages, status_view
from v10lib import report, rule, stages as st


def test_stages_are_in_the_queue_after_x1():
    k = env.STAGES.index("x1")
    assert env.STAGES[k + 1:k + 6] == st.STAGES == env.V10_STAGES
    for s in st.STAGES:
        assert s in v9_stages.PLANNERS and status_view.STAGE_TITLES[s] == st.TITLES[s]
        assert status_view.STAGE_TITLES[s].isascii()
    assert status_view.COHORT_NAMES["gemma_math"] == "Gemma MATH"
    assert env.cohort_python("gemma_math", "fallback") == "fallback"


def test_gemma_python_precedence(monkeypatch):
    for name in ("V8_PYTHON_GEMMA_MATH", "GEMMA_PYTHON", "LLAMA_PYTHON", "PAIR_PYTHON", "V8_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLAMA_PYTHON", "/l/python")
    assert env.cohort_python("gemma_math", "x") == "/l/python"
    monkeypatch.setenv("GEMMA_PYTHON", "/g/python")
    assert env.cohort_python("gemma_mbpp", "x") == "/g/python"


def test_missing_inputs_are_one_blocked_line_per_cohort(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUP_VOLUME", str(tmp_path))
    monkeypatch.setenv("OM_USER", "u")
    for name in ("OM_WORK", "V8_ROOT", "V9_ROOT", "V9_ALLOW_FAKE"):
        monkeypatch.delenv(name, raising=False)
    for name in st.STAGES:
        items = st.PLANNERS[name]()
        cohorts = {i["cohort"] for i in items}
        assert cohorts == (set(env.BANK_COHORTS) if name == "e3" else set(st.COHORTS)), name
        assert all(i["state"] == "blocked" and i["reason"] and i["task"] is None for i in items), name
    gemma = [i for i in st.e2_items() if i["cohort"] == "gemma_math"][0]
    assert "Gemma plan not found" in gemma["reason"] and "gemma4-12b-it-math.json" in gemma["reason"]


def test_paired_statistics():
    a = {5: 0.50, 6: 0.52, 7: 0.49, 8: 0.55, 9: 0.51}
    b = {5: 0.48, 6: 0.52, 7: 0.50, 8: 0.50, 9: 0.50}
    p = report.paired(a, b, [5, 6, 7, 8, 9])
    d = [2.0, 0.0, -1.0, 5.0, 1.0]
    m = sum(d) / 5
    sd = (sum((x - m) ** 2 for x in d) / 4) ** 0.5
    assert p["mean_pp"] == pytest.approx(m) and (p["plus"], p["zero"], p["minus"]) == (3, 1, 1)
    assert p["ci_low_pp"] == pytest.approx(m - 2.776 * sd / 5 ** 0.5)
    assert report.paired(a, {5: 0.1}, [5, 6, 7, 8, 9])["status"].startswith("pending (1 of 5")
    assert "pending" in report.fmt_mean({5: 0.5}, [5, 6])


def test_task_identity_and_score_task(tmp_path):
    class S:
        cohort = "olmo_math"
    t = st.score_task(S, 5, "cached", 75, {"path": "/x/s.pt", "sha256": "ab" * 32}, {"kind": "cached_run"})
    assert t["kind"] == "v10_score" and t["rule_sha256"] == rule.load_rule()[1]
    assert t["out_dir"] == "v10/e1/s5/cached-u075" and "." not in t["task_id"].split(".u075.")[1]
    other = st.score_task(S, 5, "cached", 75, {"path": "/x/s.pt", "sha256": "cd" * 32}, {})
    assert other["task_id"] != t["task_id"]
    json.dumps(t)


def test_reverse_gate_opens_only_when_the_mirrored_rule_fires(tmp_path):
    class S:
        cohort, root, H, seeds = "olmo_math", tmp_path, 275, [5, 6]

    def put(seed, values):
        for u, d in zip(st.probe_updates(S), values):
            p = tmp_path / "v10" / "e1" / f"s{seed}" / f"cached-u{u:03d}"
            p.mkdir(parents=True, exist_ok=True)
            (p / "summary.json").write_text(json.dumps({"check": {"D": d}, "rule_sha256": rule.load_rule()[1]}))
    assert st.probe_updates(S) == [75, 125, 175, 225]
    state, reason, _ = st.reverse_gate(S)
    assert state == "wait" and "8 state(s) not scored" in reason
    put(5, [0.2, -0.5, 0.1, -0.3])
    put(6, [-0.1, 0.2, -0.4, 0.1])
    state, reason, detail = st.reverse_gate(S)
    assert state == "closed" and reason.startswith("not needed:") and detail[5]["fires_at"] is None
    put(6, [0.3, 0.2, 0.1, 0.1])            # two positive probes: S_2 > V_2
    state, reason, detail = st.reverse_gate(S)
    assert state == "open" and detail[6]["fires_at"] == 125 and "[6]" in reason


def test_agreement_of_statistic_and_contrast():
    a = report.agreement([(1.0, 2.0), (-1.0, -1.0), (2.0, 3.5), (-0.5, 0.25)])
    assert a["checks"] == 4 and a["sign_agree"] == 3 and 0.9 < a["pearson_r"] < 1
    assert report.agreement([(1.0, 1.0)])["pearson_r"] is None


def test_closed_gate_items_are_marked_for_the_status_screen(monkeypatch):
    from types import SimpleNamespace
    from v9lib import status_view
    monkeypatch.setattr(st, "Setting", lambda cohort: SimpleNamespace(cohort=cohort))
    monkeypatch.setattr(st, "reverse_gate", lambda s: ("closed", "not needed: x", {}))
    items = st.e4_items()
    assert len(items) == len(st.COHORTS) and all(status_view.not_needed(i) for i in items)
    monkeypatch.setattr(st, "reverse_gate", lambda s: ("wait", "waiting for the e1 reverse probe", {}))
    assert not any(status_view.not_needed(i) for i in st.e4_items())


def test_online_comparison_matrix(monkeypatch):
    from types import SimpleNamespace

    def setting(cohort, fresh=False):
        seeds = list(range(10, 15) if fresh else range(5, 10))
        return SimpleNamespace(cohort=cohort, seeds=seeds, root="test",
                               prefix=lambda seed: (cohort, seed),
                               prefix_tasks={seed: {"run_id": str(seed)} for seed in seeds})

    monkeypatch.setattr(st, "Setting", setting)
    monkeypatch.setattr(st, "fresh_setting", lambda cohort: setting(cohort, True))
    monkeypatch.setattr(st, "fresh_parent", lambda s, seed: s.prefix(seed))
    monkeypatch.setattr(st, "is_complete", lambda *args: True)
    monkeypatch.setattr(st, "baseline_curves", lambda *args: [])
    monkeypatch.setattr(st, "gemma_baseline", lambda s, seed, arm: s.prefix(seed))
    monkeypatch.setattr(st, "seq_run", lambda s, seed, arm, role, parent: parent)
    monkeypatch.setattr(st, "_train_eval", lambda stage, s, task, key, **kw: [(task, kw["arm"])])
    for planned, cohorts, seeds in ((st.e2_items(), st.COHORTS, range(5, 10)),
                                    (st.e3_items(), env.BANK_COHORTS, range(10, 15))):
        assert len(planned) == len(set(planned))
        for cohort in cohorts:
            for seed in seeds:
                for arm in ("seq", "three_v1", "budget_v1"):
                    assert ((cohort, seed), arm) in planned
