"""Fixes of 2026-12-25: results of an older v10 rule file are recognised, kept and not used; checks that an Alignment
run did not record itself are scored; the report reads the recorded ones."""
import json
from types import SimpleNamespace

import pytest

from v9lib import env, status_view
from v10lib import engine, report, rule, score, stages as st, tasks

SHA = rule.load_rule()[1]
OLD = "2cbd140da02f2411e72cbf80c77b5eea2e01c2f18dbdd143dc0c779aee66666b"


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))


def setting(cohort, seeds=(5,)):
    from switching import spec
    root = env.v9_root() / cohort
    root.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(cohort=cohort, root=root, H=275, P=25, every=25, seeds=list(seeds),
                           loc={"seeds": {str(s): {"prefix_path": "/p.pt", "prefix_sha256": "a" * 64} for s in seeds}},
                           c=spec.resolve("olmo_math", role="rebuttal_bank"), cl=SimpleNamespace(interval=None),
                           prefix=lambda seed: {"kind": "prefix", "completed_update": 25, "sha256": "a" * 64,
                                                "path": "/p.pt", "run_id": None})


def put_score(s, which, u, sha, d, folder=None):
    p = s.root / (folder or f"v10/e1/s5/{which}-u{u:03d}") / "summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"check": {"D": d}, "rule_sha256": sha}))
    return p


def put_run(s, run_id, sha=None, status="completed_horizon", snapshots=()):
    d = s.root / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    method = {"v10": {"rule_sha256": sha}} if sha else {}
    (d / "manifest.json").write_text(json.dumps({"status": status, "task": {"method": method}}))
    (d / "snapshots.jsonl").write_text("".join(json.dumps({"completed_update": u, "path": f"s{u}.pt", "sha256": f"{u:064d}"})
                                               + "\n" for u in snapshots))
    return d


def test_scores_of_an_older_rule_enter_neither_the_table_nor_the_gate():
    s = setting("olmo_math")
    for u in st.probe_updates(s):
        put_score(s, "cached", u, OLD, 5.0)             # the old values would open the gate
    assert st.score_summary(s, 5, "cached", 75) is None
    assert st.reverse_gate(s)[0] == "wait"
    task = st.score_task(s, 5, "cached", 75, {"path": "/x", "sha256": "b" * 64}, {})
    assert task["out_dir"] == f"v10/e1/s5/cached-u075-r{SHA[:8]}"
    for u in st.probe_updates(s):
        put_score(s, "cached", u, SHA, -1.0, st.score_dir(s, 5, "cached", u, SHA))
    assert st.reverse_gate(s)[0] == "closed"
    assert json.loads((s.root / "v10/e1/s5/cached-u075/summary.json").read_text())["rule_sha256"] == OLD
    rows = st.older_rule_results()
    assert len(rows) == 4 and {r[3] for r in rows} == {OLD}
    assert "4 scored state(s) of an older rule file (2cbd140da02f)" in st.older_rule_lines()[0]


def test_child_does_not_take_an_older_result_as_its_own(tmp_path):
    s = setting("olmo_math")
    put_score(s, "cached", 75, OLD, 5.0)
    ctx = SimpleNamespace(out_root=s.root, primary=lambda fn: fn())
    task = {"out_dir": "v10/e1/s5/cached-u075", "rule_sha256": SHA}
    with pytest.raises(ValueError, match="another v10 rule file"):
        score.execute_score(task, ctx)
    put_score(s, "cached", 75, SHA, 5.0)
    assert score.execute_score(task, ctx)["status"] == "skipped_complete"


def test_run_of_an_older_rule_is_kept_and_the_current_rule_gets_its_own_run():
    s = setting("olmo_math")
    first = st.seq_run(s, 5, "seq", "v10_e2", s.prefix(5))
    assert first["run_id"] == f"olmo_math.v10_e2.s5.seq.{first['config_hash'][:10]}"    # the name used so far
    for status in ("active", "interrupted", "completed_horizon"):                       # its own run: same name
        put_run(s, first["run_id"], SHA, status)
        assert st.seq_run(s, 5, "seq", "v10_e2", s.prefix(5))["run_id"] == first["run_id"]
    put_run(s, first["run_id"], OLD)
    again = st.seq_run(s, 5, "seq", "v10_e2", s.prefix(5))
    assert again["run_id"] == f"{first['run_id']}-r{SHA[:8]}" and again["config_hash"] == first["config_hash"]
    assert [(r[1], r[2]) for r in st.older_rule_results()] == [("run", first["run_id"])]
    put_run(s, "gemma_math.v10_e2.s5.on_continued.0123456789")     # a baseline has no rule: not listed
    assert len(st.older_rule_results()) == 1


def test_a_later_rule_file_names_its_results(monkeypatch):
    monkeypatch.setattr(tasks.rule_mod, "load_rule", lambda path=None: (REAL, "e" * 64))
    s = setting("olmo_math")
    assert st.seq_run(s, 5, "seq", "v10_e2", s.prefix(5))["run_id"].endswith("-reeeeeeee")
    assert st.score_dir(s, 5, "cached", 75, "e" * 64).endswith("cached-u075-reeeeeeee")


REAL = rule.load_rule()[0]


# ------------------------------------------------------------------ e1 of runs that record the statistic
def llama(monkeypatch, status, snapshots, recorded, sha=SHA):
    s = setting("llama_math")
    run_id = "llama_math.v9_x1.s5.on_continued.0123456789"
    d = put_run(s, run_id, status=status, snapshots=snapshots)
    engine.write_checks(d, [{"update": u, "kind": "forward", "rule_sha256": sha, "D": 0.5 * u, "rho_hat": 0.1,
                             "r_c_hat": 0.1, "half_selector": 0.1, "top_k": 0.1, "inner_product": 0.1,
                             "gain_alignment": 0.1, "gain_cached": 0.1, "D_budget_aware": 0.1} for u in recorded])
    monkeypatch.setattr(st, "saved_runs", lambda s, seed: ((s.root, run_id), None, None))
    return s


def alignment(items):
    return {i["update"]: i["state"] for i in items if i.get("which") == "alignment"}


ALL = list(range(50, 300, 25))


def test_updates_missing_from_the_check_file_are_scored(monkeypatch):
    s = llama(monkeypatch, "completed_horizon", ALL, [150, 175, 200, 225, 250])      # resumed at 150 under V10
    assert alignment(st._e1_cohort(s)) == {u: "ready" for u in (25, 50, 75, 100, 125)}


def test_an_empty_check_file_is_not_a_record(monkeypatch):
    s = llama(monkeypatch, "completed_horizon", ALL, [])
    assert sorted(alignment(st._e1_cohort(s))) == list(range(25, 275, 25))


def test_a_running_run_is_left_to_record_what_is_ahead_of_it(monkeypatch):
    s = llama(monkeypatch, "active", [50, 75, 100, 125, 150], [])
    assert sorted(alignment(st._e1_cohort(s))) == [25, 50, 75, 100, 125]       # 150 is being recorded now
    s = llama(monkeypatch, "active", [50, 75], [25, 50, 75])
    assert alignment(st._e1_cohort(s)) == {}


def test_records_of_an_older_rule_are_scored_again(monkeypatch):
    s = llama(monkeypatch, "completed_horizon", ALL, list(range(25, 275, 25)), sha=OLD)
    assert len(alignment(st._e1_cohort(s))) == 10


def test_report_reads_the_checks_the_run_recorded(monkeypatch):
    s = llama(monkeypatch, "completed_horizon", ALL, [150, 175])
    monkeypatch.setattr(st, "Setting", lambda cohort: s)
    monkeypatch.setattr(st, "COHORTS", ("llama_math",))
    lines = []
    rows = report.e1_section(lines, {}, st._e1_cohort(s))
    assert [(r[2], r[3], r[4]) for r in rows] == [("alignment", 150, 75.0), ("alignment", 175, 87.5)]
    assert any("recorded by the Alignment runs themselves: 2" in x for x in lines)


_ = status_view
