"""2026-12-16 audit: one test per defect (v9/AUDIT-2026-12-16.md) and the revision stages x25-x28.

B1  MATH-500 is the training pool of the MATH cohorts: the suite is empty and the task divided by zero.
B2  a measurement killed inside a chunk could never finish (the part-written chunk counted as done).
B3  confidence intervals from a 3-decimal t table when scipy is missing.
"""

import json
import math
from types import SimpleNamespace

import pytest

from v9lib import bench, collect, common, env, revision, stages
from v9lib.common import item


def _math500_questions():
    return [r["problem"] for r in bench.raw_rows("math500")[0]]


# ------------------------------------------------------------------ B1
def test_math500_suite_is_empty_for_a_cohort_trained_on_math500(tmp_path):
    qs = _math500_questions()
    s = bench.build_suite("math500", verifier=lambda rec, resp: 1.0, bundle_questions=qs)
    assert s["n_questions"] == 0 and s["dropped"] == {"in_training_bundle": 500}
    load = lambda path: {"records": {str(k): {"question": q} for k, q in enumerate(qs)}}  # noqa: E731
    assert bench.questions_outside_bundles("math500", ["b.json"], load=load) == 0
    assert bench.questions_outside_bundles("aime24", ["b.json"], load=load) == 30
    assert "not applicable" in bench.not_applicable(tmp_path, "math500", ["b.json"], load=load)
    assert bench.not_applicable(tmp_path, "aime24", ["b.json"], load=load) is None
    # the suite file a failed task left behind says the same without reading a bundle
    p = bench.suite_path(tmp_path, "math500")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(s))
    assert "not applicable" in bench.not_applicable(tmp_path, "math500")


def test_empty_suite_is_not_a_division_by_zero(tmp_path):
    s = bench.build_suite("math500", verifier=lambda rec, resp: 1.0, bundle_questions=_math500_questions())
    p = bench.suite_path(tmp_path, "math500")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(s))
    ctx = SimpleNamespace(out_root=tmp_path, primary=lambda fn: fn(), broadcast=lambda v: v)
    task = {"suite": "math500", "snapshot_sha256": "a" * 64, "bench_spec_hash": "b" * 64, "responses": 4}
    r = bench.execute_bench(task, ctx)
    assert r["status"] == "not_applicable" and not bench.result_path(tmp_path, task).exists()


def test_mathrest_is_500_test_problems_outside_math500():
    rows, manifest = bench.raw_rows("mathrest")
    from srgc_rebuttal.build_inputs import normalized
    banned = {normalized(q) for q in _math500_questions()}
    assert len(rows) == 500 == manifest["rows"] and manifest["selection"]["counts"]["in_math500"] == 500
    assert not banned & {normalized(r["problem"]) for r in rows}
    assert len({normalized(r["problem"]) for r in rows}) == 500 and all(r["answer"] for r in rows)
    s = bench.build_suite("mathrest", verifier=lambda rec, resp: 1.0, bundle_questions=_math500_questions())
    assert s["n_questions"] == 500 and s["dropped"] == {} and s["responses"] == 4
    assert "mathrest" not in bench.KIND_SUITES["math"]      # the X12 task list is unchanged
    assert bench.X25_SUITES == {"math": ("mathrest",), "code": ()}


def _bench_world(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    qs = _math500_questions()
    for cohort in ("olmo_math", "llama_math", "olmo_mbpp"):
        d = tmp_path / "v9" / cohort
        d.mkdir(parents=True)
        (d / "locator.json").write_text(json.dumps({"seeds": {"5": {"input_bundle": f"/bundles/{cohort}.json"}}}))
    monkeypatch.setattr(common, "bundle", lambda path: {"records": {
        str(k): {"question": q} for k, q in enumerate(qs if "math" in path else ["write a function"])}})
    bench._FREE.clear()

    def x1():
        out = []
        for cohort in ("olmo_math", "llama_math", "olmo_mbpp"):
            snap = {"root": "r", "run_id": f"{cohort}.v9_x1.s5.uniform_early.abcdef1234", "update": 275, "path": "p",
                    "sha256": "c" * 64, "training_seed": 5}
            out.append(item("x1", cohort, "s5.random.eval", "done", value=0.4, seed=5, arm="random", snapshot=snap))
        return out
    monkeypatch.setitem(stages.PLANNERS, "x1", x1)
    monkeypatch.setitem(stages.PLANNERS, "x11", lambda: [])


def test_x12_plans_no_task_for_an_empty_suite_and_keeps_the_other_task_ids(tmp_path, monkeypatch):
    _bench_world(tmp_path, monkeypatch)
    its = {(i["cohort"], i["suite"]): i for i in stages.x12_items()}
    for cohort in ("olmo_math", "llama_math"):
        na = its[(cohort, "math500")]
        assert na["state"] == "done" and na["not_applicable"] and na["task"] is None and na["value"] is None
        for suite in ("aime24", "aime25", "amc23"):
            t = its[(cohort, suite)]
            v = "" if cohort == "olmo_math" else ".v2"       # chat cohorts: measured again (test_fixes_20261225.py)
            assert t["state"] == "ready" and t["task"]["task_id"] == f"x12.{suite}.cccccccccccc.abcdef{v}"
    assert its[("olmo_mbpp", "humaneval")]["task"]["task_id"] == "x12.humaneval.cccccccccccc.abcdef"
    assert all(i["stage"] == "x12" for i in its.values())
    # the table says so instead of a pending cell
    res, tex = collect.x12_tables(list(its.values()))
    assert res["olmo_math"]["math500"]["status"] == "not_applicable" and "not applicable" in tex
    assert "\\pending{X12}" in tex      # the other suites are still pending


def test_x25_measures_the_paper_math_cohorts_on_the_disjoint_suite(tmp_path, monkeypatch):
    _bench_world(tmp_path, monkeypatch)
    its = stages.x25_items()
    assert [(i["cohort"], i["suite"], i["state"]) for i in its] == [("olmo_math", "mathrest", "ready")]
    t = its[0]["task"]
    assert t["task_id"] == "x25.mathrest.cccccccccccc.abcdef" and t["responses"] == 4 and t["kind"] == "bench"
    assert t["bench_spec"]["source"]["revision"] == bench.SUITES["mathrest"]["revision"]
    res, tex = revision.x25_tables([dict(its[0], state="done", value=0.5)])
    assert res["olmo_math"]["mathrest"]["per_seed"]["random"][5] == 0.5 and "\\pending{X25}" in tex


# ------------------------------------------------------------------ B2
def test_measurement_killed_inside_a_chunk_finishes_on_the_next_attempt(tmp_path):
    from switching.common import read_json, read_jsonl
    from test_measure import _task, _toy
    from v9lib.measure import CHUNK, execute_measure
    ctx, data, sha, beta = _toy(tmp_path)
    execute_measure(_task(tmp_path / "snap.pt", sha, 30, "x5/full"), ctx, beta=beta)
    full = read_jsonl(tmp_path / "x5/full/rows.jsonl")
    part = tmp_path / "x5/part"
    part.mkdir(parents=True)
    (part / "validation_vector.json").write_text((tmp_path / "x5/full/validation_vector.json").read_text())
    kept = [r for r in full if r["chunk"] < 3] + [r for r in full if r["chunk"] == 3][:CHUNK // 2]
    (part / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    r = execute_measure(_task(tmp_path / "snap.pt", sha, 30, "x5/part"), ctx, beta=beta)
    assert r["status"] == "measured"
    rows = read_jsonl(part / "rows.jsonl")
    assert len(rows) == len(full) == 400 and {x["prompt_id"] for x in rows} == set(data["candidate_ids"])
    assert rows[:len(kept)] == kept                       # rows written before the kill are kept as they were
    assert {x["prompt_id"]: x for x in rows} == {x["prompt_id"]: x for x in full}
    assert read_json(part / "summary.json")["n_prompts"] == 400


# ------------------------------------------------------------------ B3
def test_exact_t_interval_fields():
    assert collect.t_quantile_exact(4) == pytest.approx(2.7764451052, abs=1e-8)
    assert collect.t_quantile_exact(9) == pytest.approx(2.2621571628, abs=1e-8)
    assert collect.t_quantile_exact(11) == pytest.approx(2.2009851601, abs=1e-8)   # not in the V8 table
    a = {5: 0.40, 6: 0.42, 7: 0.39, 8: 0.45, 9: 0.41}
    b = {5: 0.38, 6: 0.43, 7: 0.36, 8: 0.41, 9: 0.40}
    r = collect.contrast(a, b, [5, 6, 7, 8, 9], "t")
    d = [100 * (a[s] - b[s]) for s in a]
    m = sum(d) / 5
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / 4)
    assert r["ci_low_exact"] == pytest.approx(m - 2.7764451052 * sd / math.sqrt(5), abs=1e-7)
    assert r["ci_high_exact"] == pytest.approx(m + 2.7764451052 * sd / math.sqrt(5), abs=1e-7)
    assert 0 < r["p_two_sided_exact"] < 1 and abs(r["ci_low"] - r["ci_low_exact"]) < 0.01
    assert collect.contrast(a, {5: 0.1}, [5, 6, 7, 8, 9], "t")["ci_low_exact"] is None


# ------------------------------------------------------------------ revision stages
def test_revision_stages_come_after_every_earlier_stage():
    from v9lib import status_view
    k = env.STAGES.index("x24")
    assert env.STAGES[k + 1:] == ("x25", "x26", "x27", "x28", *env.V11_STAGES, "collect")
    assert env.STAGES[:7] == ("freeze-tau", "x1", "e1", "e2", "e3", "e5", "e4")   # switch-v10, right after x1
    for s in env.REVISION_STAGES:
        assert s in stages.PLANNERS and s in status_view.STAGE_TITLES and status_view.STAGE_TITLES[s].isascii()


def test_x10_endpoint_defaults_are_the_x10_stage():
    import inspect
    sig = inspect.signature(stages._x10_endpoint)
    assert sig.parameters["stage"].default == "x10" and sig.parameters["role"].default == "v9_x10"


def test_x27_runs_start_at_the_initial_model_and_branch_at_tau(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    (tmp_path / "v9" / "olmo_math").mkdir(parents=True)
    (tmp_path / "v9" / "olmo_math" / "locator.json").write_text(json.dumps({"seeds": {}}))
    runs = revision.x27_runs("olmo_math", 50, 5)
    assert runs["sr0"]["parent"]["kind"] == "initial" and runs["sr0"]["horizon"] == 275
    assert runs["sr0"]["method"]["initial_selector"] == "sr" and runs["sr0"]["role"] == "v9_x27"
    assert runs["random0"]["horizon"] == 50 and 50 in runs["random0"]["retain_updates"]
    assert runs["random0"]["method"]["initial_selector"] == "uniform"
    assert runs["random0_then_sr"] is None and runs["sr0_then_alignment"] is None   # no snapshot at tau yet
    assert all(u in runs["sr0"]["retain_updates"] for u in range(25, 276, 25))


def test_cache_budget_is_written_once(tmp_path, monkeypatch):
    from v9lib import costs
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    d = tmp_path / "v8" / "olmo_math" / "frozen"
    d.mkdir(parents=True)
    (d / "budget.json").write_text(json.dumps({"value": 1000.0}))
    cache = {"value": 100.0}
    monkeypatch.setattr(costs, "receipts", lambda cohort, seed: (None, cache["value"], {"status": "complete"}))
    rec = revision.x26_cache_budget("olmo_math")
    assert rec["seeds"]["5"] == {"cache_gpu_seconds": 100.0, "budget_gpu_seconds": 900.0}
    cache["value"] = 300.0                      # a later change of the receipts does not move the frozen budget
    assert revision.x26_cache_budget("olmo_math")["seeds"]["7"]["budget_gpu_seconds"] == 900.0
    (tmp_path / "v9" / "olmo_math" / "frozen" / "x26_cache_budget.json").unlink()
    monkeypatch.setattr(costs, "receipts", lambda cohort, seed: (None, None, {"status": "no cost-summary.json"}))
    with pytest.raises(common.Blocked, match="receipt missing"):
        revision.x26_cache_budget("olmo_math")
    assert not (tmp_path / "v9" / "olmo_math" / "frozen" / "x26_cache_budget.json").exists()


def test_holm_family_and_heldout_rows_keep_unmeasured_apart(tmp_path, monkeypatch):
    seeds = [5, 6, 7, 8, 9]
    a = {s: 0.40 + 0.01 * (s % 3) for s in seeds}
    con = {"x": collect.contrast(a, {s: v - 0.03 - 0.001 * s for s, v in a.items()}, seeds, "x"),
           "y": collect.contrast(a, {s: v - 0.001 * (s - 7) for s, v in a.items()}, seeds, "y"),
           "z": collect.contrast(a, {5: 0.1}, seeds, "z")}
    fam = revision._family(con)
    assert fam["measured"] == ["x", "y"] and not fam["complete"]
    assert con["x"]["p_t_holm"] == pytest.approx(min(1.0, 3 * con["x"]["p_t"]))   # z counts as p = 1
    assert revision._p(con["x"]) == f"{con['x']['p_t']:.3f} ({3 * con['x']['p_t']:.3f})"
    assert con["y"]["p_t_holm"] >= con["y"]["p_t"] and "p_t_holm" not in con["z"]
    rows = revision.heldout_rows({
        "x28": [item("x28", "olmo_math", "s5.mopps.eval", "done", value=0.4, seed=5, arm="mopps"),
                item("x28", "olmo_math", "s5.mopps.u050.eval", "ready", seed=5, arm="mopps", update=50, curve=True),
                item("x28", "olmo_math", "s5.mopps.train", "done", seed=5, arm="mopps")],
        "x25": [item("x25", "olmo_math", "s5.random.mathrest", "done", value=0.3, seed=5, arm="random")]})
    assert [(r["update"], r["status"], r["reward_fraction"]) for r in rows] == [(275, "measured", 0.4),
                                                                                (50, "unmeasured", None)]
    assert all(r["measure"].startswith("heldout_") for r in rows)


torch = pytest.importorskip("torch")
pytest.importorskip("peft")


@pytest.mark.parametrize("mid,key", [("dynreuse_early", "rollout_reuse"), ("mopps_early", "posterior_sampling")])
def test_real_backend_trains_on_the_rollouts_read_before_the_update(mid, key):
    """TorchBackend (tiny OLMo-3 + LoRA, CPU): the rewards read with the training seed before the optimizer step
    are the rewards of the rollouts train() draws, at every update while the weights change."""
    from switching import backends, coderepo
    from switching.engine import make_engine_class
    from switching.methods import method
    srgc = coderepo.srgc()
    records, data = backends.tiny_problem(n_candidates=40, n_val=4, n_eval=2)
    backend = backends.tiny_backend(records)
    cfg = srgc.Config(seed=5, scoring_prompts=8, training_prompts=2, responses=8, candidate_group_size=4,
                      projection_dim=16, selection_interval=5, check_interval=5, first_check=5)
    cache = backends.initial_cache(backend, data["candidate_ids"], responses=8, seed=5, srgc=srgc)
    e = make_engine_class(srgc)(backend, data["candidate_ids"], data["ranking_validation_ids"], cache,
                                method=method(mid), config=cfg)
    hist = [e.update() for _ in range(6)]
    assert all(r[key]["same_rollouts"] for r in hist)
    assert all(r[key]["trained_batch_mean"] == pytest.approx(r["metrics"]["sample_reward"]) for r in hist)
    if mid == "mopps_early":
        assert sum(a + b - 2 for a, b in e.posterior.values()) == 6 * 2 * 8


def test_suite_counts_are_reported_and_an_empty_suite_names_its_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    root = tmp_path / "v9" / "olmo_math"
    for suite, n, dropped in (("aime24", 29, {"gold_self_check_failed": 1}), ("amc23", 0, {"gold_self_check_failed": 40})):
        p = bench.suite_path(root, suite)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"n_questions": n, "dropped": dropped}))
    assert bench.suite_counts(root, "aime24") == {"kept": 29, "dropped": {"gold_self_check_failed": 1}}
    assert bench.suite_counts(root, "aime25") is None and bench.not_applicable(root, "aime24") is None
    assert "gold_self_check_failed" in bench.not_applicable(root, "amc23")
    out = {"olmo_math": {"aime24": {}, "aime25": {}}}
    lines = collect.suite_count_lines(out, ["olmo_math"])
    assert lines[0] == "% questions olmo_math aime24: kept 29; dropped: gold_self_check_failed 1"
    assert out["olmo_math"]["aime24"]["suite_counts"]["kept"] == 29 and "suite_counts" not in out["olmo_math"]["aime25"]


def test_training_rewards_are_exported_per_run_every_25_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    rdir = tmp_path / "v9" / "olmo_math" / "runs" / "runA"
    rdir.mkdir(parents=True)
    (rdir / "manifest.json").write_text(json.dumps({"run_id": "runA", "task": {
        "method_id": "mopps_early", "parent": {"completed_update": 25}}}))
    (rdir / "training_stats.jsonl").write_text("".join(json.dumps(
        {"completed_update": u, "reward_sum": 16.0 if u <= 50 else 8.0, "valid_response_count": 32}) + "\n"
        for u in range(26, 71)))
    (tmp_path / "v9" / "olmo_math" / "runs" / "runB").mkdir()
    (tmp_path / "v9" / "olmo_math" / "runs" / "runB" / "manifest.json").write_text(json.dumps(
        {"run_id": "runB", "task": {"method_id": "dynreuse_early", "parent": {"completed_update": 25}}}))
    its = {"x28": [item("x28", "olmo_math", "s5.mopps.train", "done", seed=5, arm="mopps", run_id="runA"),
                   item("x28", "olmo_math", "s5.mopps.eval", "done", value=0.4, seed=5, arm="mopps", run_id="runA"),
                   item("x28", "olmo_math", "s5.dapo_reuse.train", "ready", seed=5, arm="dapo_reuse", run_id="runB")]}
    rows = revision.training_curve_rows(its)
    a = [r for r in rows if r["run_id"] == "runA"]
    assert [(r["update"], r["window_mean"], r["window_updates_recorded"], r["status"]) for r in a] == [
        (50, 0.5, 25, "measured"), (75, 0.25, 20, "measured")]
    assert a[1]["reward_at_update"] is None and a[0]["reward_at_update"] == 0.5
    rdir = tmp_path / "v9" / "olmo_math" / "runs" / "runC"       # a run no item names (a budget extension)
    rdir.mkdir()
    (rdir / "manifest.json").write_text(json.dumps({"run_id": "runC", "training_seed": 7, "task": {
        "method_id": "bank_sr_t050", "stage": "x2-extension", "parent": {"completed_update": 275}}}))
    (rdir / "training_stats.jsonl").write_text("".join(json.dumps(
        {"completed_update": u, "reward_sum": 8.0, "valid_response_count": 32}) + "\n" for u in range(276, 290)))
    rows = revision.training_curve_rows(its)
    cc = [r for r in rows if r["run_id"] == "runC"]
    assert [(r["stage"], r["seed"], r["update"], r["window_updates_recorded"]) for r in cc] == [("x2-extension", 7, 300, 14)]
    assert [r for r in rows if r["run_id"] == "runA"] == a
    b = [r for r in rows if r["run_id"] == "runB"]
    assert len(b) == 1 and b[0]["status"] == "unmeasured" and b[0]["update"] is None
    assert all(r["measure"] == "training_batch_reward" and set(r) <= set(revision.TRAIN_FIELDS) | {"run_ids"} for r in rows)
