"""SeqEngine on the frozen package's ToyBackend through the V8 runner (CPU software checks, not measurements)."""

import copy
import json

import numpy as np
import pytest

import toyrun
from switching import matrix as mx, snapshots
from v10lib import rule, tasks
from v10lib.engine import read_checks

REAL_STATISTICS = rule.check_statistics


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = toyrun.setup(tmp_path_factory.mktemp("toy"))
    e["alignment"] = toyrun.plain(e, "on_continued")
    assert toyrun.run(e, e["alignment"]) == "completed_horizon"
    return e


def trajectory(env, task, start=0):
    return [(u["completed_updates"], u["selector"], u["train_ids"], u["metrics"]) for u in toyrun.updates(env, task)
            if u["completed_updates"] > start]


def same_backend(a, b):
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert json.dumps(a[k], sort_keys=True, default=str) == json.dumps(b[k], sort_keys=True, default=str), k


def forced(monkeypatch, values):
    """Replace D of successive checks by `values` (the raw values stay real)."""
    real, it = REAL_STATISTICS, iter(values)

    def fake(*args, **kw):
        out = real(*args, **kw)
        out["D"] = next(it)
        return out
    monkeypatch.setattr(rule, "check_statistics", fake)


def checks(env, task):
    return read_checks(env["root"] / "runs" / task["run_id"])


def test_run_identity_carries_the_rule_file(env):
    t = toyrun.seq(env)
    _, sha = rule.load_rule()
    assert t["method"]["v10"]["rule_sha256"] == sha and t["method_id"] == "seq" and ".seq." in t["run_id"]
    other = tasks.arm_block("seq", rule.load_rule()[0], "0" * 64)
    assert mx.method_hash({**t["method"], "v10": other}) != t["method_hash"] if "method_hash" in t else True
    assert t["config_hash"] != env["alignment"]["config_hash"]


def test_never_firing_rule_is_continued_alignment_bit_for_bit(env, monkeypatch):
    forced(monkeypatch, [1.0] * 10)
    t = toyrun.seq(env, role="never")
    assert toyrun.run(env, t) == "completed_horizon"
    assert trajectory(env, t) == trajectory(env, env["alignment"])
    same_backend(toyrun.final_state(env, t)["backend"], toyrun.final_state(env, env["alignment"])["backend"])
    rows = checks(env, t)
    assert [r["update"] for r in rows] == list(range(25, 275, 25))
    assert all(r["decision"] == "continue" and len(r["candidate_ids"]) == 40 for r in rows)
    manifest = json.loads((env["root"] / "runs" / t["run_id"] / "manifest.json").read_text())
    assert manifest["task"]["method"]["v10"]["rule_sha256"] == rule.load_rule()[1]


def test_real_statistic_run_matches_alignment_until_it_switches(env):
    t = toyrun.seq(env, role="real")
    assert toyrun.run(env, t) == "completed_horizon"
    rows = checks(env, t)
    switch = next((r["update"] for r in rows if r["decision"] == "switch"), None)
    upto = switch if switch is not None else 275
    assert trajectory(env, t)[:upto - 25] == trajectory(env, env["alignment"])[:upto - 25]
    for r in rows:
        assert r["a"] == pytest.approx([x + y for x, y in zip(r["a_a"], r["a_b"])], rel=1e-9, abs=1e-12)
        assert sorted(r["q_rank"]) == list(range(40)) and len(r["alignment_selected"]) == len(r["cached_selected"]) == 4
        # q is Cached's key -|p0 - 1/2| of the initial cache; Cached's own order never contradicts it
        assert r["q"] == pytest.approx([-abs(p - 0.5) for p in r["cached_rate_initial"]], abs=0)
        key = dict(zip(r["candidate_ids"], r["q"]))
        rest = [key[i] for i in r["candidate_ids"] if i not in r["cached_selected"]]
        assert min(key[i] for i in r["cached_selected"]) >= max(rest)
        # the Alignment batch of the record is the one the unchanged engine chose from the cosine scores
        assert set(r["alignment_selected"]) <= set(r["candidate_ids"])
        again = rule.check_statistics(r["m"], r["s"], r["a_a"], r["a_b"], r["q"], 4, q_rank=r["q_rank"])
        # the four cells are half means: their mean is the full inner product, cell by cell
        mbar = [sum(r["m"][c][j] for c in rule.CELLS) / 4 for j in range(40)]
        assert mbar == pytest.approx(r["a"], rel=1e-9, abs=1e-12) and len(r["validation_half_norms"]) == 2
        assert again["D"] == r["D"] and again["top_k"] == r["top_k"]
        assert r["selection_gpu_seconds"] is not None and r["validation_norm"] > 0
    # offline replay of the file reproduces the run's decisions
    t_switch, _ = rule.replay([(r["update"], r["D"]) for r in rows])
    assert t_switch == switch


def test_switch_equals_the_bank_branch_at_that_update(env, monkeypatch):
    forced(monkeypatch, [-1.0, -1.0] + [9.0] * 8)        # fires at the second check: update 50
    t = toyrun.seq(env, role="sw")
    assert toyrun.run(env, t) == "completed_horizon"
    rows = checks(env, t)
    assert [(r["update"], r["decision"]) for r in rows] == [(25, "continue"), (50, "switch")]
    snap = mx.parent_from_snapshot(env["root"], env["alignment"]["run_id"], 50)
    branch = toyrun.plain(env, "bank_sr_t050", parent=snap)
    assert toyrun.run(env, branch) == "completed_horizon"
    assert trajectory(env, t)[:25] == trajectory(env, env["alignment"])[:25]
    got, want = trajectory(env, t, 50), trajectory(env, branch, 50)
    assert [(u, ids, m) for u, _, ids, m in got] == [(u, ids, m) for u, _, ids, m in want]
    assert {s for _, s, _, _ in got} == {"sr"}
    same_backend(toyrun.final_state(env, t)["backend"], toyrun.final_state(env, branch)["backend"])
    state = toyrun.final_state(env, t)
    assert state["v8"]["transition_update"] == 50 and state["switched_at"] == 50
    assert state["v8"]["decisions"][-1]["reason"] == "v10_self_normalized_sum"
    # the scoring pass at the switch update is paid: selection events at 25 and 50 only
    from switching.runner import run_events
    sel = sorted({e["completed_update"] for e in run_events(env["root"] / "runs" / t["run_id"])
                  if e.get("source_phase") == "selection"})
    assert sel == [25, 50]


def test_resume_keeps_the_history_and_the_decisions(env, monkeypatch):
    seq_values = [0.5, -0.2, -0.1, 0.3, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0]
    forced(monkeypatch, seq_values)
    whole = toyrun.seq(env, role="whole")
    assert toyrun.run(env, whole) == "completed_horizon"
    expect = [(r["update"], r["D"], r["S"], r["V"], r["decision"]) for r in checks(env, whole)]
    assert expect[-1][4] == "switch"
    switch = expect[-1][0]
    forced(monkeypatch, seq_values)
    cut = toyrun.seq(env, role="cut")
    assert toyrun.run(env, cut, stop_after=60) == "interrupted"
    state = snapshots.load(env["root"] / "runs" / cut["run_id"] / "latest.pt")["engine"]
    assert [r["update"] for r in state["v10"]["checks"]] == [25, 50] and len(state["v10"]["forward"]) == 2
    assert toyrun.run(env, cut, stop_after=switch + 7) == "interrupted"
    assert toyrun.run(env, cut) == "completed_horizon"
    assert [(r["update"], r["D"], r["S"], r["V"], r["decision"]) for r in checks(env, cut)] == expect
    assert trajectory(env, cut) == trajectory(env, whole)
    same_backend(toyrun.final_state(env, cut)["backend"], toyrun.final_state(env, whole)["backend"])
    a, b = toyrun.final_state(env, cut)["v10"], toyrun.final_state(env, whole)["v10"]
    strip = lambda rows: [{k: v for k, v in r.items() if "seconds" not in k and k not in ("half_split", "budget_lambda", "D_budget_aware", "kappa")} for r in rows]  # noqa: E731
    assert strip(a["checks"]) == strip(b["checks"]) and a["forward"] == b["forward"]


def test_scoring_pass_alone_equals_the_refresh_of_a_run(env):
    """Stage e1 scores saved states with seq_pass(): same values as the check a run makes at that state."""
    from v10lib import hooks
    t = toyrun.seq(env, role="real")           # completed above
    rows = {r["update"]: r for r in checks(env, t)}
    ctx = env["ctx"]
    hooks.install_ctx(ctx, env["root"], t)
    for update in (50, 125):
        if update not in rows:
            continue
        snap = mx.parent_from_snapshot(env["root"], env["alignment"]["run_id"], update)
        payload = snapshots.load(snap["path"], snap["sha256"])
        method = {**t["method"], "v10": {**t["method"]["v10"], "decide": False}}
        engine = ctx.engine_class(ctx.backend, ctx.data["candidate_ids"], ctx.data["ranking_validation_ids"],
                                  ctx.data["cached_rewards"], method=method, config=ctx.config)
        engine.load_state_dict(payload["engine"], fork_arm="on_policy")
        before = copy.deepcopy(engine.backend.state_dict())
        rec = engine.seq_pass()
        same_backend(before, engine.backend.state_dict())       # scoring does not move the model
        want = rows[update]
        for key in ("candidate_ids", "m", "s", "a_a", "a_b", "a", "q", "alignment_selected", "cached_selected", "D", "top_k",
                    "validation_norm"):
            assert rec[key] == want[key], key
        assert rec["cosine"] == want["cosine"]


def test_alignment_baseline_records_without_changing_the_run(env):
    """Llama / Gemma Alignment baselines: the plain on_continued task, statistic recorded, trajectory unchanged."""
    from v10lib import hooks
    cfg = {**env["cfg"], "cohort_id": "gemma_toy"}
    task = mx.train_task(cfg, role="t", seed=env["seed"], method_id="on_continued", parent=env["prefix"],
                         horizon=env["H"], stage="test")
    assert hooks.implicit(task) and hooks.wanted(task) and "v10" not in task["method"]
    assert not hooks.wanted(env["alignment"])
    assert toyrun.run(env, task) == "completed_horizon"
    assert trajectory(env, task) == trajectory(env, env["alignment"])
    rows = checks(env, task)
    assert [r["update"] for r in rows] == list(range(25, 275, 25))
    assert {r["decision"] for r in rows} == {"record_only"} and rows[0]["arm"] == "alignment"


def test_alignment_baseline_resumes_after_a_rule_file_change(env, monkeypatch):
    """12-25: a record-only run saved under the previous rule file could not be resumed at all. Its records keep the
    rule they were made with, the trajectory is that of an uninterrupted run."""
    cfg = {**env["cfg"], "cohort_id": "gemma_toy"}
    task = mx.train_task(cfg, role="t2", seed=env["seed"], method_id="on_continued", parent=env["prefix"],
                         horizon=env["H"], stage="test")
    real = rule.load_rule
    monkeypatch.setattr(rule, "load_rule", lambda path=None: (real(path)[0], "0" * 64))
    assert toyrun.run(env, task, stop_after=110) == "interrupted"
    monkeypatch.setattr(rule, "load_rule", real)
    assert toyrun.run(env, task) == "completed_horizon"
    assert trajectory(env, task) == trajectory(env, env["alignment"])
    rows = checks(env, task)
    assert [r["update"] for r in rows] == list(range(25, 275, 25))
    assert [r["rule_sha256"] == "0" * 64 for r in rows] == [True] * 4 + [False] * 6


def test_two_way_arm_probes_returns_and_resumes(env, monkeypatch):
    #        25    50(sw)  probe100 probe150(return)  175   200   225(sw)
    values = [-1.0, -1.0, 2.0, 3.0, -4.0, -4.0, -4.0, 5.0, 5.0, 5.0]
    forced(monkeypatch, values)
    t = toyrun.seq(env, arm="seq2", role="two")
    assert toyrun.run(env, t) == "completed_horizon"
    rows = checks(env, t)
    got = [(r["update"], r["kind"], r["decision"]) for r in rows]
    assert got[:4] == [(25, "forward", "continue"), (50, "forward", "switch"), (100, "probe", "stay_cached"),
                       (150, "probe", "return")]
    assert got[4:7] == [(175, "forward", "continue"), (200, "forward", "continue"), (225, "forward", "switch")]
    sel = {u["completed_updates"]: u["selector"] for u in toyrun.updates(env, t)}
    assert sel[50] == "on_policy" and sel[51] == "sr" and sel[150] == "sr" and sel[151] == "on_policy"
    assert sel[225] == "on_policy" and sel[226] == "sr"
    state = toyrun.final_state(env, t)
    assert state["v10"]["extra"]["returns"] == [150] and state["v10"]["extra"]["switches"] == [50, 225]
    # every probe is one paid selection phase; the return update is not scored twice
    from switching.runner import run_events
    ev = [e for e in run_events(env["root"] / "runs" / t["run_id"]) if e.get("source_phase") == "selection"
          and e.get("attribution") != "exclusive_stage"]
    by = {}
    for e in ev:
        by.setdefault(e["completed_update"], []).append(e["gpu_seconds"])
    assert sorted(by) == [25, 50, 100, 150, 175, 200, 225, 275 - 0][:7] + ([275] if 275 in by else [])
    # resume across the switch, a probe and the return gives the same run
    forced(monkeypatch, values)
    cut = toyrun.seq(env, arm="seq2", role="two_cut")
    for stop in (60, 120, 160):
        assert toyrun.run(env, cut, stop_after=stop) == "interrupted"
    assert toyrun.run(env, cut) == "completed_horizon"
    assert [(r["update"], r["kind"], r["decision"], r["D"]) for r in checks(env, cut)] == \
        [(r["update"], r["kind"], r["decision"], r["D"]) for r in rows]
    assert trajectory(env, cut) == trajectory(env, t)


def refresh_rule(tmp_path, threshold):
    r, _ = rule.load_rule()
    r = {**r, "refresh": {**r["refresh"], "threshold": threshold}}
    path = tmp_path / f"rule-{threshold}.json"
    path.write_text(json.dumps(r))
    return path


@pytest.mark.parametrize("threshold,rebuilt", [(1e-6, True), (0.999, False)])
def test_refresh_arm_rebuilds_the_cache_once_when_the_trigger_fires(env, monkeypatch, tmp_path, threshold, rebuilt):
    path = refresh_rule(tmp_path, threshold)
    monkeypatch.setattr(rule, "RULE_PATH", path)
    forced(monkeypatch, [-1.0, -1.0] + [0.0] * 8)
    t = toyrun.seq(env, arm="seq_refresh", role=f"rf{int(rebuilt)}")
    assert toyrun.run(env, t, stop_after=80) == "interrupted"
    assert toyrun.run(env, t) == "completed_horizon"
    state = toyrun.final_state(env, t)
    drift = state["v10"]["extra"]["drift"]
    assert drift[0]["update"] == 75 and drift[0]["updates"] == 25
    committed = [r for r in state["v8"]["cache_log"] if r["event"] == "committed"]
    from switching.runner import run_events
    cost = [e for e in run_events(env["root"] / "runs" / t["run_id"]) if e.get("component") == "cache_refresh"]
    if rebuilt:
        assert state["v10"]["extra"]["refreshed_at"] == 75 and len(drift) == 1 and drift[0]["committed"]
        assert [r["completed_update"] for r in committed] == [75] and len(cost) >= 1
        assert state["v8"]["cache_state"]["version"] == "refresh@75"
    else:
        assert state["v10"]["extra"]["refreshed_at"] is None and not committed and not cost
        assert [d["update"] for d in drift] == list(range(75, 275, 25))
        # without a rebuild the run is the plain seq run
        forced(monkeypatch, [-1.0, -1.0] + [0.0] * 8)
        plain = toyrun.seq(env, role="rf_plain")
        assert toyrun.run(env, plain) == "completed_horizon"
        assert trajectory(env, t) == trajectory(env, plain)


def test_report_cost_is_the_v9_incremental_scope(env, monkeypatch):
    """report.run_cost total = v9lib.costs.run_cost (selection, subset preparation, training, cache rebuild) of the
    run wherever it lies (V9 or V8 root), the scope of the X1 cost table."""
    from v10lib import report
    from v9lib import costs
    t = toyrun.seq(env, role="real")
    if not (env["root"] / "runs" / t["run_id"] / "manifest.json").is_file() or \
            json.loads((env["root"] / "runs" / t["run_id"] / "manifest.json").read_text())["status"] != "completed_horizon":
        assert toyrun.run(env, t) == "completed_horizon"
    monkeypatch.setattr(report, "run_root", lambda cohort, run_id: env["root"])
    got = report.run_cost("smoke_toy", t["run_id"])
    assert got is not None and got["total"] == costs.run_cost(env["root"], t["run_id"], lo=25)
    if got["total"] is not None:
        assert got["total"] >= got["selection"] + got["training"] - 1e-9


@pytest.mark.parametrize("arm,at", [("three_v1", 100), ("budget_v1", 50)])
def test_online_controls(env, monkeypatch, arm, at):
    forced(monkeypatch, [0., -1., -1., -1.] if arm == "three_v1" else [1., 1.])
    monkeypatch.setattr(rule, "budget_lambda", lambda *args: 2.)
    t = toyrun.seq(env, arm=arm, role="controls")
    assert toyrun.run(env, t) == "completed_horizon"
    rows = checks(env, t)
    assert [r["update"] for r in rows] == list(range(25, at+1, 25))
    assert rows[-1]["decision"] == "switch"
    if arm == "budget_v1":
        assert all(r["D"] == 1 and r["D_budget_aware"] == -1 for r in rows)
        assert rows[-1]["S"] == -2
    assert toyrun.final_state(env, t)["v8"]["transition_update"] == at
    assert {s for _, s, _, _ in trajectory(env, t, at)} == {"sr"}
    from v10lib import report
    rid = t["run_id"]
    monkeypatch.setattr(report, "run_root", lambda *args: env["root"])
    assert set(report.cost_grid("test", rid)) == set(range(50, 276, 25))
    assert set(report.block_rewards(env["root"], rid, 25, 275)) == set(range(25, 276, 25))
    assert set(range(50, 276, 25)) <= set(mx.snapshot_index(env["root"], rid))
