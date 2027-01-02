"""switch-v10 section of the one report file: $V9_ROOT/paper/v10_report.txt (+ v10_report.json, v10_checks.csv).

Written by `collect` (v9lib/orchestrate.run_collect), so `bash scripts/run.sh report` carries it in the same text
file as the V9 tables. Plain text only. A number appears only when every value it needs is measured; otherwise the
cell says pending and why. Held-out reward (300 questions x 8 responses) and training-batch reward are separate
tables and are never mixed.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, bank, eval_records, v8c

from . import rule as rule_mod, stages as st
from .engine import read_checks

T975 = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086]
NAMES = {**{c: n for c, n in (("olmo_math", "OLMo-3 MATH"), ("olmo_mbpp", "OLMo-3 MBPP"), ("qwen_math", "Qwen3.5 MATH"),
                              ("qwen_mbpp", "Qwen3.5 MBPP"), ("llama_math", "Llama-3.1 MATH"),
                              ("llama_mbpp", "Llama-3.1 MBPP"), ("gemma_math", "Gemma 4 MATH"),
                              ("gemma_mbpp", "Gemma 4 MBPP"))}}
BASELINES = (("alignment", "Alignment"), ("sr", "Cached"), ("random", "Random"), ("staged", "Fixed switch (tau0)"))
TIE_PP = 1e-9          # +/0/-: exact zero is a tie (rewards are k/2400), as in V8/V9 and the manuscript


def mean(xs):
    return sum(xs) / len(xs)


def paired(a, b, seeds):
    """Paired difference a - b over the seeds both have, in percentage points: mean, 95% paired-t interval, +/0/-."""
    both = [s for s in seeds if a.get(s) is not None and b.get(s) is not None]
    if len(both) < len(seeds) or not both:
        return {"status": f"pending ({len(both)} of {len(seeds)} seeds measured in both arms)", "n": len(both)}
    d = [100 * (a[s] - b[s]) for s in both]
    n, m = len(d), mean(d)
    out = {"status": "measured", "n": n, "mean_pp": m, "plus": sum(x > TIE_PP for x in d),
           "zero": sum(abs(x) <= TIE_PP for x in d), "minus": sum(x < -TIE_PP for x in d), "per_seed_pp": d}
    if n >= 2 and n - 1 < len(T975):
        half = T975[n - 1] * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
        out.update(ci_low_pp=m - half, ci_high_pp=m + half)
    return out


def fmt_pair(p):
    if p["status"] != "measured":
        return p["status"]
    ci = f" [{p['ci_low_pp']:+.2f}, {p['ci_high_pp']:+.2f}]" if "ci_low_pp" in p else ""
    return f"{p['mean_pp']:+.2f} pp{ci}  +/0/-: {p['plus']}/{p['zero']}/{p['minus']}"


def fmt_mean(vals, seeds):
    got = [vals.get(s) for s in seeds]
    if any(v is None for v in got):
        return f"pending ({sum(v is not None for v in got)} of {len(seeds)} seeds)"
    return f"{100 * mean(got):.2f}"


def values(items, cohort):
    """{arm: {seed: held-out reward fraction at the final update}} and {arm: {seed: run id}} from planner items."""
    vals, runs = {}, {}
    for i in items:
        if i["cohort"] != cohort or i.get("arm") is None or i.get("seed") is None or i.get("curve"):
            continue
        if i.get("run_id"):
            runs.setdefault(i["arm"], {})[i["seed"]] = i["run_id"]
        if i["state"] == "done" and i.get("value") is not None:
            vals.setdefault(i["arm"], {})[i["seed"]] = float(i["value"])
    return vals, runs


def curve_values(items, cohort, arm):
    out = {}
    for i in items:
        if i["cohort"] == cohort and i.get("arm") == arm and i.get("curve") and i["state"] == "done":
            out.setdefault(i["update"], {})[i["seed"]] = float(i["value"])
    return out


def safe(fn, default):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - a stage that cannot be planned leaves its cells pending
        return default(exc) if callable(default) else default


def run_root(cohort, run_id):
    """The cohort root that holds the run: V9 root (V9 / V10 training) or V8 root (the V8 bank runs X1 reuses)."""
    for root in (env.v9_root() / cohort, v8c(cohort)):
        if run_id and (Path(root) / "runs" / run_id).is_dir():
            return root
    return None


def run_cost(cohort, run_id, prefix=25):
    """GPU-seconds of one run after the shared prefix. `total` is the V9 incremental cost (v9lib.costs.run_cost:
    selection, subset preparation, training and cache rebuild of the run's family, surviving lineage; None when an
    interval of a required component is unknown), the scope of X1 and of the manuscript's cost table; the
    components are the breakdown. None when the run or its ledger is not there."""
    from switching.ledger import component_totals
    from switching.runner import run_events
    from v9lib import costs
    root = run_root(cohort, run_id)
    if root is None:
        return None
    totals, missing = component_totals(run_events(Path(root) / "runs" / run_id), min_update=prefix)
    if not totals:
        return None
    total = costs.run_cost(root, run_id, lo=prefix)
    sel, train, ref = (totals.get(k, 0.0) for k in ("on_selection", "training", "cache_refresh"))
    return {"selection": sel, "training": train, "cache_refresh": ref, "total": total,
            "unmeasured_events": len(missing)}


def training_seconds_from_ledger(root, run_id, upto):
    """Mean training GPU-seconds per update of a run over its updates before the state of update `upto` (ledger
    events of the surviving lineage; a training event with checkpoint u is update u + 1). None when the run has no
    such event or one of them has no measured value."""
    from switching.runner import run_events
    per = {}
    for e in run_events(Path(root) / "runs" / run_id):
        if e.get("attribution") == "exclusive_stage" or e.get("source_phase") != "training":
            continue
        u, g = e.get("completed_update"), e.get("gpu_seconds")
        if u is None or u >= upto:
            continue
        if g is None:
            return None
        per[u] = per.get(u, 0.0) + float(g)
    return mean(list(per.values())) if per else None


def training_seconds_from_state(path):
    """The same mean from the update records a saved state carries (the prefix checkpoint has no ledger here)."""
    from switching import snapshots
    xs = [r.get("training_gpu_seconds") for r in snapshots.load_engine_state(path).get("history") or []]
    xs = [float(x) for x in xs if isinstance(x, (int, float))]
    return mean(xs) if xs else None


_BUDGET = {}


def budget_value(s, seed, update, summary, c_kn):
    """D - lambda of one e1 check (rule `secondary.budget_aware`), or None. A scoring task loads its state as a
    fork, whose engine holds no update records, so its check carries no kappa; the value is completed here from
    the recorded pass (GPU-seconds, mean_mbar, Cached term) and the mean training GPU-seconds per update of the run
    that produced the state, up to that state: the run's ledger, or the records inside the prefix checkpoint."""
    c = (summary or {}).get("check") or {}
    if c.get("D_budget_aware") is not None:
        return c["D_budget_aware"]
    key = (str(s.root), seed, update)
    if key not in _BUDGET:
        _BUDGET[key] = None
        need = [c.get(k) for k in ("D", "selection_gpu_seconds", "mean_mbar", "gain_cached")]
        if all(isinstance(x, (int, float)) for x in need):
            source = summary.get("source") or {}
            per = None
            root = run_root(s.cohort, source.get("run_id"))
            if root is not None:
                per = safe(lambda: training_seconds_from_ledger(root, source["run_id"], update), None)
            if per is None and update == s.P:
                path = (s.loc.get("seeds") or {}).get(str(seed), {}).get("prefix_path")
                if path:
                    per = safe(lambda: training_seconds_from_state(path), None)
            if per is not None and per > 0:
                lam = rule_mod.budget_lambda(need[1] / per, s.every, need[2], need[3], c_kn)
                _BUDGET[key] = need[0] - lam
    return _BUDGET[key]


def block_rewards(root, run_id, every, upto):
    """Training-batch reward: mean over each block of `every` updates ending at the key (complete blocks only)."""
    from v9lib.x23_x24 import batch_rewards
    got = batch_rewards(root, run_id)
    out = {}
    for end in range(every, upto + 1, every):
        xs = [got.get(u) for u in range(end - every + 1, end + 1)]
        if all(x is not None for x in xs):
            out[end] = mean(xs)
    return out


def switch_of(checks):
    for r in checks:
        if r.get("decision") == "switch":
            return r["update"]
    return None


def bank_rows(cohort, seed):
    evals = {k: v[0] for k, v in eval_records(v8c(cohort)).items()}
    return {r["policy_id"]: r for r in bank(cohort, seed, evals=evals).policy_rows()}


def outcome(rows, t):
    r = rows.get("on_continued" if t is None else f"fixed_sr_t{t:03d}")
    return None if r is None else r.get("reward_fraction")


# The rule controls of the manuscript's Table "controls" (paper v10 replay_v10.py RULES), same definitions.
CONTROL_RULES = (("seq (S_n < -V_n)", rule_mod.rule_seq),
                 ("S_n < -0.5 V_n", rule_mod.rule_scaled(0.5)), ("S_n < -1.5 V_n", rule_mod.rule_scaled(1.5)),
                 ("S_n < -2 V_n", rule_mod.rule_scaled(2.0)),
                 ("two consecutive negatives", rule_mod.rule_two_negative),
                 ("three consecutive negatives", rule_mod.rule_consecutive(3)),
                 ("first negative check", rule_mod.rule_first_negative),
                 ("sign of the first check", rule_mod.rule_one_shot_sign),
                 ("negative running sum", rule_mod.rule_running_sum))


def arm_section(L, res, title, stage, arm, cohorts, seeds_of, items, base_items, note):
    L += ["", "=" * 100, title, "=" * 100, note,
          "Held-out reward at the final update, percent, mean over seeds. Differences: arm minus baseline, percentage "
          "points, 95% paired-t interval over seeds, +/0/- = seeds above / equal / below."]
    for cohort in cohorts:
        seeds = seeds_of(cohort)
        vals, runs = values(items, cohort)
        bvals, bruns = values(base_items.get(cohort, []), cohort)
        for a in ("alignment", "sr", "random"):       # Gemma baselines are items of this stage
            if a in vals and a not in bvals:
                bvals[a], bruns[a] = vals[a], runs.get(a, {})
        root = env.v9_root() / cohort
        rec = res.setdefault(stage, {}).setdefault(cohort, {"seeds": seeds})
        L += ["", f"--- {NAMES.get(cohort, cohort)} (seeds {seeds[0]}-{seeds[-1]})"]
        why = sorted({i["reason"] for i in items if i["cohort"] == cohort and i["state"] == "blocked" and i.get("reason")})
        if why:
            L.append("  open: " + " | ".join(why)[:600])
        mine = vals.get(arm, {})
        L.append(f"  {arm:<22} {fmt_mean(mine, seeds)}")
        rec["arm_mean"] = fmt_mean(mine, seeds)
        for key, label in BASELINES:
            if key not in bvals and key == "staged":
                continue
            b = bvals.get(key, {})
            p = paired(mine, b, seeds)
            L.append(f"  {label:<22} {fmt_mean(b, seeds):<28} {arm} - {label}: {fmt_pair(p)}")
            rec[f"minus_{key}"] = p
        # switch update and per-check statistic of every seed
        checks = {s: read_checks(root / "runs" / runs[arm][s]) for s in seeds if s in runs.get(arm, {})}
        if checks:
            done = {s for s in seeds if s in mine}
            sw = [("none" if switch_of(checks[s]) is None else str(switch_of(checks[s]))) + ("" if s in done else "*")
                  for s in seeds if s in checks]
            L.append(f"  switch update per seed: {', '.join(sw)}   (* run not finished: so far)")
            rec["switch_update"] = {s: switch_of(checks[s]) for s in checks}
            updates = sorted({r["update"] for rows in checks.values() for r in rows})
            L.append("  check   n   mean D        inner-product  mean rho_hat  mean r_c_hat  mean pass GPU-s  "
                     "half-split extra s  mean D-lambda")
            for u in updates:
                rows = [r for rows in checks.values() for r in rows if r["update"] == u]
                col = lambda k: [r[k] for r in rows if r.get(k) is not None]  # noqa: E731
                extra = [((r.get("half_split") or {}).get("extra_seconds")) for r in rows]
                extra = [x for x in extra if x is not None]
                f = lambda xs, spec: (format(mean(xs), spec) if xs else "n/a")  # noqa: E731
                L.append(f"  {u:>5} {len(rows):>3}   {f(col('D'), '+.4e'):<13} {f(col('inner_product'), '+.4e'):<14} "
                         f"{f(col('rho_hat'), '+.3f'):<13} {f(col('r_c_hat'), '+.3f'):<13} "
                         f"{f(col('selection_gpu_seconds'), '.1f'):<16} {f(extra, '.2f'):<19} "
                         f"{f(col('D_budget_aware'), '+.4e')}")
            for s in seeds:
                if s in checks and checks[s]:
                    last = [r for r in checks[s] if r.get("kind", "forward") == "forward"][-1]
                    t = last.get("t")
                    L.append(f"    seed {s}: {len(checks[s])} check(s), last S={last['S']:+.4e} V={last['V']:.4e} "
                             f"t={'n/a' if t is None else format(t, '+.2f')}"
                             + (f", returns at {last and [r['update'] for r in checks[s] if r.get('decision') == 'return']}"
                                if arm == "seq2" else ""))
        # cost
        costs = {s: run_cost(cohort, runs[arm][s]) for s in seeds if s in runs.get(arm, {})}
        costs = {s: c for s, c in costs.items() if c and c["total"] is not None}
        if costs:
            tot = mean([c["total"] for c in costs.values()]) / 3600
            sel = mean([c["selection"] for c in costs.values()]) / 3600
            ref = mean([c["cache_refresh"] for c in costs.values()]) / 3600
            L.append(f"  cost after the prefix, mean of {len(costs)} run(s) with a ledger: {tot:.2f} GPU-h, of which "
                     f"scoring passes {sel:.2f} GPU-h ({100 * sel / tot if tot else 0:.1f}%)"
                     + (f", cache rebuild {ref:.2f} GPU-h" if ref else "")
                     + ("" if len(costs) == len(seeds) and all(s in mine for s in seeds) else "  (runs so far; not final)"))
            rec["cost_gpu_hours"] = {"runs": len(costs), "total": tot, "scoring": sel, "cache_refresh": ref}
            for key, label in BASELINES:
                if key == "staged":       # a branch run holds only the part after the switch: see X1 cost in V9
                    continue
                bc = [run_cost(cohort, bruns[key][s]) for s in seeds if s in bruns.get(key, {})]
                bc = [c for c in bc if c and c["total"] is not None]
                if bc:
                    bt, bs = mean([c["total"] for c in bc]) / 3600, mean([c["selection"] for c in bc]) / 3600
                    L.append(f"    {label}: {bt:.2f} GPU-h, scoring {bs:.2f} GPU-h ({len(bc)} run(s) with a complete "
                             "ledger)")
        # curves
        every = 25
        tr = {s: block_rewards(root, runs[arm][s], every, 275) for s in seeds if s in runs.get(arm, {})}
        if any(tr.values()):
            ends = sorted({u for v in tr.values() for u in v})
            L.append("  training-batch reward of the arm (mean of the 25 updates ending at the update; NOT held-out):")
            L.append("    " + "  ".join(f"{u}:{100 * mean([v[u] for v in tr.values() if u in v]):.1f}"
                                        f"(n={sum(u in v for v in tr.values())})" for u in ends))
        cv = curve_values(items, cohort, arm)
        L.append("  held-out reward of the arm at the retained states: "
                 + ("  ".join(f"{u}:{100 * mean(list(cv[u].values())):.2f}(n={len(cv[u])})" for u in sorted(cv))
                    if cv else ("not measured (this arm is evaluated at the final update only)"
                                if stage in ("e5", "e4") else
                                "not measured yet (queued last; only the final update is evaluated first)")))


def agreement(pairs):
    """EXPERIMENTS_TODO statistic.agreement: sign agreement and Pearson correlation of the statistic D with the
    measured SR-GC contrast d over (D, d) pairs of the same checks."""
    xs, ys = [float(x) for x, _ in pairs], [float(y) for _, y in pairs]
    return {"checks": len(pairs), "sign_agree": sum((x < 0) == (y < 0) for x, y in zip(xs, ys)),
            "pearson_r": rule_mod.correlation(xs, ys) if len(pairs) >= 3 else None}


def e1_section(L, res, items):
    from switching import matrix as mx
    L += ["", "=" * 100, "E1  The statistic on saved states (scoring only, no training)", "=" * 100,
          "D = statistic of the frozen rule file, computed by one scoring pass on the saved state.",
          "d = SR-GC contrast recorded by the same run when it was trained (V8 monitor), where it exists.",
          "Outcome of a switch update = held-out reward of the existing branch that switched there (fixed_sr_t<update>).",
          "Reverse probe = the same pass on saved states of the Cached run; mirrored rule S_n > V_n."]
    rows_csv = []
    c_kn = float(rule_mod.load_rule()[0]["c_kn"]["value"])
    for cohort in st.COHORTS:
        its = [i for i in items if i["cohort"] == cohort]
        if not its:
            continue
        L += ["", f"--- {NAMES.get(cohort, cohort)}"]
        why = sorted({i["reason"] for i in its if i["state"] == "blocked" and i.get("reason")})
        if why:
            L.append("  open: " + " | ".join(why)[:600])
        done = [i for i in its if i["state"] == "done"]
        L.append(f"  states scored: {len(done)} of {len([i for i in its if i.get('update') is not None])}")
        own_line = len(L)
        try:
            s = st.Setting(cohort)
        except Exception:  # noqa: BLE001
            continue
        rec = res.setdefault("e1", {}).setdefault(cohort, {})
        chosen, pairs, own_checks = [], [], 0
        for seed in s.seeds:
            fw = {i["update"]: st.score_summary(s, seed, "alignment", i["update"]) for i in done
                  if i.get("seed") == seed and i.get("which") == "alignment"}
            rv = {i["update"]: st.score_summary(s, seed, "cached", i["update"]) for i in done
                  if i.get("seed") == seed and i.get("which") == "cached"}
            if cohort not in env.BANK_COHORTS:      # checks the Alignment run recorded while it was trained
                traj = safe(lambda: st.saved_runs(s, seed)[0], None)
                own = safe(lambda: st.recorded_checks(*traj), {}) if traj else {}
                own_checks += len(own)
                for u, row in own.items():
                    fw.setdefault(u, {"check": row, "source": {"kind": "alignment_run", "run_id": traj[1]}})
            old = {}
            brows = {}
            if cohort in env.BANK_COHORTS:
                b = safe(lambda: bank(cohort, seed), None)
                if b is not None and b.traj:
                    old = dict(safe(lambda: mx.monitored_observations(v8c(cohort), b.traj["run_id"]), []))
                brows = safe(lambda: bank_rows(cohort, seed), {})
            for u in sorted(fw):
                c = fw[u]["check"]
                rows_csv.append([cohort, seed, "alignment", u, c["D"], old.get(u), c["rho_hat"], c["r_c_hat"],
                                 c["half_selector"], c["top_k"], c.get("selection_gpu_seconds"), c["inner_product"],
                                 c["gain_alignment"], c["gain_cached"], budget_value(s, seed, u, fw[u], c_kn)])
            for u in sorted(rv):
                c = rv[u]["check"]
                rows_csv.append([cohort, seed, "cached", u, c["D"], None, c["rho_hat"], c["r_c_hat"],
                                 c["half_selector"], c["top_k"], c.get("selection_gpu_seconds"), c["inner_product"],
                                 c["gain_alignment"], c["gain_cached"], c.get("D_budget_aware")])
            if fw:
                ds = [(u, fw[u]["check"]["D"]) for u in sorted(fw)]
                full = [u for u, _ in ds] == list(range(s.P, s.H, s.every))
                t_new = rule_mod.rule_seq(ds) if full else "pending"
                expected = list(range(s.P, s.H, s.every))
                complete = full and all(old.get(u) is not None for u in expected)
                t_old = rule_mod.rule_seq([(u, old[u]) for u in expected]) if complete else "n/a"
                if complete:
                    rec.setdefault("paired_checks", {})[seed] = {
                        **agreement([(d, old[u]) for u, d in ds]), "estimated_stop": t_new,
                        "measured_stop": t_old, "same_stop": t_new == t_old}
                L.append(f"  seed {seed}: D " + " ".join(f"{u}:{d:+.2e}" for u, d in ds))
                if old:
                    L.append(f"          d " + " ".join(f"{u}:{d:+.2e}" for u, d in sorted(old.items()) if d is not None))
                same = [(d < 0) == (old[u] < 0) for u, d in ds if old.get(u) is not None]
                pairs += [(d, old[u]) for u, d in ds if old.get(u) is not None]
                rw = outcome(brows, t_new) if t_new != "pending" else None
                L.append(f"          rule on D switches at: {t_new}; rule on d: {t_old}; sign agreement D vs d: "
                         f"{sum(same)}/{len(same)}; outcome of the D switch: "
                         f"{'pending' if rw is None else format(100 * rw, '.2f')}")
                if t_new != "pending":
                    chosen.append((seed, t_new, rw))
            if rv:
                ds = [(u, rv[u]["check"]["D"]) for u in sorted(rv)]
                at, _ = rule_mod.replay(ds, direction=+1)
                L.append(f"  seed {seed} reverse probe: D " + " ".join(f"{u}:{d:+.2e}" for u, d in ds)
                         + f"; mirrored rule fires at: {at}")
        if own_checks:
            L.insert(own_line, f"  checks recorded by the Alignment runs themselves: {own_checks}")
        if rec.get("paired_checks"):
            stops = list(rec["paired_checks"].values())
            L.append(f"  Identical stop including both never: {sum(t['same_stop'] for t in stops)}/{len(stops)} "
                     f"complete pairs of {len(s.seeds)} planned seeds.")
        if pairs:
            rec["agreement"] = agreement(pairs)
            a = rec["agreement"]
            L.append(f"  D vs d over {a['checks']} checks (all seeds): sign agreement {a['sign_agree']}/{a['checks']}, "
                     f"Pearson r {'n/a' if a['pearson_r'] is None else format(a['pearson_r'], '+.3f')}")
        if chosen and len(chosen) == len(s.seeds) and all(r is not None for _, _, r in chosen):
            L.append(f"  rule on D, mean outcome over {len(chosen)} seeds: {100 * mean([r for _, _, r in chosen]):.2f}")
            rec["rule_on_D_mean_percent"] = 100 * mean([r for _, _, r in chosen])
        rec["switch_on_D"] = {seed: t for seed, t, _ in chosen}
        gate = safe(lambda: st.reverse_gate(s)[:2], lambda exc: ("wait", str(exc)))
        L.append(f"  two-way gate (stage e4): {gate[0]} - {gate[1]}")
        rec["gate"] = list(gate)
    return rows_csv


def check_series(scored, key):
    """[(update, value), ...] of one recorded check field over the e1 states, or None while any state or value is
    missing (a rule must see every check of the trajectory in order)."""
    if any(r is None or r.get("check", {}).get(key) is None for _, r in scored):
        return None
    return [(u, r["check"][key]) for u, r in scored]


def e6_section(L, res):
    from switching import matrix as mx
    L += ["", "=" * 100, "E6  Rule controls replayed offline (no GPU)", "=" * 100,
          "Each rule reads the recorded check values of a seed's Alignment trajectory in order and names a switch "
          "update; its outcome is the held-out reward of the existing branch that switched there (or of continued "
          "Alignment when it never switches). Values: the SR-GC contrast d recorded by V8, and D of stage e1 when "
          "every state of the seed is scored, and the budget-aware D - lambda of the same checks. Mean over seeds, "
          "percent; pending when a branch result is missing.",
          "Fixed times and the rules V8 evaluated itself (SR-GC, plateau) are read from the V8 bank rows."]
    c_kn = float(rule_mod.load_rule()[0]["c_kn"]["value"])
    for cohort in env.BANK_COHORTS:
        L += ["", f"--- {NAMES[cohort]}"]
        try:
            s = st.Setting(cohort)
        except Exception as exc:  # noqa: BLE001
            L.append(f"  pending: {exc}")
            continue
        per_seed, open_budget = {}, []
        for seed in s.seeds:
            rows = safe(lambda: bank_rows(cohort, seed), {})
            b = safe(lambda: bank(cohort, seed), None)
            d = dict(safe(lambda: mx.monitored_observations(v8c(cohort), b.traj["run_id"]), [])) if b and b.traj else {}
            fw = [(u, st.score_summary(s, seed, "alignment", u)) for u in range(s.P, s.H, s.every)]
            D = check_series(fw, "D")
            B = None
            if D is not None:
                B = [(u, budget_value(s, seed, u, r, c_kn)) for u, r in fw]
                open_budget += [f"s{seed} u{u}" for u, v in B if v is None]
                B = None if any(v is None for _, v in B) else B
            per_seed[seed] = (rows, sorted((u, v) for u, v in d.items() if v is not None), D, B)
        out = res.setdefault("e6", {}).setdefault(cohort, {})
        if open_budget:
            L.append("  D-lambda open (scored state without the training GPU-seconds per update of its run): "
                     + ", ".join(open_budget)[:400])

        def line(label, pick):
            got = [pick(*per_seed[seed]) for seed in s.seeds]
            if any(g is None or g[1] is None for g in got):
                L.append(f"  {label:<44} pending ({sum(g is not None and g[1] is not None for g in got)} of {len(got)} seeds)")
                return
            m = 100 * mean([g[1] for g in got])
            L.append(f"  {label:<44} {m:6.2f}   switch: {', '.join('none' if g[0] is None else str(g[0]) for g in got)}")
            out[label] = {"mean_percent": m, "switch": [g[0] for g in got]}
        line("Alignment (never)", lambda rows, d, D, B: (None, outcome(rows, None)))
        for t in range(s.P, s.H, s.every):
            line(f"fixed {t}" + (" (= Cached)" if t == s.P else ""), lambda rows, d, D, B, t=t: (t, outcome(rows, t)))
        ids = sorted({p for rows, *_ in per_seed.values() for p in rows if p.startswith(("srgc", "plateau"))})
        for pid in ids:
            line(f"V8 row {pid}", lambda rows, d, D, B, pid=pid: (
                (rows[pid].get("switch_update") or None, rows[pid].get("reward_fraction")) if pid in rows else None))
        for name, fn in CONTROL_RULES:
            line(f"{name} on recorded d", lambda rows, d, D, B, fn=fn: (
                None if not d else (lambda t: (t, outcome(rows, t)))(fn(d))))
        for name, fn in CONTROL_RULES:
            line(f"{name} on D (e1)", lambda rows, d, D, B, fn=fn: (
                None if D is None else (lambda t: (t, outcome(rows, t)))(fn(D))))
        # Budget-aware version: the same rules on D - lambda of the same e1 checks (lambda charges the scoring
        # pass in units of training updates, README "Budget-aware value"). Offline only, no extra runs.
        for name, fn in CONTROL_RULES:
            line(f"{name} on D-lambda (e1)", lambda rows, d, D, B, fn=fn: (
                None if B is None else (lambda t: (t, outcome(rows, t)))(fn(B))))


ONLINE = ("seq", "three_v1", "budget_v1", "alignment", "sr")


def cost_grid(cohort, rid):
    """Read the surviving lineage once. Require every training step before using an endpoint."""
    from switching.ledger import REQUIRED, component_totals, views
    from switching.matrix import manifest
    from switching.runner import run_events
    root = run_root(cohort, rid)
    if root is None:
        return None
    family = manifest(root, rid)["task"]["method"]["family"]
    events = list(run_events(Path(root) / "runs" / rid))
    updates = {e.get("completed_update") for e in events if e.get("source_phase") == "training"
               and e.get("attribution") != "exclusive_stage" and e.get("gpu_seconds") is not None}
    if not set(range(25, 275)) <= updates:
        return None
    grid = {}
    for u in range(50, 276, 25):
        totals, missing = component_totals(events, min_update=25, max_update=u)
        if any(m.get("component") in REQUIRED[family] - {"prefix", "cache_build"} for m in missing):
            return None
        grid[u] = views(totals, family)["continuation_algorithm"]
    return grid


def matched_endpoints(grids):
    """Common cap within seed, chosen from costs before looking at held-out scores."""
    for arm in ONLINE:
        g = grids.get(arm)
        if not g or set(g) != set(range(50, 276, 25)):
            return None
        times = [g[u] for u in sorted(g)]
        if any(t is None or not math.isfinite(t) or t <= 0 for t in times):
            return None
        if any(a >= b for a, b in zip(times, times[1:])):
            return None
    cap = min(grids[arm][275] for arm in ONLINE)
    if any(grids[arm][50] > cap for arm in ONLINE):
        return None
    return cap, {arm: max(u for u, t in grids[arm].items() if t <= cap) for arm in ONLINE}


def online_pairs(lines, res, stage, cohort, seeds, items):
    from v9lib.common import eval_item
    vals, ids = values(items, cohort)
    at_cap = {a: {} for a in ONLINE}
    audit = {}
    lines.append(f"{stage} {cohort}: online held-out accuracy, seeds {seeds[0]}-{seeds[-1]}")
    for seed in seeds:
        runs = {a: ids.get(a, {}).get(seed) for a in ONLINE}
        entry = audit[seed] = {"runs": runs}
        if not all(runs.values()) or not all(seed in vals.get(a, {}) for a in ONLINE):
            entry["reason"] = "missing completed run or final evaluation"
            continue
        try:
            grids = {a: cost_grid(cohort, rid) for a, rid in runs.items()}
            match = matched_endpoints(grids)
            if match is None:
                entry["reason"] = "incomplete costs or no common post-prefix checkpoint"
                continue
            cap, ends = match
            entry.update(cap_gpu_seconds=cap, updates=ends,
                         used_gpu_seconds={a: grids[a][u] for a, u in ends.items()})
            for a, u in ends.items():
                if u == 275:
                    at_cap[a][seed] = vals[a][seed]
                else:
                    ev = eval_item(stage, cohort, run_root(cohort, runs[a]), runs[a], u, "paired")
                    if ev["state"] == "done" and ev.get("value") is not None:
                        at_cap[a][seed] = float(ev["value"])
                    else:
                        entry.setdefault("missing_final_split", []).append(a)
            lines.append(f"  s{seed}: cap {cap / 3600:.3f} GPU-h, updates " +
                         " ".join(f"{a}={u}" for a, u in ends.items()))
        except Exception as exc:
            entry["reason"] = f"{type(exc).__name__}: {exc}"
    block = res.setdefault("online", {}).setdefault(stage, {})[cohort] = {"audit": audit}
    for seed, entry in audit.items():
        if "reason" in entry or "missing_final_split" in entry:
            lines.append(f"  s{seed}: {entry.get('reason') or 'missing final split '+str(entry['missing_final_split'])}")
    for name, scores in (("update275", vals), ("equal_gpu_cap", at_cap)):
        rec = block[name] = {"held_out": {a: scores.get(a, {}) for a in ONLINE}}
        for a, b in (("seq", "three_v1"), ("budget_v1", "seq"), ("budget_v1", "alignment"),
                     ("budget_v1", "sr"), ("seq", "alignment"), ("seq", "sr")):
            pair = paired(scores.get(a, {}), scores.get(b, {}), seeds)
            rec[f"{a}_minus_{b}"] = pair
            lines.append(f"  {name} {a} - {b}: {fmt_pair(pair)}")


def write_report():
    from switching.common import atomic_write_json, atomic_write_text, utc_now
    from v9lib import stages as v9s
    rule, sha = rule_mod.load_rule()
    res = {"generated_at": utc_now(), "rule_sha256": sha, "rule": rule}
    L = ["switch-v10 results (sequential switch rule)", f"generated {res['generated_at']}",
         f"rule file v10/frozen/rule.json sha256 {sha}",
         f"statistic: {rule['statistic_definition']}", f"rule: {rule['rule_definition']}",
         f"split: {rule['split_definition']}",
         "Arms: seq (the rule), seq_refresh (seq + one cache rebuild by the frozen drift trigger), seq2 (probes after "
         "the switch, may return). Baselines: Alignment (never switches), Cached (from the prefix), Random, fixed "
         "switch at tau0 where V9 has it.",
         "Development settings: OLMo-3 and Qwen3.5, seeds 5-9 (the rule was chosen with their recorded values in "
         "view). Confirmation: seeds 10-14 (E3), Llama and Gemma (E2)."]
    plans = {name: safe(st.PLANNERS[name], lambda exc, name=name: [
        {"stage": name, "cohort": "all", "key": "all", "state": "blocked", "reason": f"planning error: {exc}"}])
        for name in st.STAGES}
    x1 = safe(v9s.x1_items, [])
    fresh = safe(v9s.PLANNERS["x4"], []) + safe(v9s.PLANNERS["x23"], [])
    by = lambda items: {c: [i for i in items if i["cohort"] == c] for c in st.COHORTS}  # noqa: E731
    old_seeds = lambda cohort: safe(lambda: list(st.Setting(cohort).seeds), [5, 6, 7, 8, 9])  # noqa: E731
    if not x1:
        L.append("note: the X1 baselines could not be read (tau not frozen or X1 not planned yet): baseline cells "
                 "of OLMo-3 / Qwen3.5 / Llama stay pending.")
    arm_section(L, res, "E2  seq against the single selectors, seeds 5-9", "e2", "seq", st.COHORTS, old_seeds,
                plans["e2"], by(x1), "Baselines: X1 runs of this queue (OLMo-3, Qwen3.5: V8 bank branches; Llama: "
                "V9 X1 training); Gemma: trained in this stage under the same runner from the same prefixes.")
    arm_section(L, res, "E3  seq on fresh seeds 10-14 (confirmation)", "e3", "seq", env.BANK_COHORTS,
                lambda c: list(st.FRESH_SEEDS), plans["e3"], by(fresh),
                "Baselines: X4 (OLMo-3 MATH) and X23 (the other three) runs of the same seeds.")
    L += ["Online controls: three_v1 switches on three consecutive D < 0. budget_v1 uses Seq on D-lambda.",
          "Common cap per seed: minimum cost to 275 across five arms. Last 25-update checkpoint under cap.",
          "Excludes shared prefix, initial cache and evaluation. Includes scoring. Separate from E6 replay."]
    for stage, cohorts, seeds_of, base in (("e2", st.COHORTS, old_seeds, x1),
                                            ("e3", env.BANK_COHORTS, lambda c: list(st.FRESH_SEEDS), fresh)):
        for cohort in cohorts:
            online_pairs(L, res, stage, cohort, seeds_of(cohort), plans[stage] + base)
        for arm in st.CONTROLS:
            arm_section(L, res, f"{stage} online control {arm}", stage + "_" + arm, arm,
                        cohorts, seeds_of, plans[stage], by(base), "Same prefixes as Seq.")
    rows_csv = e1_section(L, res, plans["e1"])
    arm_section(L, res, "E5  seq_refresh (cache rebuilt once when the training-batch success rates drift)", "e5",
                "seq_refresh", st.COHORTS, old_seeds, plans["e5"], by(x1 + plans["e2"]),
                "Compared with the same baselines and, below, with seq of E2.")
    arm_section(L, res, "E4  seq2 (two-way), only where the reverse probe opened the gate", "e4", "seq2", st.COHORTS,
                old_seeds, plans["e4"], by(x1 + plans["e2"]), "A cohort with a closed gate shows the reason.")
    for stage, arm in (("e5", "seq_refresh"), ("e4", "seq2")):
        L += ["", f"{arm} minus seq (E2), paired over seeds 5-9:"]
        for cohort in st.COHORTS:
            a, _ = values(plans[stage], cohort)
            b, _ = values(plans["e2"], cohort)
            p = paired(a.get(arm, {}), b.get("seq", {}), old_seeds(cohort))
            L.append(f"  {NAMES.get(cohort, cohort):<18} {fmt_pair(p)}")
            res.setdefault(stage, {}).setdefault(cohort, {})["minus_seq"] = p
    safe(lambda: e6_section(L, res), lambda exc: L.append(f"E6 not written: {type(exc).__name__}: {exc}"))
    older = safe(st.older_rule_results, [])
    if older:
        res["older_rule_results"] = [dict(zip(("cohort", "kind", "name", "rule_sha256", "status"), r)) for r in older]
        L += ["", "=" * 100, "Results of an older rule file (kept on disk; in no table, gate or count above)", "=" * 100,
              f"The current rule file is {sha}. These were made with another definition; the current rule has its own "
              "run or scoring pass."]
        L += [f"  {cohort} {kind} {name}: rule {recorded}, {status}" for cohort, kind, name, recorded, status in older]
    L += ["", "=" * 100, "E7  Cost", "=" * 100,
          "GPU-hours after the shared 25-update prefix, from each run's own ledger (scoring passes, training, cache "
          "rebuild); the per-arm lines are in the E2-E5 sections above. The half-split adds no backward pass; its "
          "measured extra host time per pass is the last column of the per-check tables."]
    paper = env.v9_root() / "paper"
    paper.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L) + "\n"
    atomic_write_text(paper / "v10_report.txt", text)
    atomic_write_json(paper / "v10_report.json", json.loads(json.dumps(res, default=str)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["cohort", "seed", "state", "update", "D", "srgc_d_recorded", "rho_hat", "r_c_hat", "half_selector",
                "top_k", "pass_gpu_seconds", "inner_product_form", "first_term", "cached_term", "D_budget_aware"])
    w.writerows(rows_csv)
    atomic_write_text(paper / "v10_checks.csv", buf.getvalue())
    return paper / "v10_report.txt"


_ = Blocked
