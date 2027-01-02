"""The analyses of the plan (E00 to E16 and the theory checks) from stored records. CPU only.

Every section returns its text lines and puts its values into `res`. A value is printed only when every seed it needs is
measured; otherwise the cell says pending and why. Rewards are held-out rewards (300 questions x 8 responses) unless a
line names another split; differences are in percentage points (pp) and paired by seed."""

from __future__ import annotations


from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v9lib import env
from v9lib.common import Blocked, bank, eval_records, is_complete, measurement, read_json, v8c, v9c

from . import added, added2, after, decision, rules, runs, simulate, spec, stages
from .split import spearman

DEV = [("DEV", c) for c in env.BANK_COHORTS]
MANUSCRIPT = {"SEQ on eq. 19": 0.52, "Two-neg (T) on eq. 19": 1.18, "N on eq. 19": 1.21, "best fixed time": 0.98}


# ---------------------------------------------------------------- readers
_EVALS = {}


def forget():
    _EVALS.clear()
    _policy.cache_clear()
    _paths.cache_clear()
    _updates.cache_clear()
    _group.cache_clear()
    _PLANS.clear()
    NOT_USED.clear()


def evals(cohort):
    if cohort not in _EVALS:
        _EVALS[cohort] = {**{k: v[0] for k, v in eval_records(v9c(cohort)).items()},
                          **{k: v[0] for k, v in eval_records(v8c(cohort)).items()}}
    return _EVALS[cohort]


def reward(cohort, rid, u, split="final"):
    r = evals(cohort).get((rid, u, split))
    return None if r is None else 100 * r["reward_fraction"]


@lru_cache(maxsize=None)
def _policy(gkey, stress, seed, name):
    g = _group(gkey, stress)
    try:
        return runs.policy(g, seed, name)
    except Exception as exc:  # noqa: BLE001 - one unreadable run leaves its own cell pending
        return runs.Policy(why=f"{type(exc).__name__}: {exc}")


@lru_cache(maxsize=None)
def _group(gkey, stress=None):
    name, cohort = gkey.split(":")
    try:
        return runs.stress_group(cohort, stress) if stress else runs.group(name, cohort)
    except (Blocked, OSError, KeyError, ValueError):      # a setting without inputs here: every cell of it is pending
        seeds = tuple(spec.load()["stress"]["seeds"]) if stress else tuple(range(10, 15) if name == "CONF-S" else range(5, 10))
        empty = SimpleNamespace(cohort=cohort, root=v9c(cohort), P=25, H=275, every=25, seeds=seeds, loc={"seeds": {}}, missing=True)
        return runs.Group(f"STRESS-{stress}" if stress else name, cohort, empty, seeds, stress)


def policy(g, seed, name):
    base = f"DEV:{g.cohort}" if g.stress else g.key
    return _policy(base, g.stress, seed, name)


def at(g, seed, name, u=275):
    """Held-out reward (percent) of a policy at an update, None when it is not measured."""
    p = policy(g, seed, name)
    run = None if p.why else p.run_at(u)
    return None if run is None else reward(g.cohort, run[1], u)


def final(g, name, seeds=None):
    return {s: v for s in seeds or g.seeds if (v := at(g, s, name)) is not None}


@lru_cache(maxsize=None)
def _paths(gkey, seed, kind):
    g = _group(gkey)
    try:
        return runs.d19_path(g, seed) if kind == 19 else [(u, r["D"]) for u, r in runs.d_path(g, seed)]
    except (Blocked, OSError, KeyError, AttributeError):
        return []


def bank_reward(g, seed, t):
    """Reward at 275 of the V8 branch that switches at t (None = never)."""
    if getattr(g.s, "missing", False):
        return None
    b = bank(g.cohort, seed)
    man = b.traj if t is None else b.branches.get(("sr", t))
    return reward(g.cohort, man["run_id"], 275) if man else None


def groups():
    return [_group(f"{name}:{cohort}") for name, cohort in runs.group_names()]


# ---------------------------------------------------------------- printing
def num(x, digits=2, sign=False):
    return "pending" if x is None else f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def avg(d, seeds):
    vals = [d.get(s) for s in seeds]
    return None if any(v is None for v in vals) else float(np.mean(vals))


def pair_text(a, b, seeds):
    if any(s not in a or s not in b for s in seeds):
        return f"pending ({sum(s in a and s in b for s in seeds)} of {len(seeds)} seeds)"
    p = decision.paired({s: a[s] for s in seeds}, {s: b[s] for s in seeds})
    ci = f" [{p['low']:+.2f}, {p['high']:+.2f}]" if p["low"] is not None else ""
    return f"{p['mean']:+.2f} pp{ci} win/tie/loss {p['win']}/{p['tie']}/{p['loss']}"


def head(text, note=None):
    return ["", "=" * 100, text, "=" * 100, *([note] if note else [])]


def hours(x):
    return "pending" if x is None else f"{x / 3600:.2f}"


def mean_of(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


# ---------------------------------------------------------------- E00, E01, E02, E05: the DEV paths
def replay_time(path, name):
    return rules.first(path, rules.REPLAY[name]) if len(path) >= 10 else "pending"


def replay_loss(kind, name):
    """{cohort: (loss against the better single selector, [switch update per seed])} of a rule on the DEV paths."""
    out = {}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        times = [replay_time(_paths(g.key, s, kind), name) for s in g.seeds]
        vals = [None if t == "pending" else bank_reward(g, s, t) for s, t in zip(g.seeds, times)]
        a, cached = ([bank_reward(g, s, t) for s in g.seeds] for t in (None, 25))
        full = all(v is not None for v in (*vals, *a, *cached))
        out[c] = (max(np.mean(a), np.mean(cached)) - np.mean(vals) if full else None, times)
    return out


def fixed_rewards():
    """{cohort: {time: mean reward}} for every fixed time of the bank, complete rows only."""
    times, out = [*range(25, 251, 25), None], {}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        row = {t: [bank_reward(g, s, t) for s in g.seeds] for t in times}
        out[c] = {t: (float(np.mean(v)) if all(x is not None for x in v) else None) for t, v in row.items()}
        out[c]["best per seed"] = mean_of([max((row[t][i] for t in times if row[t][i] is not None), default=None) for i in range(len(g.seeds))])
    return out


def e00(res):
    L = head("E00  Recalculation of the development numbers of the manuscript",
             "Largest mean loss against the better single selector at update 275. Difference = recalculated - manuscript.")
    fixed = fixed_rewards()
    rows = {"SEQ on eq. 19": replay_loss(19, "SEQ"), "Two-neg (T) on eq. 19": replay_loss(19, "T"), "N on eq. 19": replay_loss(19, "N")}
    out = {}
    for name, per in rows.items():
        vals = [v[0] for v in per.values()]
        out[name] = {"recalculated": max(vals) if None not in vals else None, "by_setting": {c: v[0] for c, v in per.items()},
                     "switch": {c: v[1] for c, v in per.items()}}
    losses = {t: [None if None in (r[25], r[None], r[t]) else max(r[25], r[None]) - r[t] for r in fixed.values()] for t in range(50, 251, 25)}
    done = {t: max(v) for t, v in losses.items() if None not in v}
    out["best fixed time"] = {"recalculated": min(done.values()) if len(done) == len(losses) else None}
    for name, r in out.items():
        r["manuscript"], v = MANUSCRIPT[name], r["recalculated"]
        r["class"] = "pending" if v is None else "equal" if abs(v - r["manuscript"]) < 0.0051 else "different: check raw records and aggregation"
        L.append(f"  {name:<24} recalculated {num(v)}  manuscript {r['manuscript']:.2f}  {r['class']}")
        for c, ts in (r.get("switch") or {}).items():
            L.append(f"      {c:<11} loss {num(r['by_setting'][c], sign=True)}  switch per seed {ts}")
    L.append("  Equal-time budgets (mean T19 cost to update 275, GPU-hours):")
    book = spec.load()["budget"]["manuscript_dev_gpu_hours"]
    out["budget"] = {}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        costs = [None if (p := policy(g, s, "T19")).why else runs.cost(p, 275) for s in g.seeds]
        v = None if None in costs else float(np.mean(costs)) / 3600
        out["budget"][c] = {"recalculated": v, "manuscript": book[c]}
        L.append(f"      {c:<11} recalculated {num(v)}  manuscript {book[c]:.2f}")
    res["E00"] = out
    return L


def e01(res):
    fixed = fixed_rewards()
    times = [*range(25, 251, 25), None]
    L = head("E01  Fixed switch times and the value of adapting (DEV)",
             "Time 25 = Cached, never = Alignment. The best time per setting and per seed is chosen after seeing the results: an upper bound only.")
    name = lambda t: "never" if t is None else str(t)  # noqa: E731
    L.append("  " + "setting".ljust(12) + "".join(name(t).rjust(8) for t in times) + "  best/setting  best/seed")
    for c, r in fixed.items():
        known = [r[t] for t in times if r[t] is not None]
        L.append("  " + c.ljust(12) + "".join(num(r[t]).rjust(8) for t in times) + f"  {num(max(known) if len(known) == len(times) else None):>12}  {num(r['best per seed'])}")
    out = {"rewards": {c: {name(t) if t is None or isinstance(t, int) else t: v for t, v in r.items()} for c, r in fixed.items()}}
    full = {c: r for c, r in fixed.items() if all(r[t] is not None for t in times)}
    if len(full) == len(DEV):
        best, loss = decision.minimax_time(full, times)
        out["global"] = {"time": name(best), "worst_loss": loss[best]}
        L.append(f"  one time for all settings with the smallest worst loss: {name(best)} (loss {loss[best]:+.2f} pp)")
        out["leave_one_setting_out"] = {}
        for c in full:
            t, _ = decision.minimax_time({k: v for k, v in full.items() if k != c}, times)
            held = max(full[c][25], full[c][None]) - full[c][t]
            out["leave_one_setting_out"][c] = {"time": name(t), "loss_on_held_out": held}
            L.append(f"  chosen without {c:<11}: time {name(t):<6} loss on {c} {held:+.2f} pp")
        L.append("  the DEV time on the confirmation sets (runs exist for times 25, 50, tau0 and never only):")
        for g in groups():
            if g.name != "DEV" and best in (25, 50, None):
                pol = {25: "C", 50: "F50", None: "A"}[best]
                L.append(f"      {g.key:<22} {num(avg(final(g, pol), g.seeds))}")
    else:
        L.append("  minimax time: pending (branches of " + ", ".join(sorted(set(fixed) - set(full))) + " are not all evaluated)")
    res["E01"] = out
    return L


def sign(x):
    return int(x > 0) - int(x < 0)


def e02(res):
    L = head("E02  D of eq. 3 against D of eq. 19 on the same states (DEV)",
             "Checks of one path are not independent samples; no test is made on them.")
    out = {}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        table, both, first3, first19, only, delta = np.zeros((3, 3), int), [], {}, {}, 0, []
        for s in g.seeds:
            a, b = dict(_paths(g.key, s, 3)), dict(_paths(g.key, s, 19))
            for u in sorted(set(a) & set(b)):
                table[1 - sign(a[u]), 1 - sign(b[u])] += 1
                both.append((s, u, a[u], b[u]))
            x, y = (replay_time(sorted(p.items()), "SEQ") for p in (a, b))
            first3[s], first19[s] = x, y
            if "pending" not in (x, y):
                only += (x is None) != (y is None)
                if x != y:
                    ra, rb = bank_reward(g, s, x), bank_reward(g, s, y)
                    delta.append(None if None in (ra, rb) else ra - rb)
        rho = spearman([r[2] for r in both], [r[3] for r in both]) if len(both) > 2 else None
        out[c] = {"signs_rows_eq3_plus_zero_minus_columns_eq19": table.tolist(), "spearman": rho, "points": both, "first_switch_eq3": first3,
                  "first_switch_eq19": first19, "only_one_switches": only, "reward_difference_where_times_differ": delta}
        L.append(f"  {c:<11} checks {len(both)}  Spearman {num(rho)}  signs (+,0,-) x (+,0,-) {table.tolist()}")
        L.append(f"      first switch eq. 3 {list(first3.values())}  eq. 19 {list(first19.values())}  only one switches: {only}")
        if delta:
            L.append(f"      reward difference (eq. 3 - eq. 19) where the times differ: {[num(d, sign=True) for d in delta]} pp")
        same = agree = 0
        for s in g.seeds:
            for u in spec.load()["split"]["updates"]:
                m = gram(g, s, u)
                ref = (m or {}).get("statistics", {}).get("reference", {}).get("2x")
                if ref and u in dict(_paths(g.key, s, 19)):
                    same += 1
                    agree += sign(ref["top_k_difference"]) == sign(dict(_paths(g.key, s, 19))[u])
        out[c]["top4_control"] = {"states": same, "same_sign_as_eq19": agree}
        L.append(f"      top-4 difference on independent responses has the sign of eq. 19 in {agree} of {same} states")
    res["E02"] = out
    return L


def e05(res):
    L = head("E05  Signal x stopping rule on the same DEV paths (replayed offline)",
             "Loss = better single selector - rule at update 275, pp. x = 1 is a fixed choice, not an optimum. Eq. 19 pays for four extra scoring sets per check.")
    out = {}
    for kind in (3, 19):
        for name in rules.REPLAY:
            per = replay_loss(kind, name)
            vals = [v[0] for v in per.values()]
            out[f"eq{kind} {name}"] = {"loss": {c: v[0] for c, v in per.items()}, "switch": {c: v[1] for c, v in per.items()}}
            L.append(f"  eq. {kind:<3} {name:<17} worst {num(max(vals) if None not in vals else None, sign=True):>8}  "
                     + "  ".join(f"{c} {num(v, sign=True)}" for c, v in zip(per, vals)))
    cases = []
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        for s in g.seeds:
            path = _paths(g.key, s, 3)
            if len(path) < 10:
                continue
            ds = [d for _, d in path]
            scale = float(np.median(np.abs(ds))) or 1.0
            tags = [t for t, ok in (("large first positive", ds[0] > 3 * scale), ("near zero", sum(abs(d) < 0.25 * scale for d in ds) >= 4),
                                    ("rare large negative", min(ds) < -3 * scale and sum(d < 0 for d in ds) <= 3)) if ok]
            if tags:
                cases.append({"cohort": c, "seed": s, "tags": tags, "SEQ": replay_time(path, "SEQ"), "T": replay_time(path, "T")})
    L.append("  cases (large = 3 x the median |D| of the path, near zero = at least 4 checks below 0.25 x, rare = at most 3 negative checks):")
    L += [f"      {x['cohort']} s{x['seed']}: {', '.join(x['tags'])}; SEQ {x['SEQ']}, T {x['T']}" for x in cases] or ["      none"]
    out["cases"] = cases
    L.append("  extra cost of eq. 19 (its additional scoring sets), GPU-h per path of 10 checks, against the scoring passes themselves:")
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        x = [_check_cost(g, s) for s in g.seeds]
        x = [v for v in x if v]
        out.setdefault("eq19_extra_cost", {})[c] = x
        L.append(f"      {c:<11} " + (f"extra {hours(np.mean([a for a, _ in x]))}, passes {hours(np.mean([b for _, b in x]))} ({len(x)} paths)" if x else "pending"))
    L.append("  online on the confirmation sets:")
    for g in groups():
        if g.name == "DEV":
            continue
        v = {n: final(g, n) for n in ("S3", "T3", "N3", "T19")}
        L.append(f"      {g.key:<22} S3-T3 {pair_text(v['S3'], v['T3'], g.seeds)} | S3-N3 {pair_text(v['S3'], v['N3'], g.seeds)} | T3-T19 {pair_text(v['T3'], v['T19'], g.seeds)}")
    res["E05"] = out
    return L


def _check_cost(g, seed):
    """(GPU-seconds of the eq. 19 comparison, GPU-seconds of the scoring passes) of a DEV trajectory."""
    from switching.ledger import component_totals
    p = policy(g, seed, "A")
    if p.why:
        return None
    root, rid = p.segments[0][:2]
    files = list((Path(root) / "runs" / rid).glob("attempts/*/events.jsonl"))
    if not files:
        return None
    totals, _ = component_totals(runs._events(str(Path(root) / "runs" / rid), max(f.stat().st_mtime_ns for f in files)), min_update=g.s.P, max_update=g.s.H)
    return totals.get("sr_comparison", 0.0), totals.get("on_selection", 0.0)


# ---------------------------------------------------------------- E03, E15, theorem 4.4, 4.5: raw measurements
@lru_cache(maxsize=None)
def _read(path, stamp):
    return read_json(Path(path))


def _state(g, seed, u):
    key = ("state", g.cohort, seed, u)
    if key not in _PLANS:
        try:
            _PLANS[key] = stages._dev_state(g, seed, u)
        except Exception:  # noqa: BLE001 - the state is not there (any more): nothing to compare a result with
            _PLANS[key] = None
    return _PLANS[key]


def gram(g, seed, u):
    for kind in ("wide", "split"):
        p = Path(g.root) / f"v11/split/s{seed}/{kind}-u{u:03d}/summary.json"
        if p.parent.is_dir() and (snap := _state(g, seed, u)) is not None:
            from v9lib.completion import v11_complete
            try:
                task, p, note = measurement(g.root, stages._gram_task(g, seed, u, snap, kind == "wide"))
                if p is not None and not v11_complete(p.parent, task):
                    NOT_USED.add(f"{p}: incomplete V11 output")
                    continue
            except (ValueError, OSError) as exc:
                NOT_USED.add(f"{p}: {exc}")
                continue
            NOT_USED.update([note] if note else [])
        if p is not None and p.is_file():
            return _read(str(p), p.stat().st_mtime_ns)
    return None


def e03(res):
    L = head("E03  What the split does to D (DEV, updates 25, 125, 250)",
             "Reference: the same ranking scores against inner products of independent responses and validation prompts (32 responses); it is noisy too: "
             "'repeat' is the mean |difference| of two references of the size of one pass. Bias and MSE are against the reference, in units of its SD over states.")
    out = {}
    for u in spec.load()["split"]["updates"]:
        got = [m["statistics"] for _, c in DEV for g in [_group(f"DEV:{c}")] for s in g.seeds if (m := gram(g, s, u))]
        got = [x for x in got if "2x" in x["reference"]]
        need = sum(len(_group(f"DEV:{c}").seeds) for _, c in DEV)
        L.append(f"  update {u}: {len(got)} of {need} states measured")
        if len(got) < 2:
            continue
        full, half = (np.asarray([x["reference"]["2x"][k] for x in got]) for k in ("D_full", "D_half"))
        unit = float(half.std(ddof=1)) or 1.0
        repeat = float(np.mean([abs(x["reference"]["1x_a"]["D_half"] - x["reference"]["1x_b"]["D_half"]) for x in got])) / unit
        rows = {}
        for way in ("none", "candidate", "validation", "double"):
            ref = full if way == "none" else half
            d = np.asarray([x["D"][way] for x in got])
            e = (d - ref) / unit
            within = np.mean([np.std([a[way] for a in x["assignments"]], ddof=1) for x in got if len(x["assignments"]) > 1]) / unit
            rows[way] = {"bias": float(e.mean()), "variance": float(e.var(ddof=1)), "mse": float((e ** 2).mean()),
                         "sign_errors": int(sum(sign(a) != sign(b) for a, b in zip(d, ref))), "assignment_sd": float(within)}
            r = rows[way]
            L.append(f"      split {way:<11} bias {r['bias']:+.3f}  variance {r['variance']:.3f}  MSE {r['mse']:.3f}  sign errors {r['sign_errors']}/{len(got)}  "
                     f"SD over 20 assignments {r['assignment_sd']:.3f}")
        whole = [x["D_whole_centred"]["double"] - x["D"]["double"] for x in got]
        out[u] = {"states": len(got), "ways": rows, "repeat": repeat, "whole_minus_half_centring": float(np.mean(whole)) / unit,
                  "mixed_half_share": float(np.mean([x["mixed_half_share"] for x in got])),
                  "zero_gradient_share": float(np.mean([x["zero_gradient_share"] for x in got])), "tie_share_q": float(np.mean([x["tie_share_q"] for x in got])),
                  "assignment_sign_change_share": float(np.mean([np.mean([sign(a["double"]) != sign(x["D"]["double"]) for a in x["assignments"]]) for x in got if x["assignments"]]))}
        o = out[u]
        L.append(f"      repeat {repeat:.3f}; centring over all 8 responses instead of within halves {o['whole_minus_half_centring']:+.3f}; halves with both outcomes "
                 f"{o['mixed_half_share']:.2f}; prompts without a gradient {o['zero_gradient_share']:.2f}; tied q {o['tie_share_q']:.2f}; other assignment, other sign {o['assignment_sign_change_share']:.2f}")
    L += _split_cost()
    res["E03"] = out
    return L


def _split_cost():
    rows = []
    for g in groups():
        for s in g.seeds:
            p = policy(g, s, "S3")
            if not p.why:
                for r in runs.checks(g.root, p.segments[0][1]):
                    h = r.get("half_split") or {}
                    rows.append((h.get("extra_seconds"), h.get("extra_backward")))
    t = [a for a, _ in rows if a is not None]
    return [f"  extra host time of the split per pass: {np.mean(t):.2f} s over {len(t)} passes; extra backward passes {sum(int(b or 0) for _, b in rows)}"] if t else \
        ["  extra time of the split per pass: pending (no S3 run with recorded checks)"]


def e15(res):
    L = head("E15  Resolution of the signal, one axis at a time (DEV seeds 5 and 6, updates 25 and 125)",
             "Agreement with the pass of the paper (n 40, 8 responses, 50 validation prompts, 4096 dimensions) on the same state. 100 validation prompts use the whole validation split; the final questions stay unused.")
    cells, exact, mem = {}, [], []
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        for s in spec.load()["wide"]["seeds"]:
            for u in spec.load()["wide"]["updates"]:
                m = gram(g, s, u)
                if not m or "wide" not in m["statistics"]:
                    continue
                base = m["statistics"]["D"]["double"]
                for r in m["statistics"]["wide"]:
                    if r.get("status") is None:
                        cells.setdefault((r["axis"], r["value"], r["k"]), []).append((r["score_spearman"], r["top_k_overlap"], sign(r["D"]) == sign(base)))
                for e in (m.get("exact") or {}).values():
                    for d, v in e["sketched"].items():
                        exact.append((int(d), abs(v - e["exact"]) / (abs(e["exact"]) or 1.0)))
                mem.append(m.get("peak_memory_bytes"))
    rows = []
    for (axis, x, k), v in cells.items():
        rho = mean_of([a for a, _, _ in v])
        rows.append({"axis": axis, "value": x, "k": k, "states": len(v), "score_spearman": rho, "top_k_overlap": float(np.mean([b for _, b, _ in v])),
                     "same_sign": float(np.mean([z for *_, z in v]))})
        r = rows[-1]
        L.append(f"  {axis:<14} {x:<6} k {k:<2} states {r['states']:<3} Spearman {num(rho)}  top-k overlap {r['top_k_overlap']:.2f}  same sign of D {r['same_sign']:.2f}")
    if not rows:
        L.append("  pending (no wide measurement finished)")
    for d in sorted({a for a, _ in exact}):
        L.append(f"  projection {d}: mean relative error of the inner product {np.mean([e for a, e in exact if a == d]):.3f} over {sum(a == d for a, _ in exact)} prompts")
    if any(mem):
        L.append(f"  peak GPU memory {max(x for x in mem if x) / 2**30:.1f} GiB")
    res["E15"] = {"axes": rows, "exact": [{"dim": d, "relative_error": e} for d, e in exact]}
    return L


# ---------------------------------------------------------------- E04, E05 online, E07, decision
def tables():
    """(reward at 275, reward at equal GPU time) of the confirmation sets: [setting][policy][seed]."""
    one, two, seeds = {}, {}, {}
    for g in groups():
        if g.name == "DEV":
            continue
        one[g.key], seeds[g.key] = {n: final(g, n) for n in ("A", "C", "R", "F50", "T19", "S3", "T3", "N3")}, list(g.seeds)
        two[g.key] = equal_time(g, 1.0)
    return one, two, seeds


def budget_file(g):
    p = v9c(g.cohort) / "frozen" / f"v11_budget_{g.name}.json"
    return read_json(p)["value"] if p.is_file() else None


def equal_time(g, multiple, detail=None):
    out, B = {}, budget_file(g)
    for name in stages.BUDGET_POLICIES:
        for s in g.seeds:
            if B is None:
                break
            p = policy(g, s, name)
            if p.why:
                continue
            try:
                rows, ext = stages.budget_rows(g, s, name, p, B)
            except Blocked:
                continue
            if ext is not None and not is_complete(g.root, ext["run_id"]):
                continue
            e = stages.endpoint(rows, multiple * B)
            v = None if e is None else reward(g.cohort, e[3], e[0])
            if e is not None and e[0] == g.s.P:
                v = None
            if v is not None:
                out.setdefault(name, {})[s] = v
            if detail is not None and e is not None:
                detail.append({"setting": g.key, "seed": s, "policy": name, "multiple": multiple, "budget_gpu_seconds": multiple * B, "update": e[0],
                               "cost_gpu_seconds": e[1], "left_gpu_seconds": multiple * B - e[1], "reached_cap": e[0] >= spec.load()["budget"]["cap"],
                               "run_id": e[3], "reward": v})
    return out


def e04(res):
    L = head("E04  Online confirmation at update 275", "CONF-S: seeds 10-14 of OLMo and Qwen. CONF-M: Llama and Gemma, seeds 5-9. DEV: development settings (the rule was chosen with their results in view).")
    out = {}
    for g in groups():
        # T3 and N3 run online on the confirmation sets only; on DEV they are replayed (E05)
        v = {n: final(g, n) for n in ("A", "C", "R", "F50", "T19", "S3", *(("T3", "N3") if g.name != "DEV" else ()), "B3")}
        L.append(f"  {g.key}")
        out[g.key] = {"rewards": v}
        for n, d in v.items():
            costs = [None if (p := policy(g, s, n)).why else runs.cost(p, 275) for s in g.seeds]
            sw = ["-" if (p := policy(g, s, n)).why else p.switch or "never" for s in g.seeds]
            cost = None if None in costs else float(np.mean(costs))
            out[g.key].setdefault("cost_gpu_seconds", {})[n] = dict(zip(g.seeds, costs))
            out[g.key].setdefault("switch", {})[n] = dict(zip(g.seeds, sw))
            seeds = " ".join(num(d.get(s)) for s in g.seeds)
            line = f"      {n:<4} mean {num(avg(d, g.seeds)):>8}  seeds {seeds}  GPU-h {hours(cost)}"
            if n in ("S3", "T3", "N3", "B3", "T19"):
                n_checks = [len(runs.checks(p.segments[0][0], p.segments[0][1])) for s in g.seeds if not (p := policy(g, s, n)).why and n != "T19"]
                line += f"  switch {' '.join(map(str, sw))}" + (f"  passes {n_checks}" if n_checks else "")
            L.append(line)
        for other in ("A", "C", "R", "F50", "T19"):
            L.append(f"      S3 - {other:<4} {pair_text(v['S3'], v[other], g.seeds)}")
        same = _same_as_branch(g)
        if same:
            L.append(f"      S3 after its switch against an independent Cached branch from the same state: {same}")
    res["E04"] = out
    return L


def _same_as_branch(g):
    return "checked bit by bit on CPU (v11/tests/test_v11_engine.py, test_branches_after_the_switch_are_the_uninterrupted_policy)" if g.name == "CONF-S" else None


def e07(res):
    L = head("E07  Equal GPU time", "Budget B = mean measured cost of T19 from update 25 to 275 in the same setting, written once. Last evaluated state with cost <= B (equal counts), "
             "at most update 400; after update 275 a run stays in the mode it had at update 250.")
    rows, out = [], {}
    for g in groups():
        B = budget_file(g)
        L.append(f"  {g.key}: B = {hours(B)} GPU-h" + ("" if B else " (waits for the T19 runs and their costs)"))
        for m in spec.load()["budget"]["multiples"]:
            v = equal_time(g, m, rows)
            out.setdefault(g.key, {})[str(m)] = v
            if B:
                L.append(f"      x{m:<5} " + "  ".join(f"{n} {num(avg(v.get(n, {}), g.seeds))}" for n in stages.BUDGET_POLICIES))
                L.append(f"             S3-A {pair_text(v.get('S3', {}), v.get('A', {}), g.seeds)} | S3-C {pair_text(v.get('S3', {}), v.get('C', {}), g.seeds)}")
        mine = [r for r in rows if r["setting"] == g.key and r["multiple"] == 1.0]
        for n in stages.BUDGET_POLICIES:
            own = [r for r in mine if r["policy"] == n]
            if own:
                L.append(f"      {n:<4} update reached {[r['update'] for r in own]}  left GPU-h {[round(r['left_gpu_seconds'] / 3600, 2) for r in own]}  at the cap {sum(r['reached_cap'] for r in own)}/{len(own)}")
    L += _curves(res) + _totals(res)
    res["E07"] = {"rewards": out, "endpoints": rows}
    return L


def curve(g, seed, name):
    """[(cumulative GPU-seconds, update, reward)] of the evaluated states of a policy."""
    p = policy(g, seed, name)
    if p.why:
        return []
    return [(c, u, r) for u in range(g.s.P + g.s.every, g.s.H + 1, g.s.every) if (r := at(g, seed, name, u)) is not None and (c := runs.cost(p, u)) is not None]


def _curves(res):
    L, out = ["  Cost of reaching a target reward (target = mean final reward of A minus 1 pp; > = not reached within the run, censored):"], {}
    for g in groups():
        target = avg(final(g, "A"), g.seeds)
        if target is None:
            continue
        cells = []
        for n in ("A", "C", "F50", "T19", "S3"):
            hit = []
            for s in g.seeds:
                c = curve(g, s, n)
                first = next((x for x in c if x[2] >= target - 1), None)
                hit.append(None if not c else (first[0], False) if first else (c[-1][0], True))
            out.setdefault(g.key, {})[n] = hit
            cells.append(f"{n} " + (" ".join("-" if h is None else (">" if h[1] else "") + f"{h[0] / 3600:.1f}" for h in hit)))
        L.append(f"      {g.key:<22} " + " | ".join(cells))
    res["E07 target"] = out
    return L if len(L) > 1 else [L[0], "      pending"]


def _totals(res):
    from v9lib.costs import receipts
    L, out = ["  Total cost per run in GPU-h: continuation, + shared 25-update prefix, + first cache in full, or 1/K of it when K policies share it:"], {}
    for g in groups():
        for n in ("A", "C", "S3"):
            rows = []
            for s in g.seeds:
                p = policy(g, s, n)
                c = None if p.why else runs.cost(p, 275)
                pre, cache, _ = receipts(g.cohort, s)
                rows.append(None if None in (c, pre) or (cache is None and n != "A") else (c, pre, cache or 0.0))
            if None in rows:
                continue
            c, pre, cache = np.mean(rows, axis=0)
            k = len(stages.BUDGET_POLICIES)
            need = 0.0 if n == "A" else cache
            out[f"{g.key} {n}"] = {"continuation": c, "with_prefix": c + pre, "with_full_cache": c + pre + need, "with_shared_cache": c + pre + need / k}
            L.append(f"      {g.key:<22} {n:<3} {c / 3600:.2f}  {(c + pre) / 3600:.2f}  {(c + pre + need) / 3600:.2f}  1/{k}: {(c + pre + need / k) / 3600:.2f}")
    res["E07 total"] = out
    return L if len(L) > 1 else [L[0], "      pending (prefix or cache receipts missing)"]


def verdict(res):
    one, two, seeds = tables()
    d = decision.decide(one, two, seeds)
    res["decision"] = d
    L = head("DECISION  (confirmation sets only)", d["definition"])
    L.append(f"  verdict: {d['verdict']}   A: {d['A']}   B: {d['B']}")
    for k, need in d["missing"].items():
        if need:
            L.append(f"  {k}: {len(need)} cells missing, for example {'; '.join(need[:4])}")
    for m, w in (d.get("W") or {}).items():
        L.append(f"  W({m}) = {w['value']:+.2f} pp in {w['setting']}")
    for k, b in (d.get("A_uncertainty") or {}).get("bootstrap", {}).items():
        L.append(f"  {k}: seed bootstrap 95% [{b['low']:+.2f}, {b['high']:+.2f}], share below 0 {b['share_below_0']:.3f}")
    for k in ("without_setting", "without_seed"):
        if (d.get("A_uncertainty") or {}).get(k):
            L.append(f"  A {k.replace('_', ' ')}: {d['A_uncertainty'][k]}")
    e = d.get("equal_time")
    if e:
        L.append(f"  S3-A at equal GPU time: mean over settings {e['mean_over_settings']:+.2f} pp, over runs {e['mean_over_runs']:+.2f}, by set {e['by_set']}, smallest in {e['smallest_setting']}")
        for g, p in e["S3-A"].items():
            L.append(f"      {g:<22} {p['mean']:+.2f} [{num(p['low'], sign=True)}, {num(p['high'], sign=True)}]  sign-flip p {p['sign_flip_p']}")
    return L


# ---------------------------------------------------------------- E06: does D predict the next block
def dev_value(g, rid, u, responses):
    r = evals(g.cohort).get((rid, u, "dev"))
    return None if r is None or r.get("responses_per_question") != responses or r.get("generation_seed_purpose") != "v11-branch" else 100 * r["reward_fraction"]


def branch_rows():
    b, rows = spec.load()["branch"], []
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        for s in g.seeds:
            path = dict(_checks(g, s))
            for u in b["updates"]:
                try:
                    found = stages.branch_runs(g, s, u)
                except Blocked:
                    continue
                for steps in b["steps"]:
                    (ra, a, _), (rc, c_, _) = found["A", steps], found["C", steps]
                    x, y = (dev_value(g, rid, u + steps, b["eval_responses"]) for rid in (a, c_))
                    cost = [runs.segment_cost(r, i, u + steps, family=None) if i else None for r, i in ((ra, a), (rc, c_))]
                    if a and None not in cost and policy(g, s, "A").run_at(u) and a == policy(g, s, "A").segments[0][1]:
                        before = runs.segment_cost(ra, a, u)
                        cost[0] = None if before is None else cost[0] - before
                    check = path.get(u)
                    rows.append({"cohort": c, "seed": s, "update": u, "steps": steps, "D": None if check is None else check["D"],
                                 "score_A": x, "score_C": y, "delta": None if None in (x, y) else x - y, "parent_id": policy(g, s, "A").segments[0][1] if not policy(g, s, "A").why else None,
                                 "run_A": a, "run_C": c_, "paired_cost": None if None in cost else cost[0] - cost[1], "matched_rng": True, "check": check})
    return rows


def _r2_by_path(rows, columns):
    """Out-of-path squared error of a linear regression of delta, each path held out once."""
    keys = sorted({(r["cohort"], r["seed"]) for r in rows})
    x = np.asarray([[1.0, *[f(r) for f in columns]] for r in rows])
    y = np.asarray([r["delta"] for r in rows])
    who = [(r["cohort"], r["seed"]) for r in rows]
    err = np.zeros(len(rows))
    for k in keys:
        test = np.asarray([w == k for w in who])
        coef, *_ = np.linalg.lstsq(x[~test], y[~test], rcond=None)
        err[test] = y[test] - x[test] @ coef
    return float((err ** 2).mean())


def e06(res):
    rows = branch_rows()
    L = head("E06  Does D predict the gain of the next updates (DEV branches)",
             "delta = reward(Alignment) - reward(Cached) after a branch from the same state, on the 50 validation prompts no scoring pass uses, 32 responses each. "
             "Exploratory. A validation loss is not possible: the prompts have no reference solutions.")
    out = {}
    for steps in spec.load()["branch"]["steps"]:
        got = [r for r in rows if r["steps"] == steps and r["delta"] is not None and r["D"] is not None]
        need = len(DEV) * 5 * len(spec.load()["branch"]["updates"])
        L.append(f"  after {steps} update(s): {len(got)} of {need} pairs measured")
        if len(got) < 10:
            continue
        nz = [r for r in got if r["delta"] != 0]
        hit = float(np.mean([sign(r["D"]) == sign(r["delta"]) for r in nz])) if nz else None
        major = float(max(np.mean([r["delta"] > 0 for r in nz]), np.mean([r["delta"] < 0 for r in nz]))) if nz else None
        scale = {c: np.std([r["D"] for r in got if r["cohort"] == c]) or 1.0 for c in {r["cohort"] for r in got}}
        order = sorted(got, key=lambda r: r["D"] / scale[r["cohort"]])
        fifth = [float(np.mean([r["delta"] for r in part])) for part in np.array_split(np.asarray(order, dtype=object), 5)]
        rho = spearman([r["D"] / scale[r["cohort"]] for r in got], [r["delta"] for r in got])
        paths = len({(r["cohort"], r["seed"]) for r in got})
        cv = None
        if paths > 2:
            time = [lambda r: r["update"] / 250]
            cv = {"update": _r2_by_path(got, time), "update and D": _r2_by_path(got, [*time, lambda r: r["D"] / scale[r["cohort"]]])}
        o = out[steps] = {"pairs": len(got), "sign_hit": hit, "majority_hit": major, "ties": len(got) - len(nz), "delta_by_fifth_of_D": fifth, "spearman": rho, "cv_mse": cv}
        L.append(f"      sign of D right {num(hit)} (always the majority sign {num(major)}), ties {o['ties']}, Spearman {num(rho)}")
        L.append(f"      mean delta by fifth of D (lowest first): {[round(x, 2) for x in fifth]} pp")
        if cv:
            L.append(f"      held-out-path squared error: update number {cv['update']:.3f}, update number and D {cv['update and D']:.3f}")
        by = {u: mean_of([r["delta"] for r in got if r["update"] == u]) for u in spec.load()["branch"]["updates"]}
        o["delta_by_update"] = by
        L.append(f"      mean delta by update (theorems 4.6 and 4.9: does the relative gain fall?): { {u: round(v, 2) for u, v in by.items() if v is not None} }")
        L += _disagreement(got, o)
    res["E06"] = out
    res["_branches"] = rows
    return L


def _disagreement(rows, out):
    """State variables where D and delta have opposite signs, against the other states."""
    def facts(r):
        c = r["check"] or {}
        ids = set(c.get("alignment_selected") or []) & set(c.get("cached_selected") or [])
        a = c.get("cached_rate_initial") or []
        log = _metrics(r["cohort"], r["run_A"], r["update"] + 1)
        return {"zero gradients": ((c.get("half_split") or {}).get("modes") or {}).get("zero"), "shared top-4 prompts": len(ids),
                "prompts at rate 0 or 1": float(np.mean([x in (0, 1) for x in a])) if a else None, "gradient norm": log.get("gradient_norm"),
                "clipped": None if log.get("gradient_norm") is None else float(log["gradient_norm"] > 1), "response tokens": log.get("mean_response_tokens") or log.get("response_tokens"),
                "batch reward": log.get("sample_reward")}
    off, on = ([facts(r) for r in rows if (r["delta"] != 0) and (sign(r["D"]) != sign(r["delta"])) == x] for x in (True, False))
    if not off or not on:
        return []
    out["disagreement"] = {k: [mean_of([f[k] for f in part]) for part in (off, on)] for k in off[0]}
    return [f"      states where the signs differ ({len(off)}) against the others ({len(on)}): "
            + "; ".join(f"{k} {num(a)} / {num(b)}" for k, (a, b) in out["disagreement"].items() if a is not None and b is not None)]


@lru_cache(maxsize=None)
def _updates(cohort, rid):
    from switching.common import read_jsonl
    out = {}
    for root in (v9c(cohort), v8c(cohort)):
        for p in sorted((Path(root) / "runs" / (rid or "-") / "attempts").glob("*/updates.jsonl")):
            for r in read_jsonl(p):
                out[r["completed_updates"]] = r
    return out


def _metrics(cohort, rid, u):
    return (_updates(cohort, rid).get(u) or {}).get("metrics") or {}


# ---------------------------------------------------------------- E08
def e08(res):
    L = head("E08  Budget-aware rule B3 (S and V on D - lambda)", "lambda = (kappa / 25) x (mean gain / c(k,n) + Cached gain); kappa = pass cost / Cached update cost, fixed before the run; a negative lambda is kept.")
    mc, se = rules.c_kn_numeric(4, 40)
    from v10lib import rule
    c_kn = float(rule.load_rule()[0]["c_kn"]["value"])
    L.append(f"  c(4, 40) = {c_kn:.5f}; independent simulation {mc:.5f} (SE {se:.5f})")
    out = {"c_kn": c_kn, "c_kn_simulated": mc}
    for g in groups():
        try:
            k = runs.kappa(g.cohort)
        except Blocked as exc:
            L.append(f"  {g.key:<22} kappa pending: {exc}")
            continue
        lam, times = [], {x: [] for x in (0.0, *spec.load()["kappa"]["scales_replayed"])}
        for s in g.seeds:
            path = _checks(g, s)
            for x in times:
                vals = [(u, r["D"] - rule.budget_lambda(x * k["kappa"], 25, r["mean_mbar"], r["gain_cached"], c_kn)) for u, r in path if r.get("mean_mbar") is not None]
                times[x].append(rules.first(vals, rules.fires_s) if len(vals) == 10 else "pending")
                if x == 1.0:
                    lam += [d["D"] - v for (_, d), (_, v) in zip(path, vals)]
        neg = [x for x in lam if x < 0]
        o = out[g.key] = {"kappa": k, "negative_lambda": [len(neg), len(lam)], "switch_by_kappa_scale": times}
        L.append(f"  {g.key:<22} kappa {k['kappa']:.1f} ({k['source']}); lambda < 0 in {len(neg)} of {len(lam)} checks (where the Cached gain is negative and larger than the mean gain term)")
        L.append("      switch on the Alignment path, kappa x 0 / 0.5 / 1 / 2: " + " | ".join(str(t) for t in times.values()))
        v, b = {n: final(g, n) for n in ("S3", "B3")}, equal_time(g, 1.0)
        sw = {n: [None if policy(g, s, n).why else policy(g, s, n).switch for s in g.seeds] for n in v}
        o.update(switch=sw)
        L.append(f"      online switch S3 {sw['S3']}  B3 {sw['B3']}; B3-S3 at 275 {pair_text(v['B3'], v['S3'], g.seeds)}; at equal time {pair_text(b.get('B3', {}), b.get('S3', {}), g.seeds)}")
    res["E08"] = out
    return L


def _checks(g, seed):
    try:
        return runs.d_path(g, seed)
    except (Blocked, OSError, KeyError, AttributeError):
        return []


# ---------------------------------------------------------------- E09
def exposure(cohort, rid, lo, hi):
    ups = _updates(cohort, rid)
    ids = [i for u in range(lo + 1, hi + 1) for i in (ups.get(u) or {}).get("train_ids", [])]
    if len(ids) < 4 * (hi - lo):
        return None
    _, n = np.unique(ids, return_counts=True)
    p = np.sort(n / n.sum())
    gini = float(1 - 2 * (np.cumsum(p).sum() - 0.5) / len(p)) if len(p) else None
    return {"unique": len(n), "gini": gini, "largest_share": float(p[-1])}


def e09(res):
    L = head("E09  Reuse for 25 updates against the quality of the selection",
             "A keeps its 4 prompts for 25 updates, C and R draw anew each update; C25 and R25 keep theirs for 25 updates. Hold arms: X8 (OLMo) and f8 (Qwen).")
    out, plan = {}, _done("f8")
    x8 = _done_v9("x8")
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        hold = {arm: {i["seed"]: 100 * i["value"] for i in (*plan, *x8) if i["cohort"] == c and i.get("arm") in names and not i.get("curve") and i.get("value") is not None}
                for arm, names in (("C25", ("C25", "sr_hold")), ("R25", ("R25", "uniform_hold")))}
        v = {n: final(g, n) for n in ("A", "C", "R")}
        out[c] = {"C25": hold["C25"], "R25": hold["R25"]}
        L.append(f"  {c:<11} A25-C25 {pair_text(v['A'], hold['C25'], g.seeds)} | C25-C1 {pair_text(hold['C25'], v['C'], g.seeds)} | R25-R1 {pair_text(hold['R25'], v['R'], g.seeds)}")
        jac = []
        for s in g.seeds:
            for _, r in _checks(g, s):
                a, b = set(r.get("alignment_selected") or []), set(r.get("cached_selected") or [])
                if a and b:
                    jac.append(len(a & b) / len(a | b))
        ex = {n: [exposure(c, p.segments[-1][1], p.segments[-1][2], 275) for s in g.seeds if not (p := policy(g, s, n)).why] for n in ("A", "C", "R")}
        ex = {n: [e for e in x if e] for n, x in ex.items()}
        out[c].update(jaccard=mean_of(jac), exposure=ex)
        L.append(f"      top-4 Jaccard of A and C on the same candidates {num(mean_of(jac))}; "
                 + "; ".join(f"{n}: {num(mean_of([e['unique'] for e in x]), 0)} prompts, Gini {num(mean_of([e['gini'] for e in x]))}" for n, x in ex.items()))
        rep = _repeat_gain(g)
        out[c]["repeat_gain"] = rep
        if rep:
            L.append(f"      batch reward of the same 4 prompts in updates 1-5, 11-15 and 21-25 of a block (training reward): {[round(100 * x, 1) for x in rep]}")
    L.append("  Alignment rescored every 5, 25 or 50 updates from update 50 to 150 (seeds 5 and 6):")
    hold_spec = spec.load()["hold"]
    for c in env.X8_COHORTS:
        g = _group(f"DEV:{c}")
        row, best = {}, {}
        for every in (5, 25, 50):
            for i in plan:
                if i["cohort"] == c and i.get("arm") == f"every{every}" and i.get("value") is not None and i.get("run_id"):
                    at = i.get("update") or hold_spec["horizon"]            # the final evaluation of a run names no update
                    root = g.root if every != 25 else runs.alignment_run(g, i["seed"])[0]
                    lo = 0.0 if every != 25 else runs.segment_cost(root, i["run_id"], hold_spec["start"])
                    cost = runs.segment_cost(root, i["run_id"], at)
                    row.setdefault(every, {}).setdefault(i["seed"], []).append((None if None in (cost, lo) else cost - lo, at, 100 * i["value"]))
        for every, per in row.items():
            end = {s: next((v for _, u, v in x if u == 150), None) for s, x in per.items()}
            best[every] = mean_of(end.values())
        ready = len(row) == 3 and all(any(u == hold_spec["horizon"] for _, u, _ in per.get(s, [])) and all(t[0] is not None for t in per[s])
                                      for per in row.values() for s in hold_spec["seeds"])
        same = {}
        if ready:                                                           # the last state each interval reaches at the cost of the cheapest
            lim = {s: min(max(t[0] for t in per[s]) for per in row.values()) for s in hold_spec["seeds"]}
            same = {every: mean_of([max((t for t in per[s] if t[0] <= lim[s]), key=lambda t: t[1], default=(0, 0, None))[2] for s in hold_spec["seeds"]])
                    for every, per in row.items()}
        out.setdefault("rescoring", {})[c] = {"at_150": best, "equal_time": same}
        L.append(f"      {c:<11} at update 150 " + "  ".join(f"every {e}: {num(best.get(e))}" for e in (5, 25, 50)) + " | at the cost of the cheapest: " + "  ".join(f"{e}: {num(same.get(e))}" for e in (5, 25, 50)))
    res["E09"] = out
    return L


def _repeat_gain(g):
    parts = [[], [], []]
    for s in g.seeds:
        run = policy(g, s, "A")
        if run.why:
            continue
        for u, r in _updates(g.cohort, run.segments[0][1]).items():
            x, k = (r.get("metrics") or {}).get("sample_reward"), (u - 1) % 25
            for j, lo in enumerate((0, 10, 20)):
                if x is not None and lo <= k < lo + 5:
                    parts[j].append(x)
    return [float(np.mean(p)) for p in parts] if all(parts) else None


_PLANS = {}
NOT_USED = set()         # results that lie in the folder of another task (measurement() of v9lib.common), named in the report


def _done(stage):
    if stage not in _PLANS:
        try:
            _PLANS[f"all {stage}"] = stages.PLANNERS[stage]()
            _PLANS[stage] = [i for i in _PLANS[f"all {stage}"] if i["state"] == "done"]
        except Exception:  # noqa: BLE001
            _PLANS[stage] = []
    out = []
    for i in _PLANS[stage]:
        if i.get("value") is None and i.get("eval_file"):
            i = dict(i, value=read_json(Path(i["eval_file"]))["reward_fraction"])
        out.append(i)
    return out


def _done_v9(stage):
    from v9lib import stages as v9s
    key = f"v9:{stage}"
    if key not in _PLANS:
        try:
            _PLANS[key] = [i for i in v9s.PLANNERS[stage]() if i["state"] == "done"]
        except Exception:  # noqa: BLE001
            _PLANS[key] = []
    return _PLANS[key]


# ---------------------------------------------------------------- E10, E11, E16
def after_values(g, seed):
    rid, s, us = after.blocks(g, seed)
    return s, [(u, after.probe(g, seed, rid, u)) for u in us], [(u, after.drift(g, seed, rid, u)) for u in us]


def whole_family(ps, members):
    """Holm over all planned settings: one that is not measured yet counts as p = 1, so a report made while runs are
    waiting never shows a value adjusted for a smaller family. With every setting measured nothing changes."""
    p = {k: (ps.get(k) or {}).get("p") for k in members}
    adj = decision.holm({k: 1.0 if v is None else v for k, v in p.items()})
    return {k: adj[k] for k, v in p.items() if v is not None}


def e10(res):
    L = head("E10  After the switch: does D become positive again, and does a return help",
             "D is measured on the saved states of the S3 runs themselves (Cached path). REV returns to Alignment once after two positive checks in a row; "
             "'monitor' pays for the checks and never returns, so its reward is that of S3.")
    out, ps = {}, {}
    for g in groups():
        paths, lengths, first = [], [], []
        for s in g.seeds:
            try:
                sw, probes, _ = after_values(g, s)
            except Blocked:
                continue
            ds = [(u, None if r is None else r["check"]["D"]) for u, r in probes]
            if ds and None not in [d for _, d in ds]:
                paths.append((s, sw, ds))
                run = best = 0
                for _, d in ds:
                    run = run + 1 if d > 0 else 0
                    best = max(best, run)
                lengths.append(best)
                f = next((u for u, d in ds if d > 0), None)
                first.append(None if f is None else (g.s.H - f) // 25)
        out[g.key] = {"paths": paths, "longest_positive": lengths, "blocks_left_at_first_positive": first}
        n = sum(len(p[2]) for p in paths)
        L.append(f"  {g.key:<22} switched paths measured {len(paths)}; positive checks {sum(d > 0 for p in paths for _, d in p[2])} of {n}; longest positive run {lengths}; blocks left {first}")
        v = {k: final(g, k) for k in ("S3", "REV")}
        back = [None if policy(g, s, "REV").why else policy(g, s, "REV").note for s in g.seeds]
        b = equal_time(g, 1.0)
        extra = [None if None in (x, y) else x - y for s in g.seeds for x, y in [[None if policy(g, s, k).why else runs.cost(policy(g, s, k), 275) for k in ("REV monitor", "S3")]]]
        out[g.key].update(REV=v["REV"], returned=back, monitor_extra_gpu_seconds=extra)
        L.append(f"      REV-S3 at 275 {pair_text(v['REV'], v['S3'], g.seeds)}; at equal time {pair_text(b.get('REV', {}), b.get('S3', {}), g.seeds)}; monitoring costs GPU-h {[hours(x) for x in extra]}")
        t = {k: b.get(k, {}) for k in ("REV", "S3")}
        if all(s in t["REV"] and s in t["S3"] for s in g.seeds):
            ps[g.key] = decision.paired(t["REV"], t["S3"])
        if g.name == "DEV" and paths:
            pairs = [(u, d, dict(_paths(g.key, s, 3)).get(u)) for s, _, ds in paths for u, d in ds]
            pairs = [p for p in pairs if p[2] is not None]
            if pairs:
                out[g.key]["cached_path_vs_alignment_path"] = pairs
                L.append(f"      same update, D on the Cached path against the Alignment path: same sign in {sum(sign(a) == sign(b) for _, a, b in pairs)} of {len(pairs)}, mean difference {np.mean([a - b for _, a, b in pairs]):+.4g}")
    adj = whole_family(ps, [g.key for g in groups()])
    better = [k for k, p in ps.items() if p["low"] is not None and p["low"] > 0]
    out["tests"] = {k: {**p, "holm_p": adj.get(k)} for k, p in ps.items()}
    L.append(f"  REV-S3 at equal time: {len(ps)} settings complete; lower 95% bound above 0 in {better or 'none'}; after Holm {[k for k in better if (adj.get(k) or 1) < 0.05] or 'none'}"
             + ("" if better or len(ps) < len(out) - 1 else "  -> no gain of a return was found"))
    res["E10"] = out
    return L


def _initial_cache_file(g):
    """The second cache of the initial model of this cohort (one per cohort, measured by its DEV or CONF-M group)."""
    for h in groups():
        if h.cohort == g.cohort and h.name != "CONF-S":
            try:
                i = stages._initial_cache(h)
            except Exception:  # noqa: BLE001 - the input of the measurement is not there: nothing to compare a result with
                p = Path(g.root) / "v11/initial-cache/summary.json"
                return p if p.is_file() else None
            NOT_USED.update([i["reason"]] if i.get("reason") else [])
            return Path(i["summary"]) if i["state"] == "done" else None
    return None


def e11(res):
    L = head("E11  Age of the success-rate cache and one refresh", "drift = mean |current 8-response rate - initial rate| over the distinct prompts trained in the last 25 updates; 'even' = 50 prompts drawn evenly from the pool.")
    out = {}
    p = runs.frozen_dir() / "refresh.json"
    out["threshold"] = read_json(p) if p.is_file() else None
    L.append(f"  frozen threshold (75th percentile of the DEV blocks): {num(out['threshold']['threshold'], 4) if out['threshold'] else 'pending'}")
    for g in groups():
        noise = _initial_cache_file(g)
        base = None
        if noise is not None:
            a, b = read_json(noise)["rate"], after.initial_rates(g, g.seeds[0])
            base = float(np.mean([abs(a[i] - b[i]) for i in a]))
            q = spearman([-abs(a[i] - .5) for i in sorted(a)], [-abs(b[i] - .5) for i in sorted(a)])
            out[f"{g.cohort} initial"] = {"noise": base, "q_rank_correlation": q}
            L.append(f"  {g.cohort}: two independent 8-response caches of the initial model differ by {base:.4f} on average (q rank correlation {num(q)}): sampling noise without training")
        blocks = []
        for s in g.seeds:
            try:
                blocks += [(s, d) for _, d in after_values(g, s)[2] if d]
            except Blocked:
                continue
        out[g.key] = {"blocks": blocks}
        if blocks:
            L.append(f"  {g.key:<22} blocks {len(blocks)}: drift of selected {np.mean([d['selected'] for _, d in blocks]):.4f}, even {np.mean([d['uniform'] for _, d in blocks]):.4f}, q rank correlation {num(mean_of([d['q_rank_correlation'] for _, d in blocks]))}"
                     + ("; the noise is at least half of the drift: read the threshold with care" if base and base >= 0.5 * np.mean([d['uniform'] for _, d in blocks]) else ""))
        names = ("REF", "S3 refresh at switch", "F50 refresh", "S3 mixed difficulty") if g.name == "DEV" else ("REF",)
        b = equal_time(g, 1.0)
        for n in names:
            ref = "F50" if n.startswith("F50") else "S3"
            v = {k: final(g, k) for k in (n, ref)}
            out[g.key][n] = v[n]
            note = [None if policy(g, s, n).why else policy(g, s, n).note for s in g.seeds]
            L.append(f"      {n} - {ref}: {pair_text(v[n], v[ref], g.seeds)}" + (f"; at equal time {pair_text(b.get('REF', {}), b.get('S3', {}), g.seeds)}" if n == "REF" else "") + f"  {note}")
            turn = [_rank_change(g, s, n) for s in g.seeds] if n != "S3 mixed difficulty" else []
            if any(turn):
                L.append(f"          top-100 of the ranking replaced {num(mean_of([t['replaced'] for t in turn if t]))}, distinct prompts after the branch {num(mean_of([t['unique'] for t in turn if t]), 0)}")
    res["E11"] = out
    return L


def _rank_change(g, seed, name):
    """Share of the 100 best-ranked prompts that a rebuilt cache replaced, and prompts used after it."""
    p = policy(g, seed, name)
    if p.why or not (p.note or "").startswith("fork") and name != "F50 refresh":
        return None
    rid, lo = p.segments[-1][1], p.segments[-1][2]
    replaced = next((m["cache_top100_replaced"] for u in range(lo + 1, g.s.H + 1) if (m := _metrics(g.cohort, rid, u)).get("cache_top100_replaced") is not None), None)
    e = exposure(g.cohort, rid, lo, g.s.H)
    return None if replaced is None or e is None else {"replaced": replaced, "unique": e["unique"]}


def e16(res):
    st = spec.load()["stress"]
    L = head("E16  A changed prompt mix between updates 125 and 200 (artificial, seeds 5-7)", st["definition"] + ". The held-out questions do not change. Not a statement about how often this happens.")
    out = {}
    for c in st["cohorts"]:
        for condition in st["windows"]:
            g = _group(f"DEV:{c}", condition)
            v = {n: final(g, n, g.seeds) for n in ("S3", "REV", "REF", "C")}
            out[f"{c} {condition}"] = v
            L.append(f"  {c} {condition:<5} " + "  ".join(f"{n} {num(avg(x, g.seeds))}" for n, x in v.items()) + f"  S3 switch {[None if policy(g, s, 'S3').why else policy(g, s, 'S3').switch for s in g.seeds]}")
            for n in ("REV", "REF", "C"):
                L.append(f"      {n}-S3 {pair_text(v[n], v['S3'], g.seeds)}")
            for n in ("S3", "C", "REV", "REF"):
                lag = []
                for s in g.seeds:
                    before = at(g, s, n, 125)
                    later = [(u, at(g, s, n, u)) for u in range(150, 276, 25)]
                    if before is not None and all(x is not None for _, x in later):
                        low = min(x for _, x in later)
                        lag.append(0 if low >= before else next((u - 125 for u, x in later if x >= before and u > min(w for w, y in later if y == low)), ">150"))
                cost = [None if (p := policy(g, s, n)).why else runs.cost(p, 275) for s in g.seeds]
                L.append(f"      {n:<4} updates until the reward of update 125 is back: {lag or 'pending'}; GPU-h {hours(None if None in cost else float(np.mean(cost)))}")
    res["E16"] = out
    return L


# ---------------------------------------------------------------- E12, E13, E14, FRESH: planner results
def by_arm(stage):
    out = {}
    for i in _done(stage):
        if i.get("value") is not None and not i.get("curve") and i.get("seed") is not None and not i["key"].endswith(".tune"):
            out.setdefault((i["cohort"], i["arm"]), {})[i["seed"]] = 100 * i["value"]
    return out


def e12(res):
    L = head("E12  Start at the initial model, and low-cost baselines", "C0 and R0 train on Cached / Random from update 0. A and S3 from the initial model are the shared 25 Alignment updates plus their run. Costs include the prefix, and the first cache for C0 and S3.")
    f9, x27, out = by_arm("f9"), _done_v9("x27"), {}
    from v9lib.costs import receipts
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        c0 = f9.get((c, "C0"), {}) or {i["seed"]: 100 * i["value"] for i in x27 if i.get("arm") == "sr0" and i["cohort"] == c and i.get("value") is not None and not i.get("curve")}
        v = {"C0": c0, "R0": f9.get((c, "R0"), {}), "A": final(g, "A"), "S3": final(g, "S3")}
        out[c] = v
        L.append(f"  {c:<11} " + "  ".join(f"{n} {num(avg(x, g.seeds))}" for n, x in v.items()) + f"  S3-C0 {pair_text(v['S3'], v['C0'], g.seeds)}")
        ahead = []
        for s in g.seeds:
            pre, cache, _ = receipts(c, s)
            rid = runs.lookup(g.root, c, ("v11_f9",), s, "sr_early", start=0)
            if rid is None and c == env.X27_COHORT:
                rid = next((i.get("run_id") for i in x27 if i.get("arm") == "sr0" and i.get("seed") == s and i.get("run_id")), None)
            if None in (pre, cache) or rid is None:
                continue
            mine = [(pre + cache + x, r) for x, _, r in curve(g, s, "S3")]
            other = [(cache + k, r) for u in range(25, 276, 25) if (r := reward(c, rid, u)) is not None and (k := runs.segment_cost(g.root, rid, u)) is not None]
            better = [x for x, r in mine if (o := [y for z, y in other if z <= x]) and r > o[-1]]
            ahead.append(better[0] / 3600 if better else None)
        L.append(f"      total GPU-h from which S3 is first ahead of C0 at the same cost, per seed (None = never): {ahead or 'pending'}")
        for kind in ("observed", "mixture", "periodic"):
            x = f9.get((c, kind))
            if c in spec.load()["cheap"]["cohorts"]:
                p = runs.frozen_dir() / f"cheap_{kind}.json"
                pick = read_json(p) if p.is_file() else None
                out[c][kind] = x
                L.append(f"      {kind:<9} setting {pick['chosen'] if pick else 'pending'} ({pick['tuning_runs'] if pick else '-'} tuning runs) mean {num(avg(x or {}, g.seeds))}; S3 - it {pair_text(v['S3'], x or {}, g.seeds)}")
    res["E12"] = out
    return L


def e13(res):
    L = head("E13  Other test sets (exploratory)", "MATH-500 as the test set: 400 candidates and 100 validation problems from the MATH problems outside MATH-500, own success-rate cache, all runs trained from the initial model. "
             "Benchmarks: independent problem sets (humaneval) and the same problems with more tests (humanevalplus) are separate rows.")
    m, out = spec.load()["standard_math"], {}
    try:
        g = _group(f"DEV:{m['cohort']}")
        v = {}
        for i in _done("f11"):
            if i.get("summary") and i.get("arm") and i["cohort"] == g.cohort:
                v.setdefault(i["arm"], {})[i["seed"]] = 100 * float(np.mean(list(read_json(i["summary"])["rate"].values())))
        NOT_USED.update(i["reason"] for i in _PLANS.get("all f11", ()) if "result of another task" in (i.get("reason") or ""))
        out["math500"] = v
        L.append("  MATH-500 as test: " + "  ".join(f"{a} {num(avg(v.get(a, {}), m['seeds']))}" for a in ("A", "C", "F50", "S3")))
        for a in ("A", "C", "F50"):
            L.append(f"      S3 - {a:<4} {pair_text(v.get('S3', {}), v.get(a, {}), m['seeds'])}")
    except Exception as exc:  # noqa: BLE001
        L.append(f"  MATH-500 as test: pending ({type(exc).__name__}: {exc})")
    table = {}
    for i in [*_done("f10"), *_done_v9("x12"), *_done_v9("x25")]:
        v = i.get("value", i.get("reward"))
        path = i.get("result_file") or i.get("eval_file") or i.get("result")
        if v is None and isinstance(path, str) and Path(path).is_file():
            v = read_json(Path(path)).get("reward_fraction")
        if v is not None and i.get("suite"):
            table.setdefault((i["cohort"], i["suite"]), {}).setdefault(i.get("arm"), {})[i.get("seed")] = 100 * v
    for (c, suite), arms in sorted(table.items()):
        L.append(f"  {c:<11} {suite:<14} " + "  ".join(f"{a} {np.mean(list(x.values())):.2f} (n={len(x)})" for a, x in sorted(arms.items(), key=str)))
    out["benchmarks"] = {f"{c} {s}": v for (c, s), v in table.items()}
    if not table:
        L.append("  benchmarks: pending")
    res["E13"] = out
    return L


def e14(res):
    r, f12, out = spec.load()["rloo"], by_arm("f12"), {}
    L = head("E14  RLOO instead of GRPO (exploratory)", "Same prompts, 8 responses, LoRA and evaluation; both objectives choose among the same three learning rates on seeds 5 and 6 (validation prompts, Cached from the initial model).")
    for c in r["cohorts"]:
        g = _group(f"DEV:{c}")
        for objective in ("rloo", "grpo"):
            p = Path(g.root) / "frozen" / f"v11_rate_{objective}.json"
            pick = read_json(p) if p.is_file() else None
            v = {a: f12.get((c, f"{objective} {a}"), {}) for a in ("A", "C", "F50", "S3")}
            if objective == "grpo" and pick and pick["chosen"][1] == env.X24_BASE:
                v = {a: final(g, a) for a in v}
            out[f"{c} {objective}"] = {"rate": pick and pick["chosen"], "rewards": v}
            L.append(f"  {c:<11} {objective}  rate {pick['chosen'][1] if pick else 'pending'}  " + "  ".join(f"{a} {num(avg(x, g.seeds))}" for a, x in v.items()))
            L.append(f"      S3-A {pair_text(v['S3'], v['A'], g.seeds)} | S3-C {pair_text(v['S3'], v['C'], g.seeds)} | S3-F50 {pair_text(v['S3'], v['F50'], g.seeds)}")
    res["E14"] = out
    return L


def fresh(res):
    f, L, out = spec.load()["fresh"], head("FRESH  Seeds 15-19 (own table, never pooled with the decision)"), {}
    if not f["open"]:
        L.append("  not opened: " + f["note"])
    else:
        got = by_arm("f14")
        for c in sorted({c for c, _ in got}):
            v = {a: got.get((c, a), {}) for a in ("A", "C", "F50", "T19", "S3")}
            out[c] = v
            L.append(f"  {c:<11} " + "  ".join(f"{a} {num(avg(x, f['seeds']))}" for a, x in v.items()) + f"  S3-A {pair_text(v['S3'], v['A'], f['seeds'])}")
    L.append("  Seeds needed for 80% power of a paired t test (simulated), by effect and SD of the paired difference:")
    sds = [p["sd"] for _, c in DEV for g in [_group(f"DEV:{c}")] for other in ("A", "C") if (a := final(g, "S3")) and (b := final(g, other)) and (p := decision.paired(a, b)) and p["sd"]]
    for sd in sorted({1.0, *([round(float(np.median(sds)), 2), round(max(sds), 2)] if sds else [])}):
        need = {e: simulate.seeds_needed(e, sd) for e in (0.5, 1.0, 2.0)}
        out.setdefault("power", {})[sd] = need
        L.append(f"      SD {sd:.2f} pp: " + "  ".join(f"effect {e} pp: {n or 'more than 60'}" for e, n in need.items()) + ("  (SD 1.0 is an example)" if sd == 1.0 else "  (from the DEV pairs)"))
    res["FRESH"] = out
    return L


# ---------------------------------------------------------------- theory
def theory(res):
    L = head("THEORY  Checks of theorems 4.4 to 4.9")
    fifth, four = [], {("cosine", "single"): [], ("cosine", "split"): [], ("inner", "single"): [], ("inner", "split"): []}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        for s in g.seeds:
            for u in spec.load()["split"]["updates"]:
                m = gram(g, s, u)
                if m:
                    x = m["statistics"]
                    q = x.get("gain_by_score_quantile")
                    if q and np.std(q):
                        fifth.append(np.asarray(q) / np.std(q))
                    ref = x["reference"].get("2x")
                    if ref and ref["D_half"]:
                        for kind, key in (("cosine", "D"), ("inner", "D_inner_product")):
                            four[kind, "single"].append(x[key]["candidate"] - ref["D_half"])
                            four[kind, "split"].append(x[key]["double"] - ref["D_half"])
    if fifth:
        v = np.mean(fifth, axis=0)
        L.append(f"  4.4 mean independent gain by fifth of the score (lowest first, in SDs of a state): {[round(float(x), 2) for x in v]} over {len(fifth)} states")
    else:
        L.append("  4.4 gain by score fifth: pending (f2)")
    e = simulate.sign_flip_example()
    L.append(f"  4.4 counterexample without linearity: covariance form {e['covariance_difference']:+.3f}, top-4 difference {e['top_k_difference']:+.3f} (opposite signs)")
    for (kind, way), x in four.items():
        L.append(f"  4.5 {kind:<6} x validation {way:<6}: mean difference to the reference " + (f"{np.mean(x):+.4g} (SD {np.std(x):.3g}, {len(x)} states)" if x else "pending (f2)"))
    L.append("  4.5 the two halves share the model state and the projection; candidates are distinct prompts, so no prompt is in both halves with the same response")
    L.append("  4.6 the fall of the relative gain: E06 (delta by update) and E10 (Cached path against Alignment path). A one-way optimum under 4.6 does not make SEQ itself optimal")
    rows = simulate.stopping_table()
    L.append("  4.7-4.8 SEQ with x = 1 on 10 checks, 10,000 paths per row (a boundary at x = 1 is not a 5% test):")
    L.append("      law              effect  too early (SE)      never (SE)          delay  loss (SE)")
    for r in rows:
        L.append(f"      {r['law']:<16} {r['effect']:+.1f}   {r['stopped_too_early']:.3f} ({r['stopped_too_early_se']:.3f})      {r['never']:.3f} ({r['never_se']:.3f})      {'-' if r['mean_delay'] is None else num(r['mean_delay']):>5}  {r['mean_loss']:.3f} ({r['loss_se']:.3f})")
    disc = simulate.cost_discretisation()
    L.append("  4.9 example, update 1, pass 20, budget 300: checks, updates with a continuous budget, whole updates, last evaluated update, unspent")
    L += [f"      {r['checks']}  {r['continuous_updates']:.1f}  {r['whole_updates']}  {r['last_evaluated_update']}  {r['unspent']:.1f}" for r in disc]
    lengths = [t for g in groups() for s in g.seeds if not (p := policy(g, s, "C")).why
               for t in [runs.segment_cost(p.segments[-1][0], p.segments[-1][1], g.s.H)] if t is not None]
    if lengths:
        L.append(f"  4.9 variable output length: cost of the same 250 Cached updates varies over seeds and settings from {min(lengths) / 3600:.2f} to {max(lengths) / 3600:.2f} GPU-h")
    res["theory"] = {"sign_flip": e, "simulation": rows, "discretisation": disc, "gain_by_fifth": None if not fifth else np.mean(fifth, axis=0).tolist()}
    return L


def not_used(res):
    """Last, after every reader ran. No line when there is nothing to say."""
    if not NOT_USED:
        return []
    res["not_used"] = sorted(NOT_USED)
    return [*head("RESULTS OF ANOTHER SETTING  in no table above"), *(f"  {n}" for n in sorted(NOT_USED))]


SECTIONS = (("decision", verdict), ("E00", e00), ("E01", e01), ("E02", e02), ("E03", e03), ("E04", e04), ("E05", e05), ("E06", e06), ("E07", e07), ("E08", e08),
            ("E09", e09), ("E10", e10), ("E11", e11), ("E12", e12), ("E13", e13), ("E14", e14), ("E15", e15), ("E16", e16), ("FRESH", fresh), ("theory", theory), ("E17", added.e17), ("E18", added.e18),
            ("E19", added2.e19), ("E20", added2.e20), ("E21", added2.e21), ("E22", added2.e22), ("not used", not_used))

