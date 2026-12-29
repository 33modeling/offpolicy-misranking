"""Result files of the reviewer controls X19-X22 (collect only reads recorded outputs; nothing is estimated).

$V9_ROOT/paper/
  x19_curves.dat     per cohort, arm and update: seed mean and SE of the final-split reward (complete updates only)
  x19_curves.tex     Staged - Alignment and Staged - SR at updates 100, 175, 275 and averaged over the updates after
                     the switch (75..275), paired over seeds 5--9; Alignment - SR and SR - Alignment curve crossings
  x20_rescore.tex    update-275 states re-scored with 32 responses (independent generation stream): arm means,
                     Staged - Alignment and Staged - SR, the 8-response vs 32-response difference per snapshot, and a
                     two-level (seed, question) bootstrap interval of each contrast
  x21_holdwarmup.tex Random-hold until tau0 then SR against Staged, SR and Random then SR (paired, seeds 5--9)
  x22_tau.tex        switch time chosen by the same rule on each cohort, regret of every cohort's choice on every
                     other cohort, seed-bootstrap frequency of the rule's choice, Holm-adjusted paired-t p of
                     Staged(tau) - Alignment and Staged(tau) - SR over the switch-time grid (update 275 and budget B)
"""

from __future__ import annotations

import math
import random

from . import env
from .collect import (NAMES, PREAMBLE, SEEDS, _complete_mean, contrast, fmt_delta, fmt_pct, mean, pct, write)
from .common import cfg, eval_records, read_json, v8c

CURVE_REPORT = (100, 175, 275)


def se(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


# ------------------------------------------------------------------ Student t p-value without scipy
def _betacf(a, b, x):
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_p_two_sided(t, df):
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def paired_p(deltas):
    """Two-sided paired-t p and exact sign-flip p of a list of per-seed differences."""
    n = len(deltas)
    m = sum(deltas) / n
    sd = math.sqrt(sum((d - m) ** 2 for d in deltas) / (n - 1)) if n > 1 else 0.0
    pt = None if sd == 0 else t_p_two_sided(m / (sd / math.sqrt(n)), n - 1)
    obs, hits = abs(m), 0
    for mask in range(2 ** n):
        s = sum(d if mask >> i & 1 else -d for i, d in enumerate(deltas)) / n
        hits += abs(s) >= obs - 1e-12
    return pt, hits / 2 ** n


def holm(ps):
    """Holm step-down adjusted p-values (same order as the input; None stays None)."""
    idx = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, run, k = [None] * len(ps), 0.0, len(idx)
    for r, (p, i) in enumerate(idx):
        run = max(run, min(1.0, (k - r) * p))
        out[i] = run
    return out


# ------------------------------------------------------------------ X19 curves
def _by_update(items, arms):
    v = {}
    for i in items:
        if i["state"] == "done" and i.get("arm") in arms and i.get("update") is not None and i.get("seed") in SEEDS:
            v.setdefault(i["arm"], {}).setdefault(i["update"], {})[i["seed"]] = i.get("value")
    return v


def x19_tables(tau, items):
    out, dat = {}, ["cohort arm update mean se n"]
    lines = [PREAMBLE, f"% X19: final-split reward of retained snapshots, seeds 5--9; Staged = Alignment until tau={tau}, "
             "then SR. Contrasts: paired difference in pp [95\\% paired-t CI] (wins/ties/losses). 'after switch' = "
             f"seed mean over updates {tau + 25}..275 of each arm, then paired.",
             "\\begin{tabular}{llll}", "\\toprule", "Cohort & Update & Staged $-$ Alignment & Staged $-$ SR \\\\",
             "\\midrule"]
    for cohort in env.X19_COHORTS:
        its = [i for i in items if i["cohort"] == cohort]
        v = _by_update(its, env.X19_ARMS)
        H = cfg(cohort)["training"]["matched_update_endpoint"]
        ups = list(range(cfg(cohort)["training"]["prefix_updates"] + env.X19_EVERY, H + 1, env.X19_EVERY))
        res = {"per_update": {}, "contrasts": {}}
        for arm in env.X19_ARMS:
            for u in ups:
                s = {x: v.get(arm, {}).get(u, {}).get(x) for x in SEEDS}
                m = _complete_mean(s)
                res["per_update"].setdefault(arm, {})[u] = {"per_seed": s, "mean": m}
                if m is not None:
                    dat.append(f"{cohort} {arm} {u} {100 * m:.4f} {100 * se(list(s.values())):.4f} {len(SEEDS)}")
        after = [u for u in ups if u > tau]

        def avg(arm):
            return {x: (mean([res["per_update"][arm][u]["per_seed"][x] for u in after])
                        if all(res["per_update"][arm][u]["per_seed"][x] is not None for u in after) else None)
                    for x in SEEDS}
        rows = [(u, {a: res["per_update"][a][u]["per_seed"] for a in env.X19_ARMS}) for u in CURVE_REPORT if u in ups]
        rows.append(("after switch", {a: avg(a) for a in env.X19_ARMS}))
        for label, vals in rows:
            r1 = contrast(vals["staged"], vals["alignment"], SEEDS, "Staged - Alignment")
            r2 = contrast(vals["staged"], vals["sr"], SEEDS, "Staged - SR")
            res["contrasts"][str(label)] = {"staged_minus_alignment": r1, "staged_minus_sr": r2}
            lines.append(f"{NAMES[cohort]} & {label} & {fmt_delta(r1, 'X19')} & {fmt_delta(r2, 'X19')} \\\\")
        # first update after the prefix where the seed-mean SR curve is at or above the Alignment curve and stays so
        diff = [(u, res["per_update"]["sr"][u]["mean"], res["per_update"]["alignment"][u]["mean"]) for u in ups]
        if all(a is not None and b is not None for _, a, b in diff):
            cross = next((u for k, (u, _, _) in enumerate(diff)
                          if all(a >= b for _, a, b in diff[k:])), None)
            res["sr_at_or_above_alignment_from"] = cross
        out[cohort] = res
    lines += ["\\bottomrule", "\\end{tabular}"]
    for cohort, r in out.items():
        if "sr_at_or_above_alignment_from" in r:
            lines.append(f"% {cohort}: seed-mean SR curve at or above Alignment from update "
                         f"{r['sr_at_or_above_alignment_from']} on (None = not by 275)")
    return out, "\n".join(lines) + "\n", "\n".join(dat) + "\n"


# ------------------------------------------------------------------ X20 re-scoring
def _per_question(path):
    r = read_json(path)
    return r["per_question_correct"], r["responses_per_question"]


def two_level_bootstrap(a_files, b_files, *, reps, rng):
    """Paired Staged - other in pp: resample seeds, then questions within each resampled seed (same questions for
    both arms of a seed). Returns (lo, hi) of the 95% percentile interval."""
    data = {}
    for s in SEEDS:
        qa, ka = _per_question(a_files[s])
        qb, kb = _per_question(b_files[s])
        ids = sorted(set(qa) & set(qb))
        data[s] = [qa[q] / ka - qb[q] / kb for q in ids]
    stats = []
    for _ in range(reps):
        tot = 0.0
        for _s in range(len(SEEDS)):
            d = data[rng.choice(SEEDS)]
            tot += sum(d[rng.randrange(len(d))] for _ in range(len(d))) / len(d)
        stats.append(100.0 * tot / len(SEEDS))
    stats.sort()
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def x20_tables(x1, items):
    rng = random.Random(env.X22_BOOTSTRAP_SEED)
    out = {}
    lines = [PREAMBLE, f"% X20: update-275 states re-scored with {env.X20_RESPONSES} responses per question "
             "(independent generation stream); paired over seeds 5--9; boot = two-level (seed, question) bootstrap "
             "95\\% interval; |8-32| = mean absolute difference of the two measurements of the same snapshot (pp)",
             "\\begin{tabular}{lllll}", "\\toprule",
             "Cohort & Staged $-$ Alignment & Staged $-$ SR & boot (Al / SR) & $|$8$-$32$|$ \\\\", "\\midrule"]
    for cohort in env.X20_COHORTS:
        its = [i for i in items if i["cohort"] == cohort and i["state"] == "done"]
        v = {a: {s: None for s in SEEDS} for a in ("alignment", "sr", "staged", "random")}
        f32 = {a: {} for a in v}
        f8 = {a: {} for a in v}
        for i in its:
            if i.get("arm") in v and i.get("seed") in SEEDS:
                v[i["arm"]][i["seed"]] = i.get("value")
                f32[i["arm"]][i["seed"]] = i.get("eval_file")
                f8[i["arm"]][i["seed"]] = i.get("base_eval_file")
        r1 = contrast(v["staged"], v["alignment"], SEEDS, "Staged - Alignment (32 responses)")
        r2 = contrast(v["staged"], v["sr"], SEEDS, "Staged - SR (32 responses)")
        old = x1.get(cohort, {}).get("per_seed", {})
        gaps = [abs(100 * (v[a][s] - old[a][s])) for a in v for s in SEEDS
                if v[a][s] is not None and old.get(a, {}).get(s) is not None]
        res = {"per_seed": v, "means": {a: _complete_mean(x) for a, x in v.items()},
               "staged_minus_alignment": r1, "staged_minus_sr": r2,
               "mean_abs_8_vs_32_pp": mean(gaps) if gaps else None, "n_snapshots_compared": len(gaps)}
        boot = []
        for other in ("alignment", "sr"):
            ok = all(f32["staged"].get(s) and f32[other].get(s) for s in SEEDS)
            res[f"boot_staged_minus_{other}"] = (two_level_bootstrap(f32["staged"], f32[other], reps=env.X22_BOOTSTRAP,
                                                                     rng=rng) if ok else None)
            b = res[f"boot_staged_minus_{other}"]
            boot.append("\\pending{X20}" if b is None else f"[{b[0]:+.2f}, {b[1]:+.2f}]")
        g = res["mean_abs_8_vs_32_pp"]
        lines.append(f"{NAMES[cohort]} & {fmt_delta(r1, 'X20')} & {fmt_delta(r2, 'X20')} & {' / '.join(boot)} & "
                     f"{fmt_pct(g, 'X20')} \\\\")
        out[cohort] = res
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return out, "\n".join(lines)


# ------------------------------------------------------------------ X21 Random-hold then SR
def x21_tables(x1, x13, items):
    from .collect import _branch_tables
    merged = {}
    for cohort in env.X21_COHORTS:
        ps = dict(x1.get(cohort, {}).get("per_seed", {}))
        ps["random_then_sr"] = x13.get(cohort, {}).get("per_seed", {}).get("random_then_sr", {s: None for s in SEEDS})
        merged[cohort] = {"per_seed": ps}
    return _branch_tables(
        merged, items, tag="X21", arm="randomhold_then_sr", cohorts=env.X21_COHORTS,
        refs=("alignment", "sr", "staged", "random_then_sr"),
        pairs=(("staged", "randomhold_then_sr"), ("randomhold_then_sr", "sr"), ("randomhold_then_sr", "random_then_sr")),
        title="% X21: repeated-batch control, update 275, seeds 5--9. Random-hold then SR = four uniformly drawn prompts "
              "kept for 25 updates (X8 Random-hold run) until tau0, then SR; Staged = Alignment until tau0, then SR; "
              "Random then SR = X13.")


# ------------------------------------------------------------------ X22 switch-time rule across cohorts
def bank_tau_table(cohort):
    """{basis: {policy: {seed: reward}}} for every Staged tau, SR (tau=25) and Alignment, at 275 and at the cohort's
    frozen V8 budget B (cost-only, written before evaluation). Missing values stay None."""
    from switching.bank import SeedBank
    from .tau import candidate_taus
    c = cfg(cohort)
    root = v8c(cohort)
    bp = root / "frozen" / "budget.json"
    budget = read_json(bp)["value"] if bp.is_file() else None
    evals = {k: v[0] for k, v in eval_records(root).items()}
    pols = [f"fixed_sr_t{t:03d}" for t in candidate_taus(c)] + ["fixed_sr_t025", "on_continued"]
    tab = {b: {p: {s: None for s in SEEDS} for p in pols} for b in ("matched_update", "equal_budget")}
    for s in SEEDS:
        try:
            rows = {r["policy_id"]: r for r in SeedBank(root, c, cohort, s, "rebuttal_bank", evals=evals)
                    .policy_rows(budget=budget)}
        except Exception:  # noqa: BLE001 - the seed stays missing
            continue
        for p in pols:
            r = rows.get(p) or {}
            tab["matched_update"][p][s] = r.get("reward_fraction")
            if budget is not None and r.get("budget_status") in ("selected", "capped_at_horizon"):
                tab["equal_budget"][p][s] = r.get("budget_reward_fraction")
    return tab, candidate_taus(c), budget


def rule_choice(means):
    from .tau import choose
    return choose(means)[0]


def x22_tables(tau0):
    rng = random.Random(env.X22_BOOTSTRAP_SEED)
    tabs = {}
    for cohort in env.X19_COHORTS:
        try:
            tabs[cohort] = bank_tau_table(cohort)
        except Exception as exc:  # noqa: BLE001
            tabs[cohort] = exc
    out = {"tau0": tau0, "cohorts": {}}
    lines = [PREAMBLE, f"% X22: the switch-time rule (earliest tau within {env.TAU_TOLERANCE_PP} pp of the best seed "
             "mean) applied to each cohort's own branched runs; regret = best mean minus the mean at the tau chosen on "
             "the row cohort (pp); boot = frequency of the rule's choice over seed resamples; Holm = adjusted paired-t "
             "p over the tau grid (min over tau; Staged(tau) - Alignment, Staged(tau) - SR)", ""]
    for basis in ("equal_budget", "matched_update"):
        means, choice = {}, {}
        for cohort, t in tabs.items():
            if isinstance(t, Exception):
                continue
            tab, taus, _ = t
            vals = tab[basis]
            if all(v is not None for p in vals for v in vals[p].values()):
                means[cohort] = {tt: mean(vals[f"fixed_sr_t{tt:03d}"].values()) for tt in taus}
                choice[cohort] = rule_choice(means[cohort])
        lines += [f"% basis {basis}", "\\begin{tabular}{l" + "r" * (len(means) + 1) + "}", "\\toprule",
                  "Chosen on / regret on & " + " & ".join(c.replace("_", " ") for c in means) + " & tau \\\\",
                  "\\midrule"]
        reg = {}
        for src in list(means) + ["tau0"]:
            tt = tau0 if src == "tau0" else choice[src]
            row = []
            for dst in means:
                best = max(means[dst].values())
                r = None if tt not in means[dst] else 100 * (best - means[dst][tt])
                reg.setdefault(src, {})[dst] = r
                row.append("--" if r is None else f"{r:.2f}")
            name = "fixed tau0" if src == "tau0" else NAMES[src]
            lines.append(f"{name} & " + " & ".join(row) + f" & {tt} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        boot = {}
        for cohort, t in tabs.items():
            if cohort not in means:
                continue
            tab, taus, _ = t
            vals = tab[basis]
            cnt = {}
            for _ in range(env.X22_BOOTSTRAP):
                ss = [rng.choice(SEEDS) for _ in SEEDS]
                m = {tt: sum(vals[f"fixed_sr_t{tt:03d}"][s] for s in ss) / len(ss) for tt in taus}
                k = rule_choice(m)
                cnt[k] = cnt.get(k, 0) + 1
            boot[cohort] = {str(k): n / env.X22_BOOTSTRAP for k, n in sorted(cnt.items())}
            lines.append(f"% boot {basis} {cohort}: " + ", ".join(f"tau={k}: {v:.3f}" for k, v in boot[cohort].items()))
        adj = {}
        for cohort, t in tabs.items():
            if isinstance(t, Exception):
                continue
            tab, taus, _ = t
            vals = tab[basis]
            for ref, pid in (("alignment", "on_continued"), ("sr", "fixed_sr_t025")):
                ps, ds = [], []
                for tt in taus:
                    a, b = vals[f"fixed_sr_t{tt:03d}"], vals[pid]
                    if all(a[s] is not None and b[s] is not None for s in SEEDS):
                        d = [100 * (a[s] - b[s]) for s in SEEDS]
                        pt, pf = paired_p(d)
                        ps.append(pt)
                        ds.append({"tau": tt, "mean_pp": sum(d) / len(d), "p_t": pt, "p_signflip": pf})
                    else:
                        ps.append(1.0)           # not measured yet: still a member of the family
                        ds.append({"tau": tt, "mean_pp": None, "p_t": None, "p_signflip": None})
                for d, h in zip(ds, holm(ps)):
                    d["p_t_holm"] = None if d["p_t"] is None else h
                adj.setdefault(cohort, {})[ref] = ds
                got = [d for d in ds if d["p_t_holm"] is not None]
                if got:
                    best = min(got, key=lambda d: d["p_t_holm"])
                    d0 = next((d for d in ds if d["tau"] == tau0), {})
                    lines.append(f"% holm {basis} {cohort} Staged(tau) - {ref}: min adjusted p {best['p_t_holm']:.3f} "
                                 f"at tau={best['tau']}; tau0={tau0}: mean {d0.get('mean_pp')}, p {d0.get('p_t')}, "
                                 f"adjusted {d0.get('p_t_holm')}, sign-flip {d0.get('p_signflip')}")
        out["cohorts"][basis] = {"means_by_tau": {c: {str(k): v for k, v in m.items()} for c, m in means.items()},
                                 "rule_choice": choice, "regret_pp": reg, "bootstrap_choice_frequency": boot,
                                 "tau_grid_tests": adj}
        lines.append("")
    missing = {c: f"{type(t).__name__}: {t}" for c, t in tabs.items() if isinstance(t, Exception)}
    if missing:
        out["unreadable"] = missing
        lines += [f"% unreadable {c}: {m}" for c, m in missing.items()]
    return out, "\n".join(lines) + "\n"


def write_all(tau, items, x1, x13):
    x19, x19_tex, x19_dat = x19_tables(tau, items["x19"])
    x20, x20_tex = x20_tables(x1, items["x20"])
    x21, x21_tex = x21_tables(x1, x13, items["x21"])
    try:
        x22, x22_tex = x22_tables(tau)
    except Exception as exc:  # noqa: BLE001 - the file says why
        x22, x22_tex = {"error": f"{type(exc).__name__}: {exc}"}, PREAMBLE + f"% X22 not computed: {exc}\n"
    files = [write("x19_curves.tex", x19_tex), write("x19_curves.dat", x19_dat), write("x20_rescore.tex", x20_tex),
             write("x21_holdwarmup.tex", x21_tex), write("x22_tau.tex", x22_tex)]
    return {"x19": x19, "x20": x20, "x21": x21, "x22": x22}, files
