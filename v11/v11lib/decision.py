"""The registered decision: W of the main arm against Fixed-50 and Two-neg (A), the mean gain over Alignment at equal GPU
time (B), and what the choice of seeds and settings does to both. Rewards in percentage points."""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import spec

SINGLE = ("A", "C")
RIVALS = ("F50", "T19")


def losses(table, method):
    """{setting: L} with L = max(mean A, mean C) - mean method; table[setting][policy] = {seed: value}."""
    return {g: max(np.mean(list(t[a].values())) for a in SINGLE) - np.mean(list(t[method].values())) for g, t in table.items()}


def worst(table, method):
    l = losses(table, method)
    g = max(l, key=l.get)
    return float(l[g]), g


def missing(table, policies, seeds):
    """Cells the main comparison needs and does not have."""
    return [f"{g} {p} seed {s}" for g, t in table.items() for p in policies for s in seeds[g] if (t.get(p) or {}).get(s) is None]


def paired(a, b):
    """Paired difference a - b over the common seeds: mean, SD, 95 % t interval, wins / ties / losses."""
    from .simulate import t_quantile, t_tail
    seeds = sorted(set(a) & set(b))
    d = np.asarray([a[s] - b[s] for s in seeds], float)
    if not len(d):
        return None
    out = {"n": len(d), "mean": float(d.mean()), "differences": dict(zip(map(str, seeds), d.tolist())),
           "win": int((d > 0).sum()), "tie": int((d == 0).sum()), "loss": int((d < 0).sum()), "sd": None, "low": None, "high": None, "p": None,
           "sign_flip_p": None}
    if len(d) > 1:
        sd = float(d.std(ddof=1))
        half = t_quantile(len(d) - 1) * sd / math.sqrt(len(d))
        out.update(sd=sd, low=out["mean"] - half, high=out["mean"] + half, sign_flip_p=sign_flip(d),
                   p=t_tail(out["mean"] / (sd / math.sqrt(len(d))), len(d) - 1) if sd > 0 else None)
    return out


def sign_flip(d):
    """Two-sided exact sign-flip p value (5 pairs: at least 0.0625)."""
    d = np.asarray(d, float)
    if len(d) > 16:
        return None
    signs = np.asarray(list(itertools.product((1, -1), repeat=len(d))))
    stat = np.abs(signs @ d)
    return float((stat >= abs(d.sum()) - 1e-12).mean())


def holm(ps):
    """{name: Holm-adjusted p} over the names whose p is known."""
    known = sorted((p, k) for k, p in ps.items() if p is not None)
    out, top = {}, 0.0
    for i, (p, k) in enumerate(known):
        top = max(top, min(1.0, (len(known) - i) * p))
        out[k] = top
    return out


def _subset(table, pick):
    return {g: {p: {i: v[s] for i, s in enumerate(pick[g])} for p, v in t.items()} for g, t in table.items() if g in pick}


def decide(table, budget, seeds, *, draws=None):
    """table: reward at update 275, budget: reward at equal GPU time; both [setting][policy][seed]. `withheld` with the
    reason when a cell of the main comparison is missing: no verdict from a part of the settings."""
    need = missing(table, (*SINGLE, *RIVALS, "S3"), seeds), missing(budget, ("A", "C", "S3"), seeds)
    out = {"definition": "A: W(S3) < W(F50) and W(S3) < W(T19), a tie fails. B: mean over settings of the paired S3 - A at equal GPU time > 0. "
                         "Supported when both hold.", "missing": {"update_275": need[0], "equal_time": need[1]}}
    if need[0]:
        out["A"] = "withheld"
    else:
        w = {m: worst(table, m) for m in ("S3", *RIVALS, *[m for m in ("T3", "N3") if not missing(table, (m,), seeds)])}
        out["W"] = {m: {"value": v[0], "setting": v[1], "by_setting": losses(table, m)} for m, v in w.items()}
        out["A"] = bool(all(w["S3"][0] < w[r][0] for r in RIVALS))
        out["A_uncertainty"] = _uncertainty(table, seeds, draws)
    if need[1]:
        out["B"] = "withheld"
    else:
        per = {g: paired(t["S3"], t["A"]) for g, t in budget.items()}
        runs_ = [d for p in per.values() for d in p["differences"].values()]
        mean = float(np.mean([p["mean"] for p in per.values()]))
        out["equal_time"] = {"S3-A": per, "S3-C": {g: paired(t["S3"], t["C"]) for g, t in budget.items()}, "mean_over_settings": mean,
                             "mean_over_runs": float(np.mean(runs_)), "smallest_setting": min(per, key=lambda g: per[g]["mean"]),
                             "by_set": {k: float(np.mean([p["mean"] for g, p in per.items() if g.startswith(k)]))
                                        for k in sorted({g.split(":")[0] for g in per})}}
        out["B"] = mean > 0
    both = (out["A"], out["B"])
    out["verdict"] = "withheld" if "withheld" in both else "supported" if all(both) else "not supported"
    return out


def _uncertainty(table, seeds, draws=None):
    b = spec.load()["bootstrap"]
    draws, rng = draws or b["draws"], np.random.default_rng(b["seed"])
    arrays = {g: {p: np.asarray([t[p][s] for s in seeds[g]], float) for p in (*SINGLE, *RIVALS, "S3")} for g, t in table.items()}
    w = {m: np.full(draws, -np.inf) for m in ("S3", *RIVALS)}
    for g, t in arrays.items():
        n = len(seeds[g])
        pick = rng.integers(0, n, (draws, n))              # one draw of seed blocks for every policy of the setting
        single = np.maximum(t["A"][pick].mean(1), t["C"][pick].mean(1))
        for m in w:
            w[m] = np.maximum(w[m], single - t[m][pick].mean(1))
    out = {"draws": draws, "bootstrap": {}}
    for r in RIVALS:
        d = w["S3"] - w[r]
        out["bootstrap"][f"W(S3)-W({r})"] = {"low": float(np.quantile(d, .025)), "high": float(np.quantile(d, .975)), "share_below_0": float((d < 0).mean())}
    holds = lambda t: bool(all(worst(t, "S3")[0] < worst(t, r)[0] for r in RIVALS))  # noqa: E731
    out["without_setting"] = {g: holds({k: v for k, v in table.items() if k != g}) for g in table} if len(table) > 1 else {}
    out["without_seed"] = {}
    for i in range(min(len(s) for s in seeds.values())):
        out["without_seed"][str(i)] = holds(_subset(table, {g: [s for j, s in enumerate(seeds[g]) if j != i] for g in table}))
    return out


def minimax_time(rewards, times):
    """The switch time with the smallest worst-setting loss; a tie keeps the earlier one. rewards[setting][time] = mean
    reward; the reference of a setting is the better of time 25 (Cached) and None (never)."""
    best = {g: max(r[25], r[None]) for g, r in rewards.items()}
    loss = {t: max(best[g] - r[t] for g, r in rewards.items()) for t in times}
    order = sorted(times, key=lambda t: 10**6 if t is None else t)
    return min(order, key=lambda t: (round(loss[t], 12), order.index(t))), loss
