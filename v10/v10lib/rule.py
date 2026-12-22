"""The V10 switch rule: pure functions, standard library only (no numpy, no torch).

A check is one Alignment scoring pass. Its raw values are, per candidate j of the pass,
    m[hw][j] = <vbar^w, pbar_j^h>, s[hw][j] = cosine score of pbar_j^h against vbar^w, hw in A1, A2, B1, B2
               (h: the candidate's two leave-one-out groups, w: the two halves of the validation prompts)
    a_a[j] = <v, p_j^A>, a_b[j] = <v, p_j^B>   (half sums against the whole validation vector; secondary forms)
    q[j]                                        (Cached ranking key -|p0 - 1/2|, higher = preferred by Cached)
`check_statistics` turns them into D (decision statistic) and the secondary values; `decide` applies the
self-normalized sum to the D values seen so far; `replay` runs any named rule over recorded D values.
The frozen definitions are v10/frozen/rule.json (`load_rule`); its SHA-256 goes into every run manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

RULE_PATH = Path(__file__).resolve().parents[1] / "frozen" / "rule.json"
IMPLEMENTS = {"statistic": "crossfit_cosine_v1", "split": "loo_groups_first_half",
              "validation_split": "position_parity",
              "q": "cached_key_v1", "rule": "self_normalized_sum_v1", "k": "training_prompts",
              "check_interval": "selection_interval"}


def load_rule(path=None):
    """(rule dict, sha256 of the file bytes). Refuses a file this code does not implement."""
    path = Path(path or RULE_PATH)
    data = path.read_bytes()
    rule = json.loads(data)
    validate_rule(rule)
    return rule, hashlib.sha256(data).hexdigest()


def validate_rule(rule):
    bad = {k: rule.get(k) for k, v in IMPLEMENTS.items() if rule.get(k) != v}
    if bad:
        raise ValueError(f"v10 rule file names a definition this code does not implement: {bad}")
    c = rule.get("c_kn") or {}
    if not (isinstance(c.get("value"), (int, float)) and c["value"] > 0):
        raise ValueError("v10 rule: c_kn.value must be a positive number")
    arms = rule.get("arms")
    if not isinstance(arms, dict) or "seq" not in arms or any("." in a or not a for a in arms):
        raise ValueError("v10 rule: arms must name `seq` and hold no dots")
    r = rule.get("refresh") or {}
    if r.get("trigger") != "mean_abs_batch_rate_drift_v1" or not 0 < float(r.get("threshold", 0)) < 1 \
            or int(r.get("check_every", 0)) < 1:
        raise ValueError("v10 rule: refresh trigger is not the implemented one")
    if int((rule.get("two_way") or {}).get("probe_every", 0)) < 1:
        raise ValueError("v10 rule: two_way.probe_every must be a positive update count")
    return rule


def half_indices(responses, group_size):
    """Response indices of half A and half B (rule `split`)."""
    half = responses // 2
    if responses % 2 or half % group_size:
        raise ValueError(f"v10 split needs an even response count whose half holds whole leave-one-out groups "
                         f"(responses {responses}, group {group_size})")
    return list(range(half)), list(range(half, responses))


def _mean(xs):
    return math.fsum(xs) / len(xs)


def covariance(us, ws):
    mu, mw = _mean(us), _mean(ws)
    return math.fsum((u - mu) * (w - mw) for u, w in zip(us, ws)) / (len(us) - 1)


def sd(xs):
    return math.sqrt(max(0.0, covariance(xs, xs)))


def standardize(xs):
    s = sd(xs)
    if not s > 0:
        return [0.0] * len(xs)
    m = _mean(xs)
    return [(x - m) / s for x in xs]


def correlation(us, ws):
    su, sw = sd(us), sd(ws)
    return covariance(us, ws) / (su * sw) if su > 0 and sw > 0 else None


def top_k(values, k):
    """Indices of the k largest values; ties keep the given (candidate draw) order."""
    return sorted(range(len(values)), key=lambda j: (-values[j], j))[:k]


CELLS = ("A1", "A2", "B1", "B2")
OTHER = {"A1": "B2", "A2": "B1", "B1": "A2", "B2": "A1"}


def validation_halves(count):
    """Positions of validation half 1 and half 2 (rule `validation_split`)."""
    if count < 2:
        raise ValueError("v10 needs at least two validation prompts")
    return list(range(0, count, 2)), list(range(1, count, 2))


def _floats(xs, n):
    out = [float(x) for x in xs]
    if len(out) != n or not all(math.isfinite(x) for x in out):
        raise ValueError("v10 check values must be finite and of equal length over the candidates")
    return out


def crossfit(m, s, q):
    """First and second term of D from the four cells: rank with one (h, w), measure with the other halves."""
    n = len(q)
    m = {c: _floats(m[c], n) for c in CELLS}
    s = {c: _floats(s[c], n) for c in CELLS}
    mbar = [math.fsum(m[c][j] for c in CELLS) / 4 for j in range(n)]
    cells = {c: covariance(standardize(s[c]), m[OTHER[c]]) for c in CELLS}
    first = math.fsum(cells.values()) / 4
    second = covariance(standardize(q), mbar)
    return first, second, cells, mbar


def check_statistics(m, s, a_a, a_b, q, k, q_rank=None):
    """D and the secondary values of one check. m, s: {"A1", "A2", "B1", "B2"} -> list over the candidates;
    a_a, a_b, q: lists over the candidates; k: training batch size. q_rank (optional): Cached's order as
    n-1-position with the engine's tie-break; it picks Cached's top k in the secondary top-k form (q has ties)."""
    n = len(q)
    if n < 3 or not 1 <= k <= n:
        raise ValueError("v10 check needs at least three candidates and 1 <= k <= n")
    a_a, a_b, q = _floats(a_a, n), _floats(a_b, n), _floats(q, n)
    first, second, cells, mbar = crossfit(m, s, q)
    a = [x + y for x, y in zip(a_a, a_b)]
    half = [x / 2 for x in a]
    zq = standardize(q)
    sm = sd(half)
    cov_halves = covariance(a_a, a_b)
    top_q = top_k(q if q_rank is None else _floats(q_rank, n), k)
    halves, tops = [], []
    for fit, held in ((a_a, a_b), (a_b, a_a)):
        halves.append(covariance(standardize(fit), held) - covariance(zq, held))
        tops.append(_mean([held[j] for j in top_k(fit, k)]) - _mean([held[j] for j in top_q]))
    return {"D": first - second, "gain_alignment": first, "gain_cached": second, "cells": cells,
            "mean_mbar": _mean(mbar),
            "inner_product": (cov_halves / sm if sm > 0 else 0.0) - covariance(zq, half),
            "cov_halves": cov_halves, "sd_half_scale": sm,
            "half_selector": 0.5 * math.fsum(halves), "top_k": 0.5 * math.fsum(tops),
            "rho_hat": correlation(a_a, a_b), "r_c_hat": correlation(q, a)}


def budget_lambda(kappa, interval, mean_mbar, gain_cached, c_kn):
    """lambda of the budget-aware value D - lambda (recorded only)."""
    return (kappa / interval) * (mean_mbar / c_kn + gain_cached)


def sums(ds):
    return math.fsum(ds), math.sqrt(math.fsum(d * d for d in ds))


def decide(ds, direction=-1):
    """Decision after the checks whose D values are `ds` (oldest first).
    direction -1: switch to Cached when S_n < -V_n. direction +1 (mirrored, two-way return): S_n > V_n."""
    s, v = sums(ds)
    fire = s < -v if direction < 0 else s > v
    return {"n": len(ds), "S": s, "V": v, "switch": bool(fire)}


def t_statistic(ds):
    """One-sample t of the D values (None when undefined). For n >= 2, S_n < -V_n exactly when t < -1."""
    n = len(ds)
    if n < 2:
        return None
    s = sd(ds)
    return _mean(ds) / (s / math.sqrt(n)) if s > 0 else None


# ---- rules for offline replay (controls): each takes [(update, D), ...] and returns the switch update or None
def _first(checks, fires):
    ds = []
    for update, d in checks:
        ds.append(float(d))
        if fires(ds):
            return update
    return None


def rule_seq(checks):
    return _first(checks, lambda ds: decide(ds)["switch"])


def rule_threshold(x):
    """One-sample t below -x (x = 1 is the rule itself for n >= 2)."""
    def fires(ds):
        t = t_statistic(ds)
        return t is not None and t < -x
    return lambda checks: _first(checks, fires)


def rule_scaled(x):
    """S_n < -x V_n (the manuscript's threshold controls x = 0.5, 1.5, 2; x = 1 is the rule itself). Not the same
    event as t < -x for x != 1: S_n / V_n = -x is t^2 = x^2 (n - 1) / (n - x^2)."""
    return lambda checks: _first(checks, lambda ds: (lambda s, v: s < -x * v)(*sums(ds)))


def rule_consecutive(m):
    """m consecutive negative checks (m = 1: the first negative check)."""
    return lambda checks: _first(checks, lambda ds: len(ds) >= m and all(d < 0 for d in ds[-m:]))


def rule_two_negative(checks):
    """SR-GC as first proposed: two consecutive negative checks."""
    return rule_consecutive(2)(checks)


def rule_first_negative(checks):
    """Switch at the first negative check."""
    return rule_consecutive(1)(checks)


def rule_one_shot_sign(checks):
    """Sign of the first check, decided once: Cached from the first check when it is negative, otherwise Alignment
    to the end (manuscript "Sign of the first check")."""
    checks = list(checks)
    return checks[0][0] if checks and float(checks[0][1]) < 0 else None


def rule_running_sum(checks):
    """Negative running sum, from the second check on."""
    return _first(checks, lambda ds: len(ds) >= 2 and math.fsum(ds) < 0)


def replay(checks, direction=-1):
    """The frozen rule over recorded checks [(update, D), ...]: (switch update or None, per-check trace)."""
    ds, trace = [], []
    for update, d in checks:
        ds.append(float(d))
        out = decide(ds, direction)
        trace.append({"update": update, "D": float(d), **out})
        if out["switch"]:
            return update, trace
    return None, trace


def drift(batch_rates, cached_rates):
    """Refresh trigger value: mean |training-batch success rate - mean cached rate of the same prompts| over the
    updates since the switch (None without updates), and the signed mean."""
    if not batch_rates:
        return None, None
    diffs = [float(b) - float(c) for b, c in zip(batch_rates, cached_rates)]
    return _mean([abs(x) for x in diffs]), _mean(diffs)
