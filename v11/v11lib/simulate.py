"""Simulations of the stopping rule (theorems 4.7 and 4.8), the sign-flip example of theorem 4.4, the discretised cost of
theorem 4.9 and the paired-t sample size. CPU only, vectorised, seeds fixed in spec.json."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import spec


def paths(law, effect, count, n, rng):
    """(count, n) checks whose mean / standard deviation is `effect` (the sign_flip law changes sign after n/2)."""
    if law == "autocorrelated":
        e = rng.standard_normal((count, n))
        x = e.copy()
        for t in range(1, n):
            x[:, t] = 0.5 * x[:, t - 1] + math.sqrt(0.75) * e[:, t]
    elif law == "heavy_tail":
        x = rng.standard_t(3, (count, n)) / math.sqrt(3)
    elif law == "skewed":
        x = rng.exponential(1.0, (count, n)) - 1
    else:
        x = rng.standard_normal((count, n))
        if law == "variance_change":
            x *= np.where(np.arange(n) < n // 2, 0.5, math.sqrt(1.75))
    mean = np.full(n, float(effect))
    if law == "sign_flip":
        mean[: n // 2] *= -1
    return x + mean, mean


def seq_times(d, x=1.0):
    """First check with S < -x V per path, n when there is none (index from 0)."""
    s, v = np.cumsum(d, axis=1), np.sqrt(np.cumsum(d * d, axis=1))
    hit = s < -x * v
    return np.where(hit.any(axis=1), hit.argmax(axis=1), d.shape[1])


def summary(d, mean):
    """Rates for one condition. Loss: gain given up against the best single switch time under the true means
    (keeping Alignment in block t is worth mean[t], Cached is worth 0)."""
    count, n = d.shape
    at = seq_times(d)
    kept = np.concatenate([[0.0], np.cumsum(mean)])
    steps = np.minimum(at, n)
    loss = kept.max() - kept[steps]
    best = int(np.argmax(kept))
    stopped = at < n
    se = lambda p: math.sqrt(max(p * (1 - p), 0) / count)  # noqa: E731
    false_stop = float((stopped & (at < best)).mean())
    never = float((~stopped).mean())
    late = at[stopped & (at >= best)] - best
    return {"best_time": best, "stopped_too_early": false_stop, "stopped_too_early_se": se(false_stop), "never": never, "never_se": se(never),
            "mean_delay": float(late.mean()) if len(late) else None, "mean_loss": float(loss.mean()),
            "loss_se": float(loss.std(ddof=1) / math.sqrt(count))}


def stopping_table():
    s = spec.load()["simulation"]
    rows = []
    for a, law in enumerate(s["laws"]):
        for b, effect in enumerate(s["effects"]):
            rng = np.random.default_rng([s["seed"], a, b])
            d, mean = paths(law, effect, s["paths"], s["checks"], rng)
            rows.append({"law": law, "effect": effect, "paths": s["paths"], **summary(d, mean)})
    return rows


def sign_flip_example():
    """Theorem 4.4 needs a linear gain. Here the gain of a prompt rises with its score except in the top tenth, so the
    covariance form says Alignment and the top-4 difference says Cached."""
    n, k = 40, 4
    score = np.arange(n, dtype=float)
    gain = score / n
    gain[-k:] = 0.0
    q = np.zeros(n)
    q[10:14] = 1.0
    z = lambda x: (x - x.mean()) / x.std(ddof=1)  # noqa: E731
    cov = lambda x: float((z(x) * (gain - gain.mean())).sum() / (n - 1))  # noqa: E731
    top = lambda x: float(gain[np.argsort(-x, kind="stable")[:k]].mean())  # noqa: E731
    return {"covariance_difference": cov(score) - cov(q), "top_k_difference": top(score) - top(q)}


def cost_discretisation(update=1.0, pass_cost=20.0, budget=300.0, every=25):
    """Theorem 4.9 with a continuous budget and with whole blocks: updates bought after a switch at check i."""
    rows = []
    for checks in range(1, 8):
        spent = checks * pass_cost + checks * every * update
        left = budget - spent
        if left < 0:
            break
        whole = int(left // update)
        rows.append({"checks": checks, "continuous_updates": checks * every + left / update, "whole_updates": checks * every + whole,
                     "last_evaluated_update": (checks * every + whole) // every * every, "unspent": left - whole * update})
    return rows


def paired_t_power(effect, sd, seeds, draws=20000, seed=0):
    """Share of simulated paired experiments whose two-sided 95 % t interval excludes 0."""
    x = np.random.default_rng([seed, seeds]).normal(effect, sd, (draws, seeds))
    t = np.abs(x.mean(axis=1)) / (x.std(axis=1, ddof=1) / math.sqrt(seeds))
    return float((t > t_quantile(seeds - 1)).mean())


def t_tail(t, df):
    """P(|T| > |t|) of Student's t with integer df (closed form, no scipy on the nodes)."""
    theta = math.atan2(abs(t), math.sqrt(df))
    c, total, term = math.cos(theta), 0.0, 1.0
    if df % 2:
        term = c
        for k in range(1, df // 2 + 1):
            total += term
            term *= c * c * (2 * k) / (2 * k + 1)
        inside = 2 / math.pi * (theta + math.sin(theta) * total)
    else:
        for k in range(1, df // 2 + 1):
            total += term
            term *= c * c * (2 * k - 1) / (2 * k)
        inside = math.sin(theta) * total
    return max(0.0, 1 - inside)


@lru_cache(maxsize=None)
def t_quantile(df, p=0.975):
    low, high = 0.0, 1e4
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if t_tail(mid, df) > 2 * (1 - p) else (low, mid)
    return (low + high) / 2


def seeds_needed(effect, sd, target=0.8, most=60):
    return next((n for n in range(3, most + 1) if paired_t_power(effect, sd, n) >= target), None)
