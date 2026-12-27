"""Statistics of one v11_grams measurement: everything is a function of the inner products between per-response
gradients, so every split, grouping, sample size and projection size is computed from the same raw responses (E03, E15,
the top-4 control of E02 and the four cases of theorem 4.5)."""

from __future__ import annotations

import math

import numpy as np

HALF = 8


def loo(rewards, group):
    """Leave-one-out advantages within consecutive groups (srgc_rebuttal.objectives.loo_advantages) over the last axis."""
    r = np.asarray(rewards, float)
    g = r.reshape(*r.shape[:-1], -1, group)
    return ((g - (g.sum(-1, keepdims=True) - g) / (group - 1))).reshape(r.shape)


def cov(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a - a.mean()) * (b - b.mean())).sum() / (len(a) - 1))


def z(x):
    x = np.asarray(x, float)
    s = math.sqrt(max(0.0, cov(x, x)))
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


class Raw:
    def __init__(self, grams, dim):
        self.cv, self.cc, self.vv = grams[f"cv{dim}"], grams[f"cc{dim}"], grams[f"vv{dim}"]
        self.rc, self.rv = grams["cand_rewards"], grams["val_rewards"]
        self.nr = self.rv.shape[1]

    def cand_weights(self, prompts, responses, groups):
        """(len(prompts), R) weights of the mean over `responses`, advantages centred within `groups` (lists of response
        indices per prompt, or one list for all)."""
        w = np.zeros((len(prompts), self.rc.shape[1]))
        for row, j in enumerate(prompts):
            use = responses[row] if isinstance(responses[0], (list, np.ndarray)) else responses
            grp = groups[row] if isinstance(groups[0][0], (list, np.ndarray)) else groups
            for g in grp:
                g = np.asarray(g)
                a = loo(self.rc[j][g], len(g))
                for i, x in zip(g, a):
                    if i in use:
                        w[row, i] = x / len(use)
        return w

    def val_weights(self, prompts, responses):
        w = np.zeros_like(self.rv, dtype=float)
        for j in prompts:
            w[j, responses] = loo(self.rv[j][responses], len(responses)) / (len(responses) * len(prompts))
        return w

    def inner(self, prompts, wc, wv):
        return np.einsum("ja,jabr,br->j", wc, self.cv[prompts], wv)

    def cosine(self, prompts, wc, wv):
        m = self.inner(prompts, wc, wv)
        nc = np.sqrt(np.maximum(np.einsum("ja,jab,jb->j", wc, self.cc[prompts], wc), 0))
        f = wv.reshape(-1)
        nv = math.sqrt(max(float(f @ self.vv @ f), 0))
        d = nc * nv
        return np.where(d > 0, m / np.where(d > 0, d, 1), 0.0)


def four_ways(raw, prompts, q, halves, group_lists, v1, v2, val_resp, cosine=True):
    """D without a split, with only candidates split, only validation split, and both split (eq. 3)."""
    a, b = halves
    both = [list(x) + list(y) for x, y in zip(a, b)] if isinstance(a[0], (list, np.ndarray)) else list(a) + list(b)
    wa, wb = raw.cand_weights(prompts, a, group_lists), raw.cand_weights(prompts, b, group_lists)
    wf = raw.cand_weights(prompts, both, group_lists)
    w1, w2 = raw.val_weights(v1, val_resp), raw.val_weights(v2, val_resp)
    wv = raw.val_weights(list(v1) + list(v2), val_resp)
    score = raw.cosine if cosine else raw.inner
    c, v = {"A": wa, "B": wb, "F": wf}, {"1": w1, "2": w2, "F": wv}
    m = {h + w: raw.inner(prompts, c[h], v[w]) for h in c for w in v}
    s = {h + w: score(prompts, c[h], v[w]) for h in c for w in v}
    mbar = (m["A1"] + m["A2"] + m["B1"] + m["B2"]) / 4
    cached = cov(z(q), mbar)
    pair = lambda *cells: float(np.mean([cov(z(s[x]), m[y]) for x, y in cells])) - cached  # noqa: E731
    return {"none": pair(("FF", "FF")), "candidate": pair(("AF", "BF"), ("BF", "AF")),
            "validation": pair(("F1", "F2"), ("F2", "F1")),
            "double": pair(("A1", "B2"), ("A2", "B1"), ("B1", "A2"), ("B2", "A1"))}, {"s": s, "m": m, "cached": cached}


def spearman(a, b):
    def rank(x):
        x = np.asarray(x, float)
        order = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):
            r[x == v] = r[x == v].mean()
        return r
    ra, rb = rank(a), rank(b)
    d = math.sqrt(cov(ra, ra) * cov(rb, rb))
    return cov(ra, rb) / d if d > 0 else None


def top(x, k, position):
    return sorted(range(len(x)), key=lambda j: (-x[j], position[j]))[:k]


def analyse(grams, meta, *, assignments=20, wide=None, seed=0):
    raw, n, k, nv = Raw(grams, meta["dim"]), meta["n"], meta["k"], meta["ranking"]
    p0, pos = np.asarray(meta["p0"]), meta["cache_position"]
    prompts, q = list(range(n)), -np.abs(p0[:n] - 0.5)
    A, B, groups = [0, 1, 2, 3], [4, 5, 6, 7], [[0, 1, 2, 3], [4, 5, 6, 7]]
    v1, v2, first = list(range(0, nv, 2)), list(range(1, nv, 2)), list(range(HALF))
    held = list(range(nv, grams["val_rewards"].shape[0]))
    frozen, cells = four_ways(raw, prompts, q, (A, B), groups, v1, v2, first)
    inner, _ = four_ways(raw, prompts, q, (A, B), groups, v1, v2, first, cosine=False)
    whole, _ = four_ways(raw, prompts, q, (A, B), [first], v1, v2, first)
    # reference: rank with the pass's own data, measure with independent responses and other validation prompts
    ref, R, V = {}, grams["cand_rewards"].shape[1], grams["val_rewards"].shape[1]
    blocks = {"1x_a": (range(8, 16), range(0, 8)), "1x_b": (range(16, 24), range(8, 16)), "2x": (range(16, 32), range(0, 16))}
    ranks = {"full": [cells["s"]["FF"]], "half": [cells["s"][x] for x in ("A1", "A2", "B1", "B2")]}
    order = pos[:n]
    pick_a, pick_c = top(cells["s"]["FF"], k, order), sorted(range(n), key=lambda j: order[j])[:k]
    for name, (rc, rv) in blocks.items():
        rc, rv = list(rc), list(rv)
        if not held or max(rc) >= R or max(rv) >= V:
            continue
        wc = raw.cand_weights(prompts, rc, [rc[i:i + 4] for i in range(0, len(rc), 4)])
        m = raw.inner(prompts, wc, raw.val_weights(held, rv))
        base = cov(z(q), m)
        ref[name] = {**{f"D_{r}": float(np.mean([cov(z(s), m) for s in ss])) - base for r, ss in ranks.items()},
                     "gain_cached": base, "top_k_difference": float(m[pick_a].mean() - m[pick_c].mean())}
    rng = np.random.default_rng(seed)
    draws, mixed = [], []
    for _ in range(assignments):
        perm = [rng.permutation(HALF) for _ in prompts]
        a, b = [list(p[:4]) for p in perm], [list(p[4:]) for p in perm]
        vp = rng.permutation(nv)
        d, _ = four_ways(raw, prompts, q, (a, b), [[x, y] for x, y in zip(a, b)], sorted(vp[:nv // 2]),
                         sorted(vp[nv // 2:]), first)
        draws.append(d)
        mixed.append(float(np.mean([len(set(raw.rc[j][h])) > 1 for j, (x, y) in enumerate(zip(a, b)) for h in (x, y)])))
    fixed_mixed = float(np.mean([len(set(raw.rc[j][h])) > 1 for j in prompts for h in (A, B)]))
    out = {"D": frozen, "D_inner_product": inner, "D_whole_centred": whole, "reference": ref,
           "gain_alignment_minus_cached_top_k": {"picked_alignment": pick_a, "picked_cached": pick_c},
           "assignments": draws, "mixed_half_share": fixed_mixed, "mixed_half_share_random": float(np.mean(mixed)) if mixed else None,
           "zero_gradient_share": float(np.mean([len(set(raw.rc[j][first])) == 1 for j in prompts])),
           "tie_share_q": 1 - len(set(q.tolist())) / n,
           "gain_by_score_quantile": _quantiles(raw, prompts, cells, held, R, V)}
    if wide:
        out["wide"] = _wide(grams, meta, wide)
    return out


def _quantiles(raw, prompts, cells, held, R, V, bins=5):
    """Theorem 4.4: mean independent gain within fifths of the ranking score."""
    if not held or R < 32 or V < 16:
        return None
    rc = list(range(16, 32))
    wc = raw.cand_weights(prompts, rc, [rc[i:i + 4] for i in range(0, 16, 4)])
    m = raw.inner(prompts, wc, raw.val_weights(held, list(range(16))))
    order = np.argsort(cells["s"]["FF"], kind="stable")
    return [float(m[b].mean()) for b in np.array_split(order, bins)]


def one_pass(grams, meta, n, responses, validation, dim, k):
    raw = Raw(grams, dim)
    p0 = np.asarray(meta["p0"])
    h = responses // 2
    groups = [list(range(h)), list(range(h, responses))]
    d, cells = four_ways(raw, list(range(n)), -np.abs(p0[:n] - 0.5), tuple(groups), groups,
                         list(range(0, validation, 2)), list(range(1, validation, 2)), list(range(HALF)))
    return d["double"], cells["s"]["FF"], top(cells["s"]["FF"], k, meta["cache_position"])


def _wide(grams, meta, wide):
    """E15: one axis at a time around the pass of the paper (n = 40, 8 responses, 50 validation prompts)."""
    n0, k0, v0, d0 = meta["n"], meta["k"], meta["ranking"], meta["dim"]
    _, s0, top0 = one_pass(grams, meta, n0, 8, v0, d0, k0)
    rows, total = [], len(meta["p0"])
    axes = [("n", x, k0) for x in wide["n"]] + [("n at k/n=0.1", x, max(1, round(x / 10))) for x in wide["n"]] \
        + [("responses", x, k0) for x in wide["responses"]] + [("validation", x, k0) for x in wide["validation"]] \
        + [("projection", x, k0) for x in wide["dims"]]
    for axis, x, k in axes:
        n = x if axis.startswith("n") else n0
        r = x if axis == "responses" else 8
        v = x if axis == "validation" else v0
        dim = x if axis == "projection" else d0
        if n > total or r > grams["cand_rewards"].shape[1] or v > grams["val_rewards"].shape[0] or f"cv{dim}" not in grams:
            rows.append({"axis": axis, "value": x, "k": k, "status": "not in this measurement"})
            continue
        d, s, t = one_pass(grams, meta, n, r, v, dim, k)
        m = min(n, n0)
        rows.append({"axis": axis, "value": x, "k": k, "D": d, "score_spearman": spearman(s[:m], s0[:m]),
                     "top_k_overlap": len(set(t) & set(top0)) / k0})
    return rows
