"""Stopping rules over the D values of one Alignment path, for the online arms and for offline replay.

Every rule is a function of the list of D values seen so far (oldest first) and says whether to switch now.
S = the main rule (S_n < -V_n), T = two consecutive negative checks or [negative, nonnegative, negative] with a negative
sum (srgc.TemporalRule), N = two consecutive negative checks only."""

from __future__ import annotations

import math

from v10lib import rule as v10


def fires_s(ds):
    return v10.decide(ds)["switch"]


def fires_t(ds):
    window, switched = [], False
    for d in ds:
        switched = False
        if not window:
            window = [d] if d < 0 else []
        elif len(window) == 1:
            if d < 0:
                switched = True
            else:
                window.append(d)
        elif d < 0 and math.fsum([*window, d]) < 0:
            switched = True
        else:
            window = [d] if d < 0 else []
    return switched


def fires_n(ds):
    return len(ds) >= 2 and ds[-1] < 0 and ds[-2] < 0


ONLINE = {"S": fires_s, "B": fires_s, "T": fires_t, "N": fires_n}


def first(checks, fires):
    """Switch update of a rule over [(update, D), ...], None when it never fires."""
    ds = []
    for update, d in checks:
        ds.append(float(d))
        if fires(ds):
            return update
    return None


def last_sum(m):
    """The sum of the last m checks is negative (m = 3: "last three")."""
    return lambda ds: len(ds) >= m and math.fsum(ds[-m:]) < 0


def moving_average(m):
    """The mean of the last min(n, m) checks is negative, from the second check on."""
    return lambda ds: len(ds) >= 2 and math.fsum(ds[-m:]) / len(ds[-m:]) < 0


def scaled(x):
    return lambda ds: (lambda s, v: s < -x * v)(*v10.sums(ds))


# name -> fires(ds): compared on the DEV paths only
REPLAY = {"SEQ": fires_s, "T": fires_t, "N": fires_n, "x=0.5": scaled(0.5), "x=1.5": scaled(1.5), "x=2": scaled(2.0),
          "last-3 sum": last_sum(3), "moving average 3": moving_average(3),
          "first negative": lambda ds: ds[-1] < 0,
          "first sign": lambda ds: len(ds) == 1 and ds[0] < 0}


def c_kn_numeric(k, n, draws=200000, seed=0):
    """E[mean of the k largest of n standard normals], by simulation: the check of rule.json `c_kn`."""
    import numpy as np
    rng = np.random.default_rng(seed)
    total, square, done = 0.0, 0.0, 0
    while done < draws:
        b = min(20000, draws - done)
        z = rng.standard_normal((b, n))
        top = np.partition(z, n - k, axis=1)[:, n - k:].mean(axis=1)
        total += float(top.sum())
        square += float((top ** 2).sum())
        done += b
    mean = total / done
    return mean, math.sqrt(max(0.0, square / done - mean * mean) / done)


def check_loop(m, s, q):
    """D by plain loops, written apart from v10lib.rule (test: equal in float64)."""
    n = len(q)

    def z(xs):
        mu = sum(xs) / n
        sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
        return [0.0 if sd == 0 else (x - mu) / sd for x in xs]

    def cov(a, b):
        ma, mb = sum(a) / n, sum(b) / n
        total = 0.0
        for i in range(n):
            total += (a[i] - ma) * (b[i] - mb)
        return total / (n - 1)
    gain = 0.0
    for h, other_h in (("A", "B"), ("B", "A")):
        for w, other_w in (("1", "2"), ("2", "1")):
            gain += cov(z(s[h + w]), m[other_h + other_w]) / 4
    mbar = [(m["A1"][i] + m["A2"][i] + m["B1"][i] + m["B2"][i]) / 4 for i in range(n)]
    return gain - cov(z(q), mbar)
