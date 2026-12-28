"""Stages f15 and f16 of switch-v11 (v11/frozen/added.json, registered 2026-12-29 before any of their runs).

f15  A, C, F50 and S3 go on from their update-275 states to update 525. S3 keeps checking when it has not switched: its
     sum continues with the D values of the first 275 updates (engine key keep_sum), so the run is the policy an
     uninterrupted S3 would be.
f16  S3 from the shared update-25 state at the two other learning rates of X24, whose runs are the controls.

Both follow the existing stages: the update-525 (or 275) evaluation first, the held-out points every 25 updates when no
other task is ready, training rewards at every update in the run's own log."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, item

from . import runs, tasks

PATH = Path(__file__).resolve().parents[1] / "frozen" / "added.json"


@lru_cache(maxsize=1)
def load():
    return json.loads(PATH.read_text())


# ================================================================ f15
def long_task(g, seed, name, p):
    """The run that continues policy `name` from update 275 to the long horizon."""
    from . import stages
    L, H = load()["long"], g.s.H
    if L["from"] != H:
        raise ValueError(f"f15 starts at update {L['from']}, the runs end at {H}")
    root, rid = p.run_at(H)
    snap = stages._snap(g, root, rid, H, f"the run of {name}")
    kw = dict(role="v11_f15", seed=seed, parent=snap, horizon=int(L["horizon"]), stage="v11-f15", interval=g.s.cl.interval)
    if name == "A":
        return tasks.train(g.s.c, arm="a_long", base="on_continued", extra={"extension_of": rid}, **kw)
    if name == "S3" and p.switch is None:
        return tasks.train(g.s.c, arm="s3_long", base="on_continued", block={"keep_sum": True}, seq=True,
                           extra={"extension_of": rid}, **kw)
    return tasks.train(g.s.c, arm=f"{name.lower()}_long", base=f"bank_sr_t{H:03d}",
                       extra={"extension_of": rid, "initial_selector": "sr", "policy": {"policy": "never"}}, **kw)


def f15_items():
    from .stages import _guard, _seeds, _train
    L = load()["long"]

    def one(g):
        def seed_items(seed):
            out = []
            for name in L["policies"]:
                key, p = f"{g.name}.s{seed}.{name}", runs.policy(g, seed, name)
                if p.why:
                    out.append(item("f15", g.cohort, key, "blocked", p.why, seed=seed, arm=name))
                    continue
                try:
                    task = long_task(g, seed, name, p)
                except Blocked as exc:
                    out.append(item("f15", g.cohort, key, "blocked", str(exc), seed=seed, arm=name))
                    continue
                out += _train("f15", g, task, key, curve=True, seed=seed, arm=name)
            return out
        return _seeds("f15", g, seed_items, L["seeds"])
    return _guard("f15", [("DEV", c) for c in L["cohorts"]], one)


# ================================================================ f16
def rate_task(g, seed, tag, rate):
    return tasks.train(g.s.c, role=f"v11_f16_{tag}", seed=seed, arm="s3", base="on_continued", parent=runs.prefix(g, seed),
                       horizon=g.s.H, stage="v11-f16", seq=True, interval=g.s.cl.interval, learning_rate_override=rate)


def f16_items():
    from .stages import _guard, _seeds, _train
    R = load()["rate"]
    if [tuple(x) for x in R["rates"]] != list(env.X24_LR):
        raise ValueError("f16 compares with X24 and needs the same learning rates")

    def one(g):
        def seed_items(seed):
            out = []
            for tag, rate in R["rates"]:
                out += _train("f16", g, rate_task(g, seed, tag, rate), f"s{seed}.{tag}.S3", curve=True, seed=seed, arm="S3", lr_tag=tag)
            return out
        return _seeds("f16", g, seed_items, R["seeds"])
    return _guard("f16", [("DEV", R["cohort"])], one)


# ================================================================ report
def _means(per_policy, seeds):
    from .analysis import avg
    return {n: avg(per_policy.get(n, {}), seeds) for n in per_policy}


def deficit(means, name):
    """Points below the better single selector (0 or more for A and C), None while a mean is missing."""
    if any(means.get(n) is None for n in ("A", "C", name)):
        return None
    return max(means["A"], means["C"]) - means[name]


def e17(res):
    from .analysis import _done, _group, final, head, num, pair_text
    L, out = load()["long"], {}
    lines = head("E17  Training length: update 525 against 275 (exploratory, f15)", L["measure"][0].upper() + L["measure"][1:]
                 + f". Seeds {L['seeds'][0]} to {L['seeds'][-1]}. S3 keeps checking after 275.")
    long = {}
    for i in _done("f15"):
        if i.get("value") is not None and i.get("arm"):
            long.setdefault((i["cohort"], i["arm"], i.get("update") or L["horizon"]), {})[i["seed"]] = 100 * i["value"]
    for c in L["cohorts"]:
        g = _group(f"DEV:{c}")
        short = {n: final(g, n, L["seeds"]) for n in L["policies"]}
        end = {n: long.get((c, n, L["horizon"]), {}) for n in L["policies"]}
        a, b = _means(short, L["seeds"]), _means(end, L["seeds"])
        row = {"at_275": short, "at_525": end, "deficit": {}}
        lines.append(f"  {c:<11} 275: " + "  ".join(f"{n} {num(x)}" for n, x in a.items()) + "   525: " + "  ".join(f"{n} {num(x)}" for n, x in b.items()))
        for n in ("S3", "F50"):
            x, y = deficit(a, n), deficit(b, n)
            row["deficit"][n] = {"275": x, "525": y, "growth": None if None in (x, y) else y - x}
            lines.append(f"      {n:<4} deficit {num(x)} -> {num(y)}, growth {num(row['deficit'][n]['growth'], sign=True)}")
        for other in ("A", "C", "F50"):
            lines.append(f"      S3 - {other:<4} at 525: {pair_text(end['S3'], end[other], L['seeds'])}")
        row["curve"] = {n: {u: v for (cc, nn, u), v in sorted(long.items(), key=str) if (cc, nn) == (c, n)} for n in L["policies"]}
        for n in L["policies"]:
            points = {u: v for u, v in sorted(row["curve"][n].items()) if set(v) >= set(L["seeds"])}
            if points:
                lines.append(f"      {n:<4} held-out mean by update: " + "  ".join(f"{u}: {sum(v[s] for s in L['seeds']) / len(L['seeds']):.2f}" for u, v in points.items()))
        out[c] = row
    res["E17"] = out
    return lines


def e18(res):
    from .analysis import _done, _done_v9, _group, avg, final, head, num, pair_text
    R, out = load()["rate"], {}
    lines = head("E18  The main rule at other learning rates (exploratory, f16)", "OLMo MATH, rate changed at update 25. A, C and the fixed times at 3e-5 and 3e-6 are the X24 runs of the same seeds.")
    g, seeds = _group(f"DEV:{R['cohort']}"), R["seeds"]
    rates = [("base", env.X24_BASE), *map(tuple, R["rates"])]
    for tag, rate in rates:
        v, switched = {}, None
        if tag == "base":
            v = {n: final(g, n, seeds) for n in ("A", "C", "S3")}
            rids = {s: runs.seq_run_id(g, s) if not getattr(g.s, "missing", False) else None for s in seeds}
        else:
            for i in _done_v9("x24"):
                n = {"alignment": "A", "sr": "C"}.get(i.get("arm"), i.get("arm"))
                if i.get("lr_tag") == tag and i.get("value") is not None and str(i["key"]).endswith(".eval") and not i.get("curve"):
                    v.setdefault(n, {})[i["seed"]] = 100 * i["value"]
            rids = {}
            for i in _done("f16"):
                if i.get("lr_tag") == tag and i.get("value") is not None and not i.get("curve"):
                    v.setdefault("S3", {})[i["seed"]] = 100 * i["value"]
                    rids[i["seed"]] = i["run_id"]
        if all(rids.get(s) for s in seeds):
            switched = {s: runs.switch_of(g.root, rids[s]) for s in seeds}
        out[tag] = {"learning_rate": rate, "rewards": v, "switch": switched}
        lines.append(f"  {rate:.0e}  " + "  ".join(f"{n} {num(avg(v.get(n, {}), seeds))}" for n in dict.fromkeys(["A", "C", *sorted(set(v) - {"S3"}), "S3"])))
        lines.append(f"      S3 - A {pair_text(v.get('S3', {}), v.get('A', {}), seeds)} | S3 - C {pair_text(v.get('S3', {}), v.get('C', {}), seeds)}")
        lines.append("      switch at update, per seed (None = never): " + (str(list(switched.values())) if switched else "pending"))
    res["E18"] = out
    return lines


def used():
    """[(group, seed, name, root, run id, lo, hi)] of the finished runs, for the record files."""
    from .analysis import _done, _group
    seen, out = set(), []
    for stage in ("f15", "f16"):
        for i in _done(stage):
            if i.get("run_id") and i["run_id"] not in seen:
                seen.add(i["run_id"])
                g = _group(f"DEV:{i['cohort']}")
                lo, hi = (load()["long"]["from"], load()["long"]["horizon"]) if stage == "f15" else (25, 275)
                out.append((g, i["seed"], f"{i['arm']} {'to 525' if stage == 'f15' else i['lr_tag']}", g.root, i["run_id"], lo, hi))
    return out
