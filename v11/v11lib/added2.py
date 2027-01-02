"""Stages f17 to f19 of switch-v11 (v11/frozen/added2.json, registered 2027-01-02 before any of their runs).

f17  Cached with rates that follow the rewards of its own training batches: from update 25 (O), and after the switch of
     S3 (S3O, a branch of the S3 run). The rollouts are those of the training step, so the selector needs no extra scoring.
f18  Alignment that draws its 4 training prompts from the 12 best at every update (A12).
f19  Knights-and-knaves puzzles (knights.py): own split and success-rate cache, every run from the initial model.

All follow the existing stages: training rewards at every update in the run's own log, held-out rewards every 25 updates."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from v9lib.common import Blocked, is_complete, item, read_json, seed_bundle

from . import runs, tasks

PATH = Path(__file__).resolve().parents[1] / "frozen" / "added2.json"
INITIAL = {"kind": "initial", "completed_update": 0, "sha256": None, "path": None, "run_id": None}


@lru_cache(maxsize=1)
def load():
    return json.loads(PATH.read_text())


def _settings(stage, key, fn):
    """Every seed of every setting of a block of added2.json, through fn(g, seed)."""
    from .stages import _guard, _seeds
    b = load()[key]
    return _guard(stage, [("DEV", c) for c in b["cohorts"]], lambda g: _seeds(stage, g, lambda seed: fn(g, seed), b["seeds"]))


# ================================================================ f17
def observed_rate():
    path = runs.frozen_dir() / "cheap_observed.json"
    if not path.is_file():
        raise Blocked("waiting for the rate f9 chooses (frozen/v11/cheap_observed.json)")
    return dict(read_json(path)["chosen"])


def observed_task(g, seed, base, parent, arm):
    return tasks.train(g.s.c, role="v11_f17", seed=seed, arm=arm, base=base, parent=parent, horizon=g.s.H, stage="v11-f17",
                       block={"batch": observed_rate()}, interval=g.s.cl.interval)


def f17_items():
    from .stages import _snap, _train

    def one(g, seed):
        out = _train("f17", g, observed_task(g, seed, f"bank_sr_t{g.s.P:03d}", runs.prefix(g, seed), "observed"), f"s{seed}.O",
                     curve=True, seed=seed, arm="O")
        p = runs.policy(g, seed, "S3")
        if p.why:
            return [*out, item("f17", g.cohort, f"s{seed}.S3O", "blocked", p.why, seed=seed, arm="S3O")]
        if p.switch is None or p.switch >= g.s.H:
            return [*out, item("f17", g.cohort, f"s{seed}.S3O", "blocked", "not needed: S3 never switched in this seed; S3O is the S3 run",
                               seed=seed, arm="S3O", gate="closed")]
        snap = _snap(g, *p.run_at(p.switch), p.switch, "the S3 run")
        return out + _train("f17", g, observed_task(g, seed, f"bank_sr_t{p.switch:03d}", snap, "s3_observed"), f"s{seed}.S3O",
                            curve=True, seed=seed, arm="S3O")
    return _settings("f17", "observed", one)


# ================================================================ f18
def f18_items():
    from .stages import _train
    top = int(load()["rotate"]["top"])

    def one(g, seed):
        task = tasks.train(g.s.c, role="v11_f18", seed=seed, arm=f"alignment_top{top:02d}", base="on_continued", parent=runs.prefix(g, seed),
                           horizon=g.s.H, stage="v11-f18", block={"rotate": {"top": top}}, interval=g.s.cl.interval)
        return _train("f18", g, task, f"s{seed}.A{top}", curve=True, seed=seed, arm=f"A{top}")
    return _settings("f18", "rotate", one)


# ================================================================ f19
def puzzles():
    """(records, candidate ids, validation ids, test ids) of the registered puzzles, the same on every node."""
    from srgc_rebuttal.build_inputs import MATH_PROMPT
    from . import knights
    k, n = load()["knights"], load()["knights"]["sizes"]
    rows = knights.make(k["puzzle_seed"], k["people"], k["per_size"])
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != k["records_sha256"]:
        raise Blocked("this Python makes other puzzles than the registered ones (added2.json, records_sha256)")
    ids = [f"knights-{i:04d}" for i in range(len(rows))]
    records = {i: {"question": r["question"], "prompt": MATH_PROMPT.format(question=r["question"]), "answer": "$\\boxed{" + r["digits"] + "}$"}
               for i, r in zip(ids, rows)}
    a, b = n["candidates"], n["candidates"] + n["validation"]
    if len(ids) != b + n["test"]:
        raise ValueError("the puzzle counts of added2.json do not add up")
    return records, ids[:a], ids[a:b], ids[b:]


def knights_bundle(g, seed, rates=None):
    """Input file of one seed. Its name holds the hash of the puzzles and of the success rates, so another cache is
    another file."""
    from switching.cache import rewards_from_means
    from switching.common import atomic_write_json, sha256_json
    k = load()["knights"]
    path = Path(g.root) / "inputs" / f"v11-knights-{'cached' if rates else 'pool'}-s{seed}-{sha256_json([k['records_sha256'], rates])[:8]}.json"
    if path.is_file():
        return path
    old = seed_bundle(g.cohort, seed, g.s.loc)
    if g.s.loc["seeds"][str(seed)].get("fake"):          # local CPU check: the toy model knows its own prompts only
        records, cand, val, test = old["records"], old["candidate_ids"], old["validation_pool_ids"], old["evaluation_ids"]
    else:
        records, cand, val, test = puzzles()
    rewards = rewards_from_means(rates, 8) if rates else {i: [0.0] * 8 for i in cand}
    atomic_write_json(path, {
        "schema": old["schema"], "records": records, "candidate_ids": cand, "validation_pool_ids": val,
        "ranking_validation_ids": val[:len(old["ranking_validation_ids"])], "evaluation_ids": test,
        "cached_rewards": {i: [int(x) for x in rewards[i]] for i in cand},
        "provenance": {"prompt_format": "training prompt of the cohort", "split": "switch-v11 f19: knights and knaves", "experiment_seed": seed,
                       "cache": "v11_rates at the initial model" if rates else "none yet",
                       "verifier": (old.get("provenance") or {}).get("verifier"), "records_sha256": sha256_json(records)}})
    return path


def knights_cache(g, pool):
    k = load()["knights"]
    ids = read_json(pool)["candidate_ids"]
    return {"kind": "v11_rates", "task_id": tasks.measure_id("v11f19c", g.cohort, k["seeds"][0], "cache", "initial", {"ids": ids, "puzzles": k["records_sha256"]}),
            "cohort_id": g.cohort, "training_seed": k["seeds"][0], "completed_update": 0, "snapshot_path": None, "snapshot_sha256": None,
            "source": {"kind": "initial model"}, "prompt_ids": ids, "groups": None, "responses": 8, "purpose": "v11-knights-cache",
            "phase": "cache_generation", "input_bundle": str(pool), "out_dir": "v11/knights/cache", "role": "rebuttal_bank"}


def mixed(rates):
    return sum(0 < r < 1 for r in rates.values())


def knights_tasks(g, seed, bundle):
    """{arm: task or None}: the four arms of the other bundles plus Random, all from one update-25 state."""
    from .stages import _four
    out = _four(g, seed, "v11_f19", "v11-f19", {}, {"input_bundle": bundle})
    out["R"] = None if out["A"] is None else tasks.train(
        g.s.c, role="v11_f19", seed=seed, arm="r", base="uniform_early", parent=out["A"]["parent"], horizon=g.s.H, stage="v11-f19", block={},
        interval=g.s.cl.interval, input_bundle=bundle)
    return out


def f19_items():
    from switching import matrix as mx
    from .stages import _guard, _measure, _seeds, _snap, _train
    k = load()["knights"]

    def one(g):
        out = [_measure("f19", g, knights_cache(g, knights_bundle(g, k["seeds"][0])), "cache")]
        if out[0]["state"] != "done":
            return [*out, item("f19", g.cohort, "all", "blocked", "waiting for the success rates of the puzzles")]
        rates = read_json(out[0]["summary"])["rate"]
        if mixed(rates) < k["min_mixed"]:
            return [*out, item("f19", g.cohort, "all", "blocked", f"not needed: {mixed(rates)} of {len(rates)} puzzles have a success rate between 0 and 1, "
                               f"{k['min_mixed']} are required", gate="closed")]

        def test(seed, arm, rid, u, ids, bundle, **extra):
            snap = _snap(g, g.root, rid, u, f"the {arm} run")
            return _measure("f19", g, {
                "kind": "v11_rates", "task_id": tasks.measure_id("v11f19e", g.cohort, seed, f"{arm}-u{u:03d}", snap["sha256"], {"n": len(ids)}),
                "cohort_id": g.cohort, "training_seed": seed, "completed_update": u, "snapshot_path": snap["path"], "snapshot_sha256": snap["sha256"],
                "source": {"run_id": rid, "arm": arm}, "prompt_ids": ids, "groups": None, "responses": 8, "purpose": "v11-knights-test",
                "phase": "evaluation", "input_bundle": bundle, "out_dir": f"v11/knights/s{seed}/{arm}-u{u:03d}", "role": "rebuttal_bank"},
                f"s{seed}.{arm}.u{u:03d}", seed=seed, arm=arm, update=u, run_id=rid, **extra)

        def seed_items(seed):
            bundle = str(knights_bundle(g, seed, rates))
            ids, found = list(read_json(bundle)["evaluation_ids"]), []
            for arm, task in knights_tasks(g, seed, bundle).items():
                if task is None:
                    found.append(item("f19", g.cohort, f"s{seed}.{arm}", "blocked", "waiting for its start state", seed=seed, arm=arm))
                    continue
                found += _train("f19", g, task, f"s{seed}.{arm}", evaluate=False, seed=seed, arm=arm)
                if not is_complete(g.root, task["run_id"]):
                    continue
                kept, last = mx.snapshot_index(g.root, task["run_id"]), task["horizon"]
                if arm != "prefix":
                    found.append(test(seed, arm, task["run_id"], last, ids, bundle))
                for u in range(task["parent"]["completed_update"] + g.s.every, last + (arm == "prefix"), g.s.every):
                    if u in kept:
                        found.append(test(seed, arm, task["run_id"], u, ids[:k["curve_prompts"]], bundle, late=True, curve=True))
            return found
        return out + _seeds("f19", g, seed_items, k["seeds"])
    return _guard("f19", [("DEV", k["cohort"])], one)


# ================================================================ report
def _values(stage):
    """{cohort: {arm: {seed: reward at the last update, percent}}} and the same by update for the curve points."""
    from .analysis import _done
    end, curve = {}, {}
    for i in _done(stage):
        v = i.get("value")
        if v is None and i.get("summary") and i.get("arm"):
            v = float(np.mean(list(read_json(i["summary"])["rate"].values())))
        if v is None or not i.get("arm"):
            continue
        if i.get("curve"):
            curve.setdefault(i["cohort"], {}).setdefault(i["arm"], {}).setdefault(i["update"], {})[i["seed"]] = 100 * v
        else:
            end.setdefault(i["cohort"], {}).setdefault(i["arm"], {})[i["seed"]] = 100 * v
    return end, curve


def _curve_lines(curve, seeds):
    out = []
    for arm, rows in sorted(curve.items()):
        full = [(u, sum(v[s] for s in seeds) / len(seeds)) for u, v in sorted(rows.items()) if set(v) >= set(seeds)]
        if full:
            out.append(f"      {arm:<4} held-out mean by update: " + "  ".join(f"{u}: {x:.2f}" for u, x in full))
    return out


def _table(key, stage, arms, pairs, extra=None):
    """Lines and values of a stage whose arms are compared with the saved policies of the same seeds."""
    from .analysis import _group, avg, final, num, pair_text
    b, (end, curve), out, lines = load()[key], _values(stage), {}, []
    for c in b["cohorts"]:
        g, seeds = _group(f"DEV:{c}"), b["seeds"]
        v = {**{n: final(g, n, seeds) for n in ("A", "C", "S3")}, **{n: dict(end.get(c, {}).get(n, {})) for n in arms}}
        if extra:
            extra(g, v)
        lines.append(f"  {c:<11} " + "  ".join(f"{n} {num(avg(x, seeds))}" for n, x in v.items()))
        lines += [f"      {a:<4}- {d:<4} {pair_text(v[a], v[d], seeds)}" for a, d in pairs]
        lines += _curve_lines(curve.get(c, {}), seeds)
        out[c] = {"rewards": v, "curve": curve.get(c, {})}
    return lines, out


def e19(res):
    from .analysis import head, policy

    def never(g, v):                            # a seed whose S3 run never switched: S3O is that run
        for s in load()["observed"]["seeds"]:
            p = policy(g, s, "S3")
            if s not in v["S3O"] and not p.why and p.switch is None and s in v["S3"]:
                v["S3O"][s] = v["S3"][s]
    lines, res["E19"] = _table("observed", "f17", ("O", "S3O"), (("O", "C"), ("S3O", "S3"), ("S3", "O")), never)
    try:
        rate = observed_rate()["rate"]
    except Blocked:
        rate = "pending"
    return head("E19  Rates that follow the training rewards (exploratory, f17)", f"O = Cached from update 25 with observed rates, S3O = S3, then observed rates after its switch. Rate {rate}, chosen by f9 "
                "on validation prompts of OLMo MATH seeds 5 and 6, which are two of the five seeds here.") + lines


def e20(res):
    from .analysis import head
    top = f"A{load()['rotate']['top']}"
    lines, res["E20"] = _table("rotate", "f18", (top,), ((top, "A"), (top, "C"), ("S3", top)))
    return head("E20  Alignment with changing prompts (exploratory, f18)", f"{top} trains on 4 of its {top[1:]} best prompts, drawn anew at every update. Scoring passes as in A.") + lines


def e21(res):
    from .analysis import _done, _group, _PLANS, avg, head, num, pair_text
    k = load()["knights"]
    L = head("E21  Knights-and-knaves puzzles (exploratory, f19)", f"OLMo, {k['sizes']['candidates']} candidates, own success-rate cache, every run from the initial model. Mean of 8 responses on "
             f"{k['sizes']['test']} test puzzles; curve points on the first {k['curve_prompts']}.")
    cache = next((i for i in _done("f19") if i["key"] == "cache"), None)
    closed = next((i["reason"] for i in _PLANS.get("all f19", ()) if i.get("gate") == "closed"), None)
    out = {"mixed": None, "closed": closed}
    if cache:
        rates = read_json(cache["summary"])["rate"]
        out.update(mixed=mixed(rates), initial=100 * float(np.mean(list(rates.values()))))
        L.append(f"  initial model: mean success rate {out['initial']:.2f}, {out['mixed']} of {len(rates)} candidates between 0 and 1")
    if closed:
        L.append(f"  {closed}")
    end, curve = _values("f19")
    v = {n: end.get(k["cohort"], {}).get(n, {}) for n in k["policies"]}
    L.append("  " + "  ".join(f"{n} {num(avg(x, k['seeds']))}" for n, x in v.items()))
    L += [f"      S3 - {n:<4} {pair_text(v['S3'], v[n], k['seeds'])}" for n in k["policies"] if n != "S3"]
    L += _curve_lines(curve.get(k["cohort"], {}), k["seeds"])
    rids = {i["seed"]: i["run_id"] for i in _done("f19") if i.get("arm") == "S3" and i.get("run_id")}
    root = _group(f"DEV:{k['cohort']}").root
    out["switch"] = {s: runs.switch_of(root, r) for s, r in sorted(rids.items())}
    L.append("      switch of S3 at update, per seed (None = never): " + (str(out["switch"]) if rids else "pending"))
    res["E21"] = {**out, "rewards": v, "curve": curve.get(k["cohort"], {})}
    return L


def thin(path):
    """Every second check: updates 50, 100, ..."""
    return [(u, d) for u, d in path if u % 50 == 0]


def e22(res):
    from . import rules
    from .analysis import DEV, _group, _paths, bank_reward, head, num
    L = head("E22  How much the choice of the moment matters (replay on the DEV paths, no GPU)", "Difference from S3 at update 275, pp; negative = worse than S3. thinned = S3 decides at every second check. swapped = mean over the "
             "switch times of the other seeds. The DEV paths were known when the rule was designed.")
    out = {}
    for _, c in DEV:
        g = _group(f"DEV:{c}")
        paths = {s: _paths(g.key, s, 3) for s in g.seeds}
        if any(len(p) < 10 for p in paths.values()):
            L.append(f"  {c:<11} pending")
            continue
        own = {s: rules.first(p, rules.fires_s) for s, p in paths.items()}
        half = {s: rules.first(thin(p), rules.fires_s) for s, p in paths.items()}
        at = lambda s, t: bank_reward(g, s, t)  # noqa: E731
        base = {s: at(s, own[s]) for s in g.seeds}
        slow = {s: at(s, half[s]) for s in g.seeds}
        other = {s: [at(s, own[o]) for o in g.seeds if o != s] for s in g.seeds}
        ok = None not in [*base.values(), *slow.values(), *(x for xs in other.values() for x in xs)]
        row = {"own": own, "thinned": half, "thinned_minus_own": None, "swapped_minus_own": None}
        if ok:
            row["thinned_minus_own"] = float(np.mean([slow[s] - base[s] for s in g.seeds]))
            row["swapped_minus_own"] = float(np.mean([np.mean(other[s]) - base[s] for s in g.seeds]))
        out[c] = row
        L.append(f"  {c:<11} thinned {num(row['thinned_minus_own'], sign=True)}  swapped {num(row['swapped_minus_own'], sign=True)}   "
                 f"switch {list(own.values())}, thinned {list(half.values())}")
    res["E22"] = out
    return L


def used():
    """[(group, seed, name, root, run id, lo, hi)] of the finished runs, for the record files."""
    from .analysis import _done, _group
    from switching import matrix as mx
    seen, out = set(), []
    for stage in ("f17", "f18", "f19"):
        for i in _done(stage):
            rid = i.get("run_id")
            if rid and rid not in seen:
                seen.add(rid)
                g = _group(f"DEV:{i['cohort']}")
                t = mx.manifest(g.root, rid)["task"]
                out.append((g, i["seed"], f"{i['arm']} {stage}", g.root, rid, t["parent"]["completed_update"], t["horizon"]))
    return out
