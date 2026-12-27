"""What happens after the main arm has switched (E10, E11, the other cached destination): measurements on its saved
states, the frozen refresh threshold, and the policies built from them."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from v9lib.common import Blocked, read_json, seed_bundle

from . import runs, spec
from .runs import Policy


def blocks(g, seed):
    """(run id, switch update, [updates where a block of 25 Cached updates ends, up to 250]) of the main arm."""
    rid = runs.seq_run_id(g, seed)
    if rid is None:
        return None, None, []
    s = runs.switch_of(g.root, rid)
    step = int(spec.load()["return"]["every"])
    return rid, s, [] if s is None else list(range(s + step, g.s.H, step))


def folder(kind, seed, rid, u):
    return f"v11/{kind}/s{seed}/{rid.split('.')[-1]}-u{u:03d}"


def _summary(g, kind, seed, rid, u):
    p = Path(g.root) / folder(kind, seed, rid, u) / "summary.json"
    return read_json(p) if p.is_file() else None


def probe(g, seed, rid, u):
    from v10lib import rule
    r = _summary(g, "probe", seed, rid, u)
    return r if r is not None and r["rule_sha256"] == rule.load_rule()[1] else None


def trained_between(root, rid, lo, hi):
    """The distinct prompts a run trained on in updates (lo, hi], first use first."""
    from switching.common import read_jsonl
    rows = {}
    for p in sorted((Path(root) / "runs" / rid / "attempts").glob("*/updates.jsonl")):
        for r in read_jsonl(p):
            rows[r["completed_updates"]] = r
    out = []
    for u in range(lo + 1, hi + 1):
        if u not in rows:
            return None
        out += rows[u]["train_ids"]
    return list(dict.fromkeys(out))


def rate_groups(g, seed, rid, u):
    """{"selected": prompts of the last 25 updates, "uniform": an even sample of the pool} at a block end."""
    r = spec.load()["refresh"]
    chosen = trained_between(g.root, rid, u - int(r["every"]), u)
    if chosen is None:
        raise Blocked(f"the update log of {rid} does not cover updates up to {u}")
    pool = seed_bundle(g.cohort, seed, g.s.loc)["candidate_ids"]
    rng = np.random.default_rng([20261227, seed, u])
    even = [str(i) for i in rng.choice(pool, min(int(r["uniform_sample"]), len(pool)), replace=False)]
    return {"selected": chosen, "uniform": even}


def initial_rates(g, seed):
    data = seed_bundle(g.cohort, seed, g.s.loc)
    return {i: float(np.mean(v)) for i, v in data["cached_rewards"].items()}


def drift(g, seed, rid, u):
    """Mean |current rate - initial rate| over the distinct prompts of the last block (and over the even sample)."""
    r = _summary(g, "rates", seed, rid, u)
    if r is None:
        return None
    p0 = initial_rates(g, seed)
    mean = lambda ids: float(np.mean([abs(r["rate"][i] - p0[i]) for i in ids]))  # noqa: E731
    from .split import spearman
    even = r["groups"]["uniform"]
    q = spearman([-abs(r["rate"][i] - 0.5) for i in even], [-abs(p0[i] - 0.5) for i in even])
    return {"update": u, "selected": mean(r["groups"]["selected"]), "uniform": mean(even), "q_rank_correlation": q,
            "seconds": runs.measured_seconds(Path(g.root) / folder("rates", seed, rid, u)),
            "prompts": len(r["rate"]), "selected_prompts": len(r["groups"]["selected"])}


def threshold():
    """75th percentile of the block drifts after the switch on the DEV paths; written once when all are measured."""
    r = spec.load()["refresh"]

    def make():
        values, used = [], []
        from v9lib import env
        for cohort in env.BANK_COHORTS:
            g = runs.group("DEV", cohort)
            for seed in g.seeds:
                rid, s, us = blocks(g, seed)
                if rid is None:
                    raise Blocked(f"the refresh threshold waits for the DEV runs of S3 ({cohort} seed {seed})")
                for u in us:
                    d = drift(g, seed, rid, u)
                    if d is None:
                        raise Blocked(f"the refresh threshold waits for the success rates of {cohort} seed {seed} at {u}")
                    values.append(d["selected"])
                    used.append([cohort, seed, u])
        if not values:
            raise Blocked("no DEV run of S3 has switched before update 250: no block to take the threshold from")
        return {"threshold": float(np.percentile(values, r["percentile"])), "percentile": r["percentile"],
                "blocks": len(values), "used": used, "spec_sha256": spec.sha()}
    return runs.frozen(runs.frozen_dir() / "refresh.json", make)


def return_update(g, seed, rid, us):
    """(update of the second consecutive D > 0 or None, updates probed until then); Blocked while a probe is missing."""
    before = False
    for k, u in enumerate(us):
        r = probe(g, seed, rid, u)
        if r is None:
            raise Blocked(f"waiting for D on the Cached path at update {u}")
        now = r["check"]["D"] > 0
        if before and now:
            return u, us[:k + 1]
        before = now
    return None, us


def refresh_update(g, seed, rid, us):
    """(update where the drift has been above the threshold for two blocks or None, blocks measured until then)."""
    r, limit, count = spec.load()["refresh"], threshold()["threshold"], 0
    for k, u in enumerate(us):
        d = drift(g, seed, rid, u)
        if d is None:
            raise Blocked(f"waiting for the success rates at update {u}")
        count = count + 1 if d["selected"] > limit else 0
        if count >= int(r["consecutive"]):
            return u, us[:k + 1]
    return None, us


# policy name -> (role arm, selector after the fork, V8 method)
FORKS = {"REV": ("rev", "on_continued"), "REF": ("ref", "bank_srrefresh_t{u:03d}"),
         "S3 refresh at switch": ("refresh_at_switch", "bank_srrefresh_t{u:03d}"),
         "S3 mixed difficulty": ("mixed_difficulty", "bank_sr_t{u:03d}"),
         "F50 refresh": ("f50_refresh", "bank_srrefresh_t{u:03d}")}


def fork(g, seed, name):
    """(base Policy, fork update or None, charges, note). None: the policy never leaves its base run."""
    if name == "F50 refresh":
        base = runs.policy(g, seed, "F50")
        if base.why:
            raise Blocked(base.why)
        return base, base.switch + int(spec.load()["refresh"]["fixed_after"]), [], None
    base = runs.policy(g, seed, "S3")
    if base.why:
        raise Blocked(base.why)
    rid, s, us = blocks(g, seed)
    if s is None:
        return base, None, [], "S3 never switched in this seed"
    if name in ("S3 refresh at switch", "S3 mixed difficulty"):
        return base, s, [], None
    if name in ("REV", "REV monitor"):
        at, seen = return_update(g, seed, rid, us)
        if name == "REV monitor":
            at, seen = None, us
        # the pass at the return is the first pass of the Alignment branch and is paid there
        paid = [(u, runs.measured_seconds(Path(g.root) / folder("probe", seed, rid, u))) for u in seen if u != at]
        return base, at, paid, None if at else "D was never positive at two checks in a row"
    at, seen = refresh_update(g, seed, rid, us)
    paid = [(u, _selected_seconds(g, seed, rid, u)) for u in seen]
    return base, at, paid, None if at else "the drift never stayed above the threshold for two blocks"


def _selected_seconds(g, seed, rid, u):
    """The trigger needs the rates of the selected prompts only: its share of the measured time."""
    d = drift(g, seed, rid, u)
    return None if d is None or d["seconds"] is None else d["seconds"] * d["selected_prompts"] / d["prompts"]


def policy(g, seed, name):
    try:
        base, at, paid, note = fork(g, seed, name)
    except Blocked as exc:
        return Policy(why=str(exc))
    if at is None:
        return Policy(list(base.segments), [*base.charges, *paid], base.switch, base.online, note=note)
    arm = FORKS[name][0] + (f"_{g.stress}" if g.stress else "")
    rid = runs.lookup(g.root, g.cohort, ("v11_f13" if g.stress else "v11_f5",), seed, arm, start=at)
    if rid is None:
        return Policy(why=f"no finished branch from update {at}")
    head = [(r, i, lo, min(hi, at), f, c) for r, i, lo, hi, f, c in base.segments if lo < at]
    return Policy([*head, (g.root, rid, at, g.s.H, None, False)], [*base.charges, *paid], base.switch, note=f"fork at {at}")
