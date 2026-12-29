"""2026-12-16 revision stages (audit: v9/AUDIT-2026-12-16.md, design: v9/DESIGN-REVISION-2026-12-16.md).

Every stage here has a new name, role and run ids; no earlier stage, task id, run id or result file changes.

x25  (planner in stages.py) X12 on `mathrest`: 500 MATH test problems outside MATH-500, the training pool.
x26  Equal compute, two corrections, evaluation of recorded states plus short budget extensions:
       sym    X2 budget B (mean Staged cost): Staged continued past 275 with budget cap B exactly as X2 continues
              SR. X2 scored a Staged seed whose cost at 275 was below B at 275 while SR used all of B.
       cache  V8 budget B with the one-time reward-cache cost of the seed inside B for the arms that read the cache
              (SR, Staged): they are scored at the last saved state whose cost is within B - cache; Alignment at B.
x27  Phase controls from the initial model, OLMo-3 MATH seeds 5-9. Every earlier arm shares the Alignment prefix
     0-25, so X13, X14 and X21 changed one 25-update block. Here the phase before tau0 is the whole difference:
       sr0                 SR from update 0 to 275
       random0_then_sr     Random 0 -> tau0, then SR to 275
       sr0_then_alignment  SR 0 -> tau0 (the sr0 run's snapshot), then Alignment to 275
     against Staged (Alignment 0 -> tau0, then SR; X1), Alignment and SR of the same seed.
x28  Published online baselines with their own data flow, OLMo-3 MATH seeds 5-9, from the shared update-25 prefix:
       dapo_reuse  DAPO dynamic sampling, the scanned rollouts are the trained ones (V8 method dynreuse_early)
       mopps       MoPPS, Beta(1,1), Thompson top-k at 0.5, feedback from the training rollouts (mopps_early)
     X9 (cache rebuilt from the whole pool every 25 updates) and X11 (filter rollouts thrown away) stay as measured.

x27 and x28 keep a snapshot every 25 updates; their held-out reward at each of those updates is a `late` evaluation
item (same spec as eval-final). collect writes x25_bench.tex, x26_budget.tex, x27_phase.tex, x28_baselines.tex and,
for every stage of V9, revision_train_rewards.csv (training-batch reward per 25-update window of every run) and
revision_heldout_rewards.csv (held-out reward of every evaluation item, measured or not). The two are never mixed.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import env
from .common import (Blocked, bank, cfg, ensure_locator, eval_item, frozen_tau, is_complete, item, read_json, run_state,
                     v8c, v9c)

INITIAL = {"kind": "initial", "completed_update": 0, "sha256": None, "path": None, "run_id": None}
DONE = ("completed_horizon", "completed_budget")
SEEDS = [5, 6, 7, 8, 9]


def _guard(stage, cohorts, fn, part=None):
    """One cohort's precondition or error never hides the other cohorts or the other part of the stage."""
    out = []
    key = f"{part}.all" if part else "all"
    for cohort in cohorts:
        try:
            out += fn(cohort)
        except Blocked as exc:
            out.append(item(stage, cohort, key, "blocked", str(exc), part=part))
        except Exception as exc:  # noqa: BLE001
            out.append(item(stage, cohort, key, "blocked", f"planning error: {type(exc).__name__}: {exc}", part=part))
    return out


def _tau_or_blocked(stage, cohorts):
    try:
        return frozen_tau(), None
    except Blocked as exc:
        return None, [item(stage, c, "all", "blocked", str(exc)) for c in cohorts]


def _train(stage, cohort, key, task, **extra):
    st = run_state(v9c(cohort), task["run_id"])
    note = f"previous attempt {st}; resumes" if st and st.startswith("failed") else None
    return item(stage, cohort, key + ".train", "ready", note, task=task, **extra)


# ================================================================ x26
def x26_items():
    tau, blocked = _tau_or_blocked("x26", sorted(set(env.X26_SYM_COHORTS) | set(env.X26_CACHE_COHORTS)))
    if blocked:
        return blocked
    return (_guard("x26", env.X26_SYM_COHORTS, lambda c: _x26_sym(c, tau), "sym")
            + _guard("x26", env.X26_CACHE_COHORTS, lambda c: _x26_cache(c, tau), "cache"))


def _x26_sym(cohort, tau):
    """Staged at the X2 budget, continued past 275 like the X2 SR arm (same task construction as stages._x2_cohort
    with t = tau). A seed whose Staged cost reaches B before 275 keeps the X2 endpoint."""
    from switching import matrix as mx
    from switching.budget import select_endpoint
    loc = ensure_locator(cohort)
    bp = v9c(cohort) / "frozen" / "budget.json"
    if not bp.is_file():
        raise Blocked("the X2 budget of this cohort is not frozen yet (stage x2 freezes it)")
    B = read_json(bp)["value"]
    c = cfg(cohort)
    H = c["training"]["matched_update_endpoint"]
    root, src = v9c(cohort), v8c(cohort)
    out = []
    for seed in c["seeds"]["training"]:
        key, extra = f"s{seed}.staged_ext@B", dict(seed=seed, arm="staged_ext", part="sym")
        try:
            b = bank(cohort, seed)
        except Exception as exc:  # noqa: BLE001
            out.append(item("x26", cohort, key, "blocked", f"V8 bank unreadable: {exc}", **extra))
            continue
        man = b.branches.get(("sr", tau))
        if b.traj is None or man is None or man["status"] not in DONE:
            out.append(item("x26", cohort, key, "blocked", f"waiting for V8 branch bank_sr_t{tau:03d}", **extra))
            continue
        be = b.budget_endpoint("fixed_sr", tau, man, B, include_check=False)
        ep = be.get("endpoint")
        if be["status"] not in ("selected", "capped_at_horizon") or ep is None:
            out.append(item("x26", cohort, key, "blocked", f"budget endpoint {be['status']}", **extra))
            continue
        if ep["completed_update"] < H:
            ev = eval_item("x26", cohort, src, ep["run_id"], ep["completed_update"], key + ".eval", loc=loc)
            ev.update(extra, endpoint_update=ep["completed_update"], cost=ep["cumulative_cost"],
                      note="cost reaches B before 275 (the X2 endpoint)")
            out.append(ev)
            continue
        snap = mx.parent_from_snapshot(src, man["run_id"], H)
        offset = b.composed("fixed_sr", tau, man, include_check=False, upto=H)["continuation_algorithm"]
        own = mx.snapshot_index(src, man["run_id"]).get(H, {}).get("own_continuation_gpu_seconds")
        if snap is None or offset is None or own is None:
            out.append(item("x26", cohort, key, "blocked", "V8 branch has no 275 snapshot or an unmeasured cost", **extra))
            continue
        task = mx.train_task(c, role="v9_x26", seed=seed, method_id=f"bank_sr_t{tau:03d}", parent=snap, horizon=H,
                             stage="x26-extension", budget_cap=B, cost_offset=offset,
                             extra={"initial_selector": "sr", "policy": {"policy": "never"},
                                    "extension_of": man["run_id"], "v9_budget_sha": B})
        task["est_update_gpu_seconds"] = own / max(1, H - man["task"]["parent"]["completed_update"])
        if offset + task["est_update_gpu_seconds"] > B:
            ev = eval_item("x26", cohort, src, man["run_id"], H, key + ".eval", loc=loc)
            ev.update(extra, endpoint_update=H, cost=offset, note="no update past 275 fits in B")
            out.append(ev)
            continue
        if not is_complete(root, task["run_id"]):
            out.append(_train("x26", cohort, key, task, **extra))
            continue
        rows = [{"completed_update": H, "cumulative_cost": offset, "run_id": man["run_id"], "root": "v8"}]
        for u, s in mx.snapshot_index(root, task["run_id"]).items():
            if u > H:
                o = s.get("own_continuation_gpu_seconds")
                rows.append({"completed_update": u, "run_id": task["run_id"], "root": "v9",
                             "cumulative_cost": None if o is None else offset + o})
        sel = select_endpoint(rows, B)
        if sel["status"] != "selected":
            out.append(item("x26", cohort, key, "blocked", f"budget endpoint {sel['status']}", **extra))
            continue
        ep = sel["endpoint"]
        ev = eval_item("x26", cohort, src if ep["root"] == "v8" else root, ep["run_id"], ep["completed_update"],
                       key + ".eval", loc=loc)
        ev.update(extra, endpoint_update=ep["completed_update"], cost=ep["cumulative_cost"])
        out += [item("x26", cohort, key + ".train", "done", run_id=task["run_id"], **extra), ev]
    return out


CACHE_BUDGET_RULE = ("V9 X26: the frozen V8 budget B of the cohort minus the seed's one-time reward-cache generation "
                     "cost (build_cache receipts), for the arms that read the cache (SR, Staged); Alignment keeps B. "
                     "Cost files only; no evaluation file is read.")


def x26_cache_budget(cohort):
    """v9/<cohort>/frozen/x26_cache_budget.json, written once when every seed has a complete cache receipt."""
    from switching.common import utc_now, write_once_json
    from . import costs
    path = v9c(cohort) / "frozen" / "x26_cache_budget.json"
    if path.is_file():
        return read_json(path)
    bp = v8c(cohort) / "frozen" / "budget.json"
    if not bp.is_file():
        raise Blocked("V8 budget of this cohort is not frozen")
    B = read_json(bp)["value"]
    seeds, missing = {}, []
    for seed in cfg(cohort)["seeds"]["training"]:
        _, cache, detail = costs.receipts(cohort, seed)
        if cache is None:
            missing.append(f"seed {seed}: {detail.get('status')}")
        elif cache >= B:
            raise Blocked(f"seed {seed}: the cache cost ({cache:.0f} GPU-s) is not below B ({B:.0f} GPU-s)")
        else:
            seeds[str(seed)] = {"cache_gpu_seconds": cache, "budget_gpu_seconds": B - cache}
    if missing:
        raise Blocked("reward-cache cost receipt missing (" + "; ".join(missing) + ")")
    rec = {"rule": CACHE_BUDGET_RULE, "v8_budget_gpu_seconds": B, "source": str(bp), "seeds": seeds}
    try:
        write_once_json(path, dict(rec, frozen_at=utc_now()))
    except ValueError:
        pass  # another node froze it between the check and the write: its file is the record
    return read_json(path)


def _x26_cache(cohort, tau):
    from .stages import _x10_endpoint
    loc = ensure_locator(cohort)
    rec = x26_cache_budget(cohort)
    B = rec["v8_budget_gpu_seconds"]
    c = cfg(cohort)
    P = c["training"]["prefix_updates"]
    out = []
    for seed in c["seeds"]["training"]:
        try:
            b = bank(cohort, seed)
        except Exception as exc:  # noqa: BLE001
            out.append(item("x26", cohort, f"s{seed}.cache", "blocked", f"V8 bank unreadable: {exc}", seed=seed))
            continue
        mine = rec["seeds"][str(seed)]
        for arm, family, t, man, budget in (
                ("alignment", "on_continued", None, None, B),
                ("sr", "fixed_sr", P, b.branches.get(("sr", P)), mine["budget_gpu_seconds"]),
                ("staged", "fixed_sr", tau, b.branches.get(("sr", tau)), mine["budget_gpu_seconds"])):
            extra = dict(seed=seed, arm=arm, part="cache", tau=t, budget_gpu_seconds=budget,
                         cache_gpu_seconds=0.0 if arm == "alignment" else mine["cache_gpu_seconds"])
            out += _x10_endpoint(cohort, c, b, loc, budget, family, t, man, f"s{seed}.{arm}@B-cache", extra,
                                 stage="x26", role="v9_x26")
    return out


# ================================================================ x27, x28: training with 25-update records
def _curve(stage, cohort, root, loc, segs, key, P, H, **extra):
    """Held-out reward (eval-final spec) of the retained snapshots P+25 ... H-25 of an arm; `segs` = [(run_id, lo,
    hi)], the run that holds each update in (lo, hi]. Late: taken only when no other stage has ready work."""
    from switching import matrix as mx
    out = []
    for u in range(P + 25, H, 25):
        k = f"{key}.u{u:03d}.eval"
        seg = next((s for s in segs if s[0] and s[1] < u <= s[2]), None)
        if seg is None or not mx.snapshot_index(root, seg[0]).get(u):
            out.append(item(stage, cohort, k, "blocked", f"waiting for the snapshot at update {u}", update=u, late=True,
                            curve=True, **extra))
            continue
        ev = eval_item(stage, cohort, root, seg[0], u, k, loc=loc)
        ev.update(extra, update=u, run_id=seg[0], late=True, curve=True)
        out.append(ev)
    return out


def _run_then_eval(stage, cohort, root, loc, task, H, key, **extra):
    """[train item] or [train done, eval-final item]; the items carry run_id for the cost and record files."""
    if not is_complete(root, task["run_id"]):
        return [_train(stage, cohort, key, task, run_id=task["run_id"], **extra)]
    ev = eval_item(stage, cohort, root, task["run_id"], H, key + ".eval", loc=loc)
    ev.update(extra, run_id=task["run_id"])
    return [item(stage, cohort, key + ".train", "done", run_id=task["run_id"], **extra), ev]


def x27_items():
    tau, blocked = _tau_or_blocked("x27", [env.X27_COHORT])
    return blocked or _guard("x27", [env.X27_COHORT], lambda c: _x27_cohort(c, tau))


def x27_runs(cohort, tau, seed):
    """{name: task or None} of one seed. random0 stops at tau0 (its only use is the branch point)."""
    from switching import matrix as mx
    from switching.cluster import ClusterLocator
    c = cfg(cohort)
    root = v9c(cohort)
    H = c["training"]["matched_update_endpoint"]
    k = ClusterLocator(root, c).interval
    mk = lambda mid, parent, horizon, **kw: mx.train_task(  # noqa: E731
        c, role="v9_x27", seed=seed, method_id=mid, parent=parent, horizon=horizon, stage="x27-phase", interval=k, **kw)
    runs = {"sr0": mk("sr_early", INITIAL, H), "random0": mk("uniform_early", INITIAL, tau)}
    for name, src, mid in (("random0_then_sr", "random0", f"bank_sr_t{tau:03d}"),
                           ("sr0_then_alignment", "sr0", "on_continued")):
        snap = mx.parent_from_snapshot(root, runs[src]["run_id"], tau)
        runs[name] = None if snap is None else mk(mid, snap, H, deps=[runs[src]["run_id"]])
    return runs


X27_SOURCE = {"random0_then_sr": "random0", "sr0_then_alignment": "sr0"}


def _x27_cohort(cohort, tau):
    loc = ensure_locator(cohort)
    c = cfg(cohort)
    root = v9c(cohort)
    H = c["training"]["matched_update_endpoint"]
    out, late = [], []
    for seed in c["seeds"]["training"]:
        if str(seed) not in loc["seeds"]:
            out.append(item("x27", cohort, f"s{seed}", "blocked", "seed not in the V9 locator", seed=seed))
            continue
        runs = x27_runs(cohort, tau, seed)
        r0 = runs["random0"]
        if is_complete(root, r0["run_id"]):
            out.append(item("x27", cohort, f"s{seed}.random0.train", "done", run_id=r0["run_id"], seed=seed, arm="random0"))
        else:
            out.append(_train("x27", cohort, f"s{seed}.random0", r0, run_id=r0["run_id"], seed=seed, arm="random0"))
        for arm in ("sr0", "random0_then_sr", "sr0_then_alignment"):
            key, task = f"s{seed}.{arm}", runs[arm]
            if task is None:
                out.append(item("x27", cohort, key, "blocked",
                                f"waiting for the {X27_SOURCE[arm]} run to reach update {tau}", seed=seed, arm=arm))
            else:
                out += _run_then_eval("x27", cohort, root, loc, task, H, key, seed=seed, arm=arm)
            src = runs[X27_SOURCE[arm]]["run_id"] if arm in X27_SOURCE else None
            segs = [(src, 0, tau), (task and task["run_id"], tau, H)] if src else [(task["run_id"], 0, H)]
            late += _curve("x27", cohort, root, loc, segs, key, 0, H, seed=seed, arm=arm)
    return out + late


def x28_items():
    tau, blocked = _tau_or_blocked("x28", [env.X28_COHORT])
    return blocked or _guard("x28", [env.X28_COHORT], _x28_cohort)


def _x28_cohort(cohort):
    from switching import matrix as mx
    from switching.cluster import ClusterLocator
    loc = ensure_locator(cohort)
    c = cfg(cohort)
    root = v9c(cohort)
    P, H = c["training"]["prefix_updates"], c["training"]["matched_update_endpoint"]
    cl = ClusterLocator(root, c)
    out, late = [], []
    for seed in c["seeds"]["training"]:
        try:
            prefix = cl.prefix(seed)
        except Exception:  # noqa: BLE001 - no prefix recorded for this seed yet
            out += [item("x28", cohort, f"s{seed}.{arm}", "blocked", "waiting for the V8 prefix of this seed",
                         seed=seed, arm=arm) for arm in env.X28_ARMS]
            continue
        for arm, mid in env.X28_ARMS.items():
            task = mx.train_task(c, role="v9_x28", seed=seed, method_id=mid, parent=prefix, horizon=H,
                                 stage="x28-baseline", interval=cl.interval)
            out += _run_then_eval("x28", cohort, root, loc, task, H, f"s{seed}.{arm}", seed=seed, arm=arm)
            late += _curve("x28", cohort, root, loc, [(task["run_id"], P, H)], f"s{seed}.{arm}", P, H, seed=seed, arm=arm)
    return out + late


# ================================================================ records every 25 updates (all V9 stages)
def _run_root(cohort, run_id):
    for root in (v9c(cohort), v8c(cohort)):
        if (root / "runs" / run_id).is_dir():
            return root
    return None


def training_curve_rows(items_by_stage):
    """Training-batch reward of every run a V9 item names: the reward at each 25th update of the run and the mean
    over the 25 updates before it (x23_x24.curve_rows); a run with no recorded reward gets one status=unmeasured
    row. One block per run, not per arm: an arm made of two runs (trajectory + branch) appears as its runs."""
    from switching import matrix as mx
    from .x23_x24 import batch_rewards, curve_rows
    rows, seen = [], set()
    for stage, items in items_by_stage.items():
        for it in items:
            rid = it.get("run_id") or (it.get("task") or {}).get("run_id")
            if not rid or it.get("seed") is None or (it["cohort"], rid) in seen:
                continue
            if (it.get("task") or {}).get("kind") not in (None, "train"):
                continue
            root = _run_root(it["cohort"], rid)
            if root is None:
                continue
            seen.add((it["cohort"], rid))
            task = (mx.manifest(root, rid) or {}).get("task") or {}
            label = dict(stage=stage, cohort=it["cohort"], seed=it["seed"], arm=it.get("arm"), run_id=rid,
                         method_id=task.get("method_id"), run_root="v8" if root == v8c(it["cohort"]) else "v9")
            per = batch_rewards(root, rid)
            lo = (task.get("parent") or {}).get("completed_update")
            if not per or lo is None:
                rows.append({**label, "update": None, "measure": "training_batch_reward", "status": "unmeasured",
                             "window_updates": 25, "window_updates_recorded": 0})
                continue
            hi = max(per)
            rows += curve_rows(root, [(rid, lo, hi)], lo - lo % 25, hi + (-hi) % 25, **label)
    # runs no item names (budget extensions of X2, X10 and X15, prefixes of the fresh seeds): every run folder of the
    # V9 root is exported, under the stage name its task carries
    for cohort in env.X1_COHORTS:
        root = v9c(cohort)
        for mp in sorted((root / "runs").glob("*/manifest.json")) if (root / "runs").is_dir() else []:
            try:
                man = read_json(mp)
            except (OSError, ValueError):
                continue
            rid = man.get("run_id") or mp.parent.name
            if (cohort, rid) in seen:
                continue
            seen.add((cohort, rid))
            task = man.get("task") or {}
            label = dict(stage=str(task.get("stage") or task.get("role") or "run"), cohort=cohort,
                         seed=man.get("training_seed"), arm=None, run_id=rid, method_id=task.get("method_id"),
                         run_root="v9")
            per = batch_rewards(root, rid)
            lo = (task.get("parent") or {}).get("completed_update")
            if not per or lo is None:
                rows.append({**label, "update": None, "measure": "training_batch_reward", "status": "unmeasured",
                             "window_updates": 25, "window_updates_recorded": 0})
                continue
            hi = max(per)
            rows += curve_rows(root, [(rid, lo, hi)], lo - lo % 25, hi + (-hi) % 25, **label)
    return rows


def heldout_rows(items_by_stage):
    """Held-out (final split) reward of every evaluation item of every V9 stage: measured, or unmeasured with the
    reason. Benchmark items (x12, x25) are a different measure and are not listed here."""
    rows = []
    for stage, items in items_by_stage.items():
        if stage in ("x12", "x25"):
            continue
        for it in items:
            if not str(it["key"]).endswith(".eval") or it.get("seed") is None:
                continue
            H = cfg(it["cohort"])["training"]["matched_update_endpoint"]
            done = it["state"] == "done"
            rows.append({"stage": stage, "cohort": it["cohort"], "seed": it["seed"], "arm": it.get("arm"),
                         "key": it["key"], "update": it.get("update") or it.get("endpoint_update") or H,
                         "measure": ("heldout_final_split_reward_32_responses" if stage == "x20"
                                     else "heldout_final_split_reward_8_responses"),
                         "reward_fraction": it.get("value") if done else None,
                         "status": "measured" if done else "unmeasured",
                         "reason": None if done else (it.get("reason") or it["state"]),
                         "run_id": it.get("run_id") or (it.get("snapshot") or {}).get("run_id"),
                         "eval_file": it.get("eval_file")})
    return rows


TRAIN_FIELDS = ["stage", "cohort", "seed", "arm", "run_id", "method_id", "run_root", "update", "measure",
                "reward_at_update", "window_mean", "window_updates_recorded", "window_updates", "status"]
HELD_FIELDS = ["stage", "cohort", "seed", "arm", "key", "update", "measure", "reward_fraction", "status", "reason",
               "run_id", "eval_file"]


# ================================================================ collect
def _vals(items, arm, *, part=None, seeds=SEEDS):
    """({seed: reward}, {seed: item}) from the done eval-final items of an arm (curve items excluded)."""
    v, meta = {s: None for s in seeds}, {s: None for s in seeds}
    for it in items:
        if (it.get("arm") == arm and it.get("seed") in v and str(it["key"]).endswith(".eval") and it["state"] == "done"
                and not it.get("curve") and (part is None or it.get("part") == part)):
            v[it["seed"]], meta[it["seed"]] = it.get("value"), it
    return v, meta


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs and all(x is not None for x in xs) else None


def _family(contrasts):
    """Holm step-down over a family of paired contrasts (paired-t p from the per-seed differences). A contrast that is not
    measured yet counts as p = 1: the adjusted values are for the whole family from the first one on."""
    from .reviewer import holm, paired_p
    names = [n for n, r in contrasts.items() if r.get("status") == "measured"]
    ps = []
    for n in names:
        d = list(contrasts[n]["per_seed_delta_pp"].values())
        pt, pf = paired_p(d)
        contrasts[n]["p_t"], contrasts[n]["p_signflip"] = pt, pf
        ps.append(pt)
    for n, h in zip(names, holm(ps + [1.0] * (len(contrasts) - len(names)))):
        contrasts[n]["p_t_holm"] = h
    return {"members": list(contrasts), "measured": names,
            "complete": len(names) == len(contrasts)}


def _p(r):
    if r.get("status") != "measured" or r.get("p_t") is None:
        return "--"
    h = r.get("p_t_holm")
    return f"{r['p_t']:.3f}" + ("" if h is None else f" ({h:.3f})")


def x25_tables(items):
    from . import bench
    from .collect import NAMES, PREAMBLE, _complete_mean, contrast, fmt_delta, fmt_pct, pct
    arms = ("random", "alignment", "sr", "staged", "dynamic_sampling")
    out = {}
    lines = [PREAMBLE, "% X25: MATH test problems outside MATH-500 (the training pool), update 275, seeds 5--9, 4 "
             "responses per question, mean reward (\\%) over questions and responses; contrasts paired over seeds. "
             "Questions = count after the bundle-overlap filter and the gold self-check.",
             "\\begin{tabular}{llrrrrrll}", "\\toprule",
             "Cohort & Questions & Random & Alignment & SR & Staged & Dyn. & Staged $-$ Alignment & Staged $-$ SR \\\\",
             "\\midrule"]
    for cohort in env.X25_COHORTS:
        mine = [i for i in items if i["cohort"] == cohort]
        if not mine:
            continue
        out[cohort] = {}
        for suite in bench.X25_SUITES[bench.cohort_kind(cohort)]:
            v = {a: {s: None for s in SEEDS} for a in arms}
            n_q = None
            for i in mine:
                if i.get("suite") == suite and i["state"] == "done" and i.get("seed") in SEEDS and i.get("arm") in v:
                    v[i["arm"]][i["seed"]] = i.get("value")
                    if i.get("result_file") and n_q is None:
                        n_q = read_json(i["result_file"]).get("n_questions")
            res = {"per_seed": v, "means": {a: _complete_mean(x) for a, x in v.items()}, "n_questions": n_q}
            for b in ("alignment", "sr", "random", "dynamic_sampling"):
                res[f"staged_minus_{b}"] = contrast(v["staged"], v[b], SEEDS, f"Staged - {b}")
            out[cohort][suite] = res
            cells = [("--" if a == "dynamic_sampling" and cohort not in env.X11_COHORTS
                      else fmt_pct(pct(res["means"][a]), "X25")) for a in arms]
            lines.append(f"{NAMES[cohort]} & {'--' if n_q is None else n_q} & " + " & ".join(cells)
                         + f" & {fmt_delta(res['staged_minus_alignment'], 'X25')} & "
                           f"{fmt_delta(res['staged_minus_sr'], 'X25')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    from .collect import suite_count_lines
    lines += suite_count_lines(out, env.X25_COHORTS)
    return out, "\n".join(lines)


def x26_tables(x2_items, items):
    from .collect import NAMES, PREAMBLE, contrast, fmt_delta, fmt_pct, pct
    out = {"sym": {}, "cache": {}}
    h = lambda x: "\\pending{X26}" if x is None else f"{x / 3600:.2f}"  # noqa: E731
    u = lambda x: "\\pending{X26}" if x is None else f"{x:.0f}"  # noqa: E731
    lines = [PREAMBLE, "% X26 (a): X2 budget B (mean Staged cost), Staged continued past 275 with budget cap B as X2 "
             "continues SR; the X2 rows are repeated for reference. Paired over seeds 5--9.",
             "\\begin{tabular}{llrrr}", "\\toprule", "Cohort & Arm & Reward (\\%) & Mean update & Mean cost (GPU-h) \\\\",
             "\\midrule"]
    for cohort in env.X26_SYM_COHORTS:
        new = [i for i in items if i["cohort"] == cohort and i.get("part") == "sym"]
        old = [i for i in x2_items if i["cohort"] == cohort]
        v, meta = {}, {}
        v["staged_ext"], meta["staged_ext"] = _vals(new, "staged_ext")
        for a in ("sr", "alignment", "staged"):
            v[a], meta[a] = _vals(old, a)
        res = {"per_seed": v, "means": {a: _mean(x.values()) for a, x in v.items()},
               "mean_update": {a: _mean((m or {}).get("endpoint_update") for m in meta[a].values()) for a in v},
               "mean_cost_gpu_seconds": {a: _mean((m or {}).get("cost") for m in meta[a].values()) for a in v},
               "contrasts": {"staged_ext_minus_sr": contrast(v["staged_ext"], v["sr"], SEEDS, "Staged(ext)@B - SR@B"),
                             "staged_ext_minus_alignment": contrast(v["staged_ext"], v["alignment"], SEEDS,
                                                                    "Staged(ext)@B - Alignment@B"),
                             "staged_ext_minus_staged_x2": contrast(v["staged_ext"], v["staged"], SEEDS,
                                                                    "Staged(ext)@B - Staged@B (X2)")}}
        out["sym"][cohort] = res
        for a, name in (("staged_ext", "Staged, continued to $B$"), ("staged", "Staged @$B$ (X2)"), ("sr", "SR @$B$ (X2)"),
                        ("alignment", "Alignment @$B$ (X2)")):
            lines.append(f"{NAMES[cohort]} & {name} & {fmt_pct(pct(res['means'][a]), 'X26')} & "
                         f"{u(res['mean_update'][a])} & {h(res['mean_cost_gpu_seconds'][a])} \\\\")
        for k, name in (("staged_ext_minus_sr", "Staged(cont.) $-$ SR"),
                        ("staged_ext_minus_alignment", "Staged(cont.) $-$ Alignment"),
                        ("staged_ext_minus_staged_x2", "Staged(cont.) $-$ Staged (X2)")):
            lines.append(f" & \\quad {name} & \\multicolumn{{3}}{{l}}{{{fmt_delta(res['contrasts'][k], 'X26')}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "",
              "% X26 (b): V8 budget B with the one-time reward-cache cost inside B for SR and Staged (they are scored at "
              "the last saved state whose cost is within B minus the seed's cache cost); Alignment at B. Cost column = "
              "algorithm cost at the endpoint plus the cache cost of the arm.",
              "\\begin{tabular}{llrrr}", "\\toprule",
              "Cohort & Arm & Reward (\\%) & Mean update & Mean cost incl. cache (GPU-h) \\\\", "\\midrule"]
    for cohort in env.X26_CACHE_COHORTS:
        mine = [i for i in items if i["cohort"] == cohort and i.get("part") == "cache"]
        if not any(i.get("arm") for i in mine):
            reason = next((i.get("reason") for i in mine), "not planned")
            out["cache"][cohort] = {"status": reason}
            lines.append(f"% {cohort}: {reason}")
            continue
        v, meta = {}, {}
        for a in ("alignment", "sr", "staged"):
            v[a], meta[a] = _vals(mine, a)
        total = lambda m: None if m is None or m.get("cost") is None else m["cost"] + (m.get("cache_gpu_seconds") or 0.0)  # noqa: E731
        res = {"per_seed": v, "means": {a: _mean(x.values()) for a, x in v.items()},
               "mean_update": {a: _mean((m or {}).get("endpoint_update") for m in meta[a].values()) for a in v},
               "mean_cost_with_cache_gpu_seconds": {a: _mean(total(m) for m in meta[a].values()) for a in v},
               "mean_cache_gpu_seconds": _mean((m or {}).get("cache_gpu_seconds") for m in meta["sr"].values()),
               "contrasts": {"staged_minus_alignment": contrast(v["staged"], v["alignment"], SEEDS, "Staged - Alignment"),
                             "staged_minus_sr": contrast(v["staged"], v["sr"], SEEDS, "Staged - SR"),
                             "sr_minus_alignment": contrast(v["sr"], v["alignment"], SEEDS, "SR - Alignment")}}
        res["holm_family"] = _family(res["contrasts"])
        out["cache"][cohort] = res
        for a, name in (("alignment", "Alignment @$B$"), ("sr", "SR @$B-$cache"), ("staged", "Staged @$B-$cache")):
            lines.append(f"{NAMES[cohort]} & {name} & {fmt_pct(pct(res['means'][a]), 'X26')} & "
                         f"{u(res['mean_update'][a])} & {h(res['mean_cost_with_cache_gpu_seconds'][a])} \\\\")
        for k, name in (("staged_minus_alignment", "Staged $-$ Alignment"), ("staged_minus_sr", "Staged $-$ SR"),
                        ("sr_minus_alignment", "SR $-$ Alignment")):
            lines.append(f" & \\quad {name} & \\multicolumn{{3}}{{l}}{{{fmt_delta(res['contrasts'][k], 'X26')}; "
                         f"$p$ (Holm) {_p(res['contrasts'][k])}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return out, "\n".join(lines)


def x27_tables(x1, items):
    from .collect import NAMES, PREAMBLE, contrast, fmt_delta, fmt_pct, pct
    cohort = env.X27_COHORT
    mine = [i for i in items if i["cohort"] == cohort]
    old = (x1.get(cohort) or {}).get("per_seed") or {}
    v = {a: old.get(a, {s: None for s in SEEDS}) for a in ("staged", "sr", "alignment", "random")}
    for a in ("sr0", "random0_then_sr", "sr0_then_alignment"):
        v[a], _ = _vals(mine, a)
    pairs = (("staged", "random0_then_sr"), ("staged", "sr0"), ("staged", "sr0_then_alignment"),
             ("random0_then_sr", "sr0"), ("sr", "sr0"), ("sr0_then_alignment", "alignment"))
    con = {f"{a}_minus_{b}": contrast(v[a], v[b], SEEDS, f"{a} - {b}") for a, b in pairs}
    primary = {k: con[k] for k in ("staged_minus_random0_then_sr", "staged_minus_sr0", "staged_minus_sr0_then_alignment")}
    res = {"per_seed": v, "means": {a: _mean(x.values()) for a, x in v.items()}, "contrasts": con,
           "holm_family": _family(primary)}
    names = {"staged": "Staged (Alignment 0--$\\tau_0$, then SR; X1)", "sr": "SR (Alignment 0--25, then SR; X1)",
             "alignment": "Alignment (X1)", "random": "Random (Alignment 0--25, then Random; X1)",
             "sr0": "SR from update 0", "random0_then_sr": "Random 0--$\\tau_0$, then SR",
             "sr0_then_alignment": "SR 0--$\\tau_0$, then Alignment"}
    lines = [PREAMBLE, f"% X27: phase controls from the initial model, {NAMES[cohort]}, update 275, seeds 5--9. "
             "p = two-sided paired-t p; in parentheses Holm-adjusted over the three Staged contrasts.",
             "\\begin{tabular}{lr}", "\\toprule", "Arm or contrast & Value \\\\", "\\midrule"]
    for a in ("staged", "sr0", "random0_then_sr", "sr0_then_alignment", "sr", "alignment", "random"):
        lines.append(f"{names[a]}, mean reward (\\%) & {fmt_pct(pct(res['means'][a]), 'X27')} \\\\")
    lines.append("\\midrule")
    for a, b in pairs:
        r = con[f"{a}_minus_{b}"]
        lines.append(f"{a.replace('_', ' ')} $-$ {b.replace('_', ' ')} & {fmt_delta(r, 'X27')}; $p$ {_p(r)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return res, "\n".join(lines)


def update_records(root, run_id):
    """{completed update: full per-update record} of a finished run (history.jsonl, written when the run ends;
    the attempts' updates.jsonl keep only the batch and its mean reward)."""
    from switching.common import read_jsonl
    p = Path(root) / "runs" / (run_id or "") / "history.jsonl"
    return {int(r["completed_updates"]): r for r in read_jsonl(p) if r.get("completed_updates") is not None} \
        if run_id and p.is_file() else {}


def phase_seconds(root, run_id, *, phase=None, source_phase=None, lo=None, hi=None):
    """GPU-seconds of the surviving lineage of a run booked under a ledger phase (exclusive stages) or under a
    meter phase name; None when the run has no events or one of the matching events has no measured cost."""
    from switching.runner import run_events
    rdir = Path(root) / "runs" / (run_id or "")
    if not run_id or not rdir.is_dir():
        return None
    total, seen = 0.0, False
    for e in run_events(rdir, lineage=True):
        u = e.get("completed_update")
        if u is not None and ((lo is not None and u < lo) or (hi is not None and u >= hi)):
            continue
        if phase is not None and not (e.get("phase") == phase and e.get("attribution") == "exclusive_stage"):
            continue
        if source_phase is not None and not (e.get("source_phase") == source_phase
                                             and e.get("attribution") != "exclusive_stage"):
            continue
        if e.get("gpu_seconds") is None:
            return None
        total, seen = total + e["gpu_seconds"], True
    return total if seen else None


def x28_tables(x1, items, costs):
    from . import costs as cost_mod
    from .collect import NAMES, PREAMBLE, contrast, fmt_delta, fmt_pct, pct
    cohort = env.X28_COHORT
    root = v9c(cohort)
    H = cfg(cohort)["training"]["matched_update_endpoint"]
    mine = [i for i in items if i["cohort"] == cohort]
    old = (x1.get(cohort) or {}).get("per_seed") or {}
    v = {a: old.get(a, {s: None for s in SEEDS}) for a in ("staged", "sr", "alignment", "random")}
    meta = {}
    for a in env.X28_ARMS:
        v[a], meta[a] = _vals(mine, a)
    con = {}
    for a in env.X28_ARMS:
        for x, y in (("staged", a), (a, "random"), (a, "sr"), (a, "alignment")):
            con[f"{x}_minus_{y}"] = contrast(v[x], v[y], SEEDS, f"{x} - {y}")
    primary = {k: con[k] for k in (f"staged_minus_{a}" for a in env.X28_ARMS)}
    cost, check = {}, {}
    for a, key in (("dapo_reuse", "rollout_reuse"), ("mopps", "posterior_sampling")):
        per, same, n = {}, 0, 0
        for s in SEEDS:
            rid = (meta[a][s] or {}).get("run_id")
            alg = cost_mod.run_cost(root, rid, hi=H) if rid else None
            if a == "dapo_reuse":
                rep = phase_seconds(root, rid, phase="train_rollout", hi=H) if rid else None
                per[s] = {"algorithm": alg, "repeated_generation": rep,
                          "without_repeated_generation": None if alg is None or rep is None else alg - rep}
            else:
                pre = phase_seconds(root, rid, source_phase="rollout_preview", hi=H) if rid else None
                per[s] = {"algorithm": alg, "preview_outside_algorithm": pre}
            for r in update_records(root, rid).values() if rid else ():
                if key in r:
                    n += 1
                    same += bool(r[key].get("same_rollouts"))
        cost[a] = {k: _mean(p[k] for p in per.values()) for k in next(iter(per.values()))}
        check[a] = {"updates_recorded": n, "updates_with_identical_rollouts": same}
    inc = {a: _mean(((costs.get(cohort, {}).get(s) or {}).get("incremental") or {}).get(a) for s in SEEDS)
           for a in ("alignment", "sr", "staged", "random")}
    res = {"per_seed": v, "means": {a: _mean(x.values()) for a, x in v.items()}, "contrasts": con,
           "holm_family": _family(primary), "cost_gpu_seconds": {**cost, **{a: {"algorithm": c} for a, c in inc.items()}},
           "rollout_reuse_check": check}
    h = lambda x: "\\pending{X28}" if x is None else f"{x / 3600:.2f}"  # noqa: E731
    g = lambda x: "not timed separately" if x is None else f"{x / 3600:.2f}"  # noqa: E731
    lines = [PREAMBLE, f"% X28: published online baselines, {NAMES[cohort]}, update 275, seeds 5--9, from the shared "
             "update-25 prefix. DAPO = dynamic sampling, scanned rollouts are the trained ones (cost column: the "
             "measured algorithm cost of the run, scan + training; the run generates the trained rollouts a second "
             "time, that share is in the comment line below when the backend timed it). "
             "MoPPS = Beta(1,1), Thompson top-4 of 64 at 0.5, feedback from the training rollouts (cost column: "
             "training only; the second pass that reads the rollouts is outside the algorithm cost). "
             "p in parentheses: Holm over the two Staged contrasts.",
             "\\begin{tabular}{lrr}", "\\toprule", "Arm & Mean reward (\\%) & Incremental GPU-h \\\\", "\\midrule",
             f"DAPO dynamic sampling (reused rollouts) & {fmt_pct(pct(res['means']['dapo_reuse']), 'X28')} & "
             f"{h(cost['dapo_reuse']['algorithm'])} \\\\",
             f"MoPPS & {fmt_pct(pct(res['means']['mopps']), 'X28')} & {h(cost['mopps']['algorithm'])} \\\\"]
    for a in ("staged", "sr", "alignment", "random"):
        lines.append(f"{a.capitalize() if a != 'sr' else 'SR'} (X1) & {fmt_pct(pct(res['means'][a]), 'X28')} & {h(inc[a])} \\\\")
    lines.append("\\midrule")
    for k, r in con.items():
        a, b = k.split("_minus_")
        lines.append(f"{a.replace('_', ' ')} $-$ {b.replace('_', ' ')} & \\multicolumn{{2}}{{l}}"
                     f"{{{fmt_delta(r, 'X28')}; $p$ {_p(r)}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    for a in env.X28_ARMS:
        c = check[a]
        lines.append(f"% {a}: {c['updates_with_identical_rollouts']} of {c['updates_recorded']} recorded updates trained "
                     "on rollouts identical to the ones read before the update"
                     + (f"; repeated generation inside the cost column, GPU-h: {g(cost[a]['repeated_generation'])}"
                        if a == "dapo_reuse"
                        else f"; second pass outside the algorithm cost, GPU-h: {g(cost[a]['preview_outside_algorithm'])}"))
    return res, "\n".join(lines) + "\n"


def write_all(items, x1, costs):
    """Files and results of the revision stages; called by collect inside its own try block."""
    from .collect import write, write_csv
    x25, x25_tex = x25_tables(items["x25"])
    x26, x26_tex = x26_tables(items["x2"], items["x26"])
    x27, x27_tex = x27_tables(x1, items["x27"])
    x28, x28_tex = x28_tables(x1, items["x28"], costs)
    files = [write("x25_bench.tex", x25_tex), write("x26_budget.tex", x26_tex), write("x27_phase.tex", x27_tex),
             write("x28_baselines.tex", x28_tex),
             write_csv("revision_train_rewards.csv", training_curve_rows(items), TRAIN_FIELDS),
             write_csv("revision_heldout_rewards.csv", heldout_rows(items), HELD_FIELDS)]
    return {"x25": x25, "x26": x26, "x27": x27, "x28": x28}, files


_ = json
