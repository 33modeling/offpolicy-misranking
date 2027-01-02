"""Planners of switch-v11 (joined to the queue in v9lib/stages.py). Stage list and purpose: v11/README.md."""

from __future__ import annotations

import copy
from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, bank, eval_file_for, eval_item, is_complete, item, measurement, read_json, seed_bundle, v9c

from . import after, runs, spec, tasks

INITIAL = {"kind": "initial", "completed_update": 0, "sha256": None, "path": None, "run_id": None}
TITLES = {"f1": "F1 Fixed-50, Two-neg, T3 and N3 on the confirmation sets",
          "f2": "F2 split and resolution of D (scoring only)",
          "f3": "F3 one- and 25-update branches from saved states",
          "f4": "F4 D and success rates after the switch (scoring only)",
          "f5": "F5 return, cache refresh, other cached destination",
          "f6": "F6 budget-aware rule",
          "f7": "F7 equal GPU time, up to 400 updates",
          "f8": "F8 25-update hold and rescoring interval",
          "f9": "F9 start at the initial model, low-cost baselines",
          "f10": "F10 external benchmarks for seq",
          "f11": "F11 MATH-500 as the test set, new pool",
          "f12": "F12 RLOO instead of GRPO",
          "f13": "F13 changed prompt mix",
          "f14": "F14 fresh seeds 15-19",
          "f15": "F15 update 525, checks going on (OLMo)",
          "f16": "F16 main rule at other learning rates (OLMo MATH)",
          "f17": "F17 rates that follow the training rewards (OLMo)",
          "f18": "F18 Alignment with changing prompts (OLMo)",
          "f19": "F19 knights-and-knaves puzzles (OLMo)"}
BUDGET_POLICIES = ("A", "C", "R", "F50", "T19", "S3", "T3", "N3", "B3", "REV", "REF")


# ---------------------------------------------------------------- shared
def _guard(stage, names, fn):
    out = []
    for name, cohort in names:
        try:
            out += fn(runs.group(name, cohort))
        except Blocked as exc:
            out.append(item(stage, cohort, name, "blocked", str(exc)))
        except Exception as exc:  # noqa: BLE001 - one setting must not stop the stage
            out.append(item(stage, cohort, name, "blocked", f"planning error: {type(exc).__name__}: {exc}"))
    return out


def names(*sets):
    return [(n, c) for n, c in runs.group_names() if n in sets]


def _snap(g, root, rid, u, what):
    from switching import matrix as mx
    snap = mx.parent_from_snapshot(root, rid, u)
    if snap is None:
        raise Blocked(f"{what} has no saved state at update {u}")
    return snap


def _train(stage, g, task, key, *, at=None, curve=False, evaluate=True, **extra):
    """Training item, then the held-out evaluation at `at` (default the task's horizon), then late curve points."""
    from v9lib.stages import _train_then_eval
    from switching import matrix as mx
    at = at or task["horizon"]
    if not evaluate:
        if is_complete(g.root, task["run_id"]):
            return [item(stage, g.cohort, key + ".train", "done", run_id=task["run_id"], **extra)]
        return _train_then_eval(stage, g.cohort, g.root, task, at, key, loc=g.s.loc, **extra)
    out = _train_then_eval(stage, g.cohort, g.root, task, at, key, loc=g.s.loc, **extra)
    if curve and is_complete(g.root, task["run_id"]):
        kept = mx.snapshot_index(g.root, task["run_id"])
        for u in range(task["parent"]["completed_update"] + g.s.every, at, g.s.every):
            if u in kept:
                ev = eval_item(stage, g.cohort, g.root, task["run_id"], u, f"{key}.curve{u:03d}", loc=g.s.loc)
                ev.update(extra, run_id=task["run_id"], update=u, late=True, curve=True)
                out.append(ev)
    return out


def _seeds(stage, g, fn, seeds=None):
    out = []
    for seed in seeds or g.seeds:
        try:
            out += fn(seed)
        except Blocked as exc:
            out.append(item(stage, g.cohort, f"{g.name}.s{seed}", "blocked", str(exc), seed=seed))
    return out


def _measure(stage, g, task, key, *, one_folder=False, **extra):
    """one_folder: the readers of this result know only its plain folder, so with another task's result in it the
    measurement is not repeated elsewhere: it is blocked and named."""
    plain = task
    try:
        task, path, note = measurement(g.root, task)
        if path is not None and task["kind"] in ("v11_rates", "v11_grams"):
            from v9lib.completion import v11_complete
            if not v11_complete(path.parent, task):
                return item(stage, g.cohort, key, "ready", "incomplete V11 output, resume", task=task, **extra)
    except (ValueError, OSError) as exc:
        return item(stage, g.cohort, key, "blocked", str(exc), **extra)
    if note and one_folder:
        if (Path(g.root) / plain["out_dir"] / "summary.json").is_file():
            return item(stage, g.cohort, key, "blocked", note, **extra)
        task, path, note = plain, None, None
    if path is not None:
        return item(stage, g.cohort, key, "done", note, summary=str(path), **extra)
    return item(stage, g.cohort, key, "ready", note, task=task, **extra)


def _dev_eval(stage, g, root, rid, u, key, responses, purpose, **extra):
    """Reward on the 50 validation prompts no scoring pass uses."""
    from switching import matrix as mx
    c = copy.deepcopy(g.s.c)
    c["evaluation"]["dev"].update(responses=responses, seed_purpose=purpose)
    seed = mx.manifest(root, rid)["training_seed"]
    found = mx.eval_tasks(c, seed_bundle(g.cohort, seed, g.s.loc), root, [rid], split="dev", updates={u})
    if not found:
        return item(stage, g.cohort, key, "blocked", f"run {rid} has no saved state at update {u}", **extra)
    f = eval_file_for(g.cohort, found[0])
    if f is not None:
        return item(stage, g.cohort, key, "done", value=read_json(f)["reward_fraction"], eval_file=str(f), **extra)
    return item(stage, g.cohort, key, "ready", task=found[0], **extra)


# ---------------------------------------------------------------- f1, f6: online arms of the confirmation
def _online(g, seed, arm, stage):
    role = f"v11_{stage}"
    kw = dict(role=role, seed=seed, parent=runs.prefix(g, seed), horizon=g.s.H, stage=f"v11-{stage}", interval=g.s.cl.interval)
    if arm == "T19":
        return tasks.train(g.s.c, arm="srgc_current", base="srgc_current", **kw)
    block = {"rule": spec.load()["arms"][arm.lower()]["rule"]}
    if arm == "B3":
        block["kappa"] = round(runs.kappa(g.cohort)["kappa"], 6)
    return tasks.train(g.s.c, arm=arm.lower(), base="on_continued", block=block, seq=True, **kw)


def f1_items():
    def one(g):
        def seed_items(seed):
            out = []
            for arm in ("T19", "T3", "N3"):
                out += _train("f1", g, _online(g, seed, arm, "f1"), f"{g.name}.s{seed}.{arm}", curve=arm != "N3", seed=seed, arm=arm)
            t = int(spec.load()["fixed_time"])
            if g.name == "CONF-S" and runs.lookup(g.root, g.cohort, ("test",), seed, f"fixed_sr_t{t:03d}"):
                return out                       # X4 / X23 already hold Fixed-50 on these seeds
            old = runs.lookup(g.root, g.cohort, ("v9_x1",), seed, f"bank_sr_t{t:03d}", start=t)
            run, key = runs.alignment_run(g, seed), f"{g.name}.s{seed}.F50"
            if old:
                return out
            if run is None:
                return [*out, item("f1", g.cohort, key, "blocked", "waiting for the Alignment run of this seed", seed=seed, arm="F50")]
            from switching import matrix as mx
            task = mx.train_task(g.s.c, role="v11_f1", seed=seed, method_id=f"bank_sr_t{t:03d}", stage="v11-f1",
                                 parent=_snap(g, *run, t, "the Alignment run"), horizon=g.s.H, interval=g.s.cl.interval)
            return out + _train("f1", g, task, key, curve=True, seed=seed, arm="F50")
        return _seeds("f1", g, seed_items)
    return _guard("f1", names("CONF-S", "CONF-M"), one)


def f6_items():
    return _guard("f6", names("DEV", "CONF-S", "CONF-M"), lambda g: _seeds(
        "f6", g, lambda seed: _train("f6", g, _online(g, seed, "B3", "f6"), f"{g.name}.s{seed}.B3", seed=seed, arm="B3")))


# ---------------------------------------------------------------- f2: raw per-response measurement
def _gram_task(g, seed, u, snap, wide):
    s, w = spec.load()["split"], spec.load()["wide"]
    dim = 4096
    body = {"candidates": w["candidates"] if wide else 40, "dims": w["dims"] if wide else [dim],
            "candidate_responses": s["candidate_responses"], "validation_responses": s["validation_responses"],
            "assignments": s["assignments"], "exact_prompts": w["exact_prompts"] if wide else 0,
            "wide": {k: w[k] for k in ("n", "responses", "validation", "dims")} if wide else None}
    name = f"{'wide' if wide else 'split'}-u{u:03d}"
    return {"kind": "v11_grams", "task_id": tasks.measure_id("v11f2", g.cohort, seed, name, snap["sha256"], body),
            "cohort_id": g.cohort, "training_seed": seed, "completed_update": u, "snapshot_path": snap["path"],
            "snapshot_sha256": snap["sha256"], "source": {"run_id": snap.get("run_id")}, "role": "rebuttal_bank",
            "out_dir": f"v11/split/s{seed}/{name}", **body}


def _dev_state(g, seed, u):
    from v9lib.stages import _prefix_state
    b = bank(g.cohort, seed)
    if u == g.s.P:
        snap, _, _ = _prefix_state("f2", g.cohort, seed, g.s.loc, b, g.s.P)
        if snap is None:
            raise Blocked("the update-25 state of this seed is not saved")
        return snap
    run = runs.alignment_run(g, seed)
    if run is None:
        raise Blocked("no finished Alignment trajectory for this seed")
    return _snap(g, *run, u, "the Alignment trajectory")


def f2_items():
    s, w = spec.load()["split"], spec.load()["wide"]

    def one(g):
        def seed_items(seed):
            plan = {u: False for u in s["updates"]}
            if seed in w["seeds"]:
                plan.update({u: True for u in w["updates"]})        # the wide measurement holds the narrow one
            return [_measure("f2", g, _gram_task(g, seed, u, _dev_state(g, seed, u), wide), f"s{seed}.u{u:03d}", seed=seed, update=u)
                    for u, wide in sorted(plan.items())]
        return _seeds("f2", g, seed_items)
    return _guard("f2", names("DEV"), one)


# ---------------------------------------------------------------- f3: branches
def branch_runs(g, seed, u):
    """{(arm, steps): (root, run id or None, task or None)} of the four states after a branch at update u."""
    from switching import matrix as mx
    run = runs.alignment_run(g, seed)
    if run is None:
        raise Blocked("no finished Alignment trajectory for this seed")
    out, snap = {}, None
    man = bank(g.cohort, seed).branches.get(("sr", u))
    for steps in spec.load()["branch"]["steps"]:
        at = u + steps
        for arm, method in (("A", "on_continued"), ("C", f"bank_sr_t{u:03d}")):
            old = run[1] if arm == "A" else man["run_id"] if man and man["status"] in runs.DONE else None
            if old and at in mx.snapshot_index(run[0], old):
                out[arm, steps] = (run[0], old, None)
                continue
            snap = snap or ({**runs.prefix(g, seed)} if u == g.s.P else _snap(g, *run, u, "the Alignment trajectory"))
            task = mx.train_task(g.s.c, role="v11_f3", seed=seed, method_id=method, parent=snap, horizon=at,
                                 stage="v11-f3", interval=g.s.cl.interval)
            out[arm, steps] = (g.root, task["run_id"], task)
    return out


def f3_items():
    b = spec.load()["branch"]

    def one(g):
        def seed_items(seed):
            out = []
            for u in b["updates"]:
                for (arm, steps), (root, rid, task) in branch_runs(g, seed, u).items():
                    key = f"s{seed}.u{u:03d}.{arm}{steps}"
                    extra = dict(seed=seed, update=u, arm=arm, steps=steps)
                    if task is not None and not is_complete(root, rid):
                        out.append(item("f3", g.cohort, key + ".train", "ready", task=task, **extra))
                        continue
                    if task is not None:
                        out.append(item("f3", g.cohort, key + ".train", "done", run_id=rid, **extra))
                    out.append(_dev_eval("f3", g, root, rid, u + steps, key + ".eval", b["eval_responses"], "v11-branch", **extra))
            return out
        return _seeds("f3", g, seed_items)
    return _guard("f3", names("DEV"), one)


# ---------------------------------------------------------------- f4: after the switch
def _stress_block(g):
    return {"arm": g.stress, "spec_sha256": spec.sha(), "stress": spec.load()["stress"]["windows"][g.stress]} if g.stress else None


def _after_measures(stage, g, seed):
    from v10lib import rule
    rid, s, us = after.blocks(g, seed)
    label = f"{g.name}.s{seed}"
    if rid is None:
        return [item(stage, g.cohort, f"{label}.after", "blocked", "waiting for the S3 run of this seed", seed=seed)]
    if s is None:
        return [item(stage, g.cohort, f"{label}.after", "blocked", "not needed: S3 never switched in this seed", seed=seed, gate="closed")]
    out = []
    for u in us:
        snap = _snap(g, g.root, rid, u, "the S3 run")
        block = _stress_block(g)
        body = {"rule": rule.load_rule()[1], "stress": block}
        common = {"cohort_id": g.cohort, "training_seed": seed, "completed_update": u, "snapshot_path": snap["path"],
                  "snapshot_sha256": snap["sha256"], "source": {"kind": "s3_run", "run_id": rid}, "role": "rebuttal_bank"}
        probe = {"kind": "v10_score", "task_id": tasks.measure_id("v11f4d", g.cohort, seed, f"{g.name}-u{u:03d}", snap["sha256"], body),
                 "which": "cached", "rule_sha256": body["rule"], "out_dir": after.folder("probe", seed, rid, u), **common}
        if block:
            probe["v11"] = block
        out.append(_measure(stage, g, probe, f"{label}.D.u{u:03d}", one_folder=True, seed=seed, update=u))
        groups = after.rate_groups(g, seed, rid, u)
        ids = list(dict.fromkeys([*groups["selected"], *groups["uniform"]]))
        out.append(_measure(stage, g, {
            "kind": "v11_rates", "task_id": tasks.measure_id("v11f4r", g.cohort, seed, f"{g.name}-u{u:03d}", snap["sha256"], {"ids": ids}),
            "prompt_ids": ids, "groups": groups, "responses": 8, "purpose": "v11-rates",
            "out_dir": after.folder("rates", seed, rid, u), **common}, f"{label}.rates.u{u:03d}", one_folder=True, seed=seed, update=u))
    return out


def _initial_cache(g):
    """A second, independent 8-response cache of the initial model: sampling noise without any training."""
    seed = g.seeds[0]
    ids = list(seed_bundle(g.cohort, seed, g.s.loc)["candidate_ids"])
    return _measure("f4", g, {
        "kind": "v11_rates", "task_id": tasks.measure_id("v11f4i", g.cohort, seed, "initial", "initial", {"n": len(ids)}),
        "cohort_id": g.cohort, "training_seed": seed, "completed_update": 0, "snapshot_path": None, "snapshot_sha256": None,
        "source": {"kind": "initial model"}, "prompt_ids": ids, "groups": {"uniform": ids}, "responses": 8,
        "purpose": "v11-second-initial-cache", "out_dir": "v11/initial-cache", "role": "rebuttal_bank"}, "initial.cache", seed=seed)


def f4_items():
    def one(g):
        first = [_initial_cache(g)] if g.name != "CONF-S" else []
        return first + _seeds("f4", g, lambda seed: _after_measures("f4", g, seed))
    return _guard("f4", names("DEV", "CONF-S", "CONF-M"), one)


# ---------------------------------------------------------------- f5: policies that leave S3 after its switch
def _fork_items(stage, g, seed, name):
    arm, method = after.FORKS[name]
    arm += f"_{g.stress}" if g.stress else ""
    key = f"{g.name}.s{seed}.{arm}"
    try:
        base, at, _, note = after.fork(g, seed, name)
    except Blocked as exc:
        return [item(stage, g.cohort, key, "blocked", str(exc), seed=seed, arm=name)]
    if at is None or at >= g.s.H:
        return [item(stage, g.cohort, key, "blocked", f"not needed: {note or 'the update lies after the last one'}; the policy "
                     "is the S3 run plus its measurements", seed=seed, arm=name, gate="closed")]
    snap = runs.snapshot(base, at)
    if snap is None:
        raise Blocked(f"the run of {name} has no saved state at update {at}")
    block = {"stress": spec.load()["stress"]["windows"][g.stress]} if g.stress else {}
    if name == "S3 mixed difficulty":
        block["batch"] = {"kind": "difficulty"}
    task = tasks.train(g.s.c, role="v11_f13" if g.stress else "v11_f5", seed=seed, arm=arm, base=method.format(u=at), parent=snap,
                       horizon=g.s.H, stage=f"v11-{stage}", block=block, interval=g.s.cl.interval)
    return _train(stage, g, task, key, curve=True, seed=seed, arm=name)


def f5_items():
    def one(g):
        def seed_items(seed):
            out = []
            for name in after.FORKS:
                if g.name != "DEV" and name in ("S3 refresh at switch", "F50 refresh", "S3 mixed difficulty"):
                    continue                     # controls of the design: development settings only
                out += _fork_items("f5", g, seed, name)
            return out
        return _seeds("f5", g, seed_items)
    return _guard("f5", names("DEV", "CONF-S", "CONF-M"), one)


# ---------------------------------------------------------------- f7: equal GPU time
def budget(g):
    def make():
        costs = {}
        for seed in g.seeds:
            p = runs.policy(g, seed, "T19")
            if p.why:
                raise Blocked(f"the budget waits for T19 of seed {seed}: {p.why}")
            c = runs.cost(p, g.s.H)
            if c is None:
                raise Blocked(f"the budget needs the measured cost of T19, seed {seed}")
            costs[str(seed)] = c
        return {"value": sum(costs.values()) / len(costs), "unit": "gpu_seconds", "seeds": costs, "policy": "T19",
                "scope": "from the shared update-25 state to update 275", "spec_sha256": spec.sha()}
    return runs.frozen(v9c(g.cohort) / "frozen" / f"v11_budget_{g.name}.json", make)


def extension(g, seed, name, p, B):
    """Task that continues a policy from update 275 in its last mode until B is spent or update 400."""
    H, top = g.s.H, max(spec.load()["budget"]["multiples"]) * B
    used, before = runs.cost(p, H), runs.cost(p, H - g.s.every)
    if used is None or before is None:
        raise Blocked(f"the cost of {name} is not measured")
    per_update = (used - before) / g.s.every
    if used + per_update > top:
        return None
    root, rid = p.run_at(H)
    returned = bool(name == "REV" and p.note and p.note.startswith("fork at"))
    # an online rule that never switched, and REV / REF on such an S3 run, are still Alignment at update 275
    aligned = name == "A" or returned or (name in ("T19", "S3", "T3", "N3", "B3", "REV", "REF") and p.switch is None)
    snap = _snap(g, root, rid, H, f"the run of {name}")
    if name == "R":
        base, extra = "uniform_early", {}
    elif aligned:
        base, extra = "on_continued", {}
    else:
        base, extra = f"bank_sr_t{H:03d}", {"initial_selector": "sr", "policy": {"policy": "never"}}
    block = {"keep_cache": True} if name == "REF" and p.note and p.note.startswith("fork at") else None
    task = tasks.train(g.s.c, role="v11_f7", seed=seed, arm=base, base=base, parent=snap, horizon=spec.load()["budget"]["cap"],
                       stage="v11-f7", block=block, interval=g.s.cl.interval, budget_cap=top, cost_offset=used,
                       extra={**extra, "extension_of": rid, "v9_budget_sha": top})
    task["est_update_gpu_seconds"] = per_update
    return task


def budget_rows(g, seed, name, p, B):
    """([(update, cost, root, run id)] at every saved 25th update, extension task or None)."""
    from switching import matrix as mx
    rows = []
    for u in range(g.s.P, g.s.H + 1, g.s.every):
        run = p.run_at(u)
        if run is not None and u in mx.snapshot_index(*run):
            rows.append((u, runs.cost(p, u), *run))
    ext = extension(g, seed, name, p, B)
    if ext is not None and is_complete(g.root, ext["run_id"]):
        base = runs.cost(p, g.s.H)
        for u in sorted(mx.snapshot_index(g.root, ext["run_id"])):
            if u > g.s.H and u % g.s.every == 0:
                own = runs.segment_cost(g.root, ext["run_id"], u)
                rows.append((u, None if own is None else base + own, g.root, ext["run_id"]))
    return rows, ext


def endpoint(rows, limit):
    """The last evaluated state whose cost is at most the limit (an equal cost counts)."""
    ok = [r for r in rows if r[1] is not None and r[1] <= limit]
    return max(ok, key=lambda r: r[0]) if ok else None


def f7_items():
    def one(g):
        B = budget(g)["value"]

        def seed_items(seed):
            out = []
            for name in BUDGET_POLICIES:
                key = f"{g.name}.s{seed}.{name}"
                p = runs.policy(g, seed, name)
                if p.why:
                    out.append(item("f7", g.cohort, key, "blocked", p.why, seed=seed, arm=name))
                    continue
                try:
                    rows, ext = budget_rows(g, seed, name, p, B)
                except Blocked as exc:
                    out.append(item("f7", g.cohort, key, "blocked", str(exc), seed=seed, arm=name))
                    continue
                if ext is not None:
                    done = is_complete(g.root, ext["run_id"])
                    out.append(item("f7", g.cohort, key + ".train", "done" if done else "ready", None if done else "same extension may serve several policies",
                                    task=None if done else ext, run_id=ext["run_id"], seed=seed, arm=name))
                    if not done:
                        continue
                for m in spec.load()["budget"]["multiples"]:
                    e = endpoint(rows, m * B)
                    k = f"{key}.x{round(100 * m):03d}"
                    if e is None:
                        out.append(item("f7", g.cohort, k, "blocked", "no saved state within this budget", seed=seed, arm=name))
                        continue
                    ev = eval_item("f7", g.cohort, e[2], e[3], e[0], k, loc=g.s.loc)
                    ev.update(seed=seed, arm=name, multiple=m, update=e[0], cost=e[1])
                    out.append(ev)
                for u, _, root, rid in rows:
                    if u > g.s.P:
                        ev = eval_item("f7", g.cohort, root, rid, u, f"{key}.curve{u:03d}", loc=g.s.loc)
                        ev.update(seed=seed, arm=name, update=u, late=True, curve=True)
                        out.append(ev)
            return out
        return _seeds("f7", g, seed_items)
    return _distinct(_guard("f7", names("DEV", "CONF-S", "CONF-M"), one))


def _distinct(items):
    """One item per task: policies that share a run share its evaluation and its extension."""
    seen, out = set(), []
    for i in items:
        t = i.get("task")
        tid = t and (t.get("task_id") or t["run_id"])
        if tid and tid in seen:
            continue
        if tid:
            seen.add(tid)
        out.append(i)
    return out


# ---------------------------------------------------------------- f8: hold and rescoring interval
def f8_items():
    h = spec.load()["hold"]

    def one(g):
        k = g.s.cl.interval

        def seed_items(seed):
            out = []
            if g.cohort not in env.X8_COHORTS:           # X8 holds these two arms for the OLMo settings
                for arm, mid in (("C25", f"sr_hold{k:03d}"), ("R25", f"uniform_hold{k:03d}")):
                    task = tasks.train(g.s.c, role="v11_f8", seed=seed, arm=mid, base=mid, parent=runs.prefix(g, seed), horizon=g.s.H,
                                       stage="v11-f8", interval=k)
                    out += _train("f8", g, task, f"s{seed}.{arm}", seed=seed, arm=arm)
            elif seed in h["seeds"]:
                run = runs.alignment_run(g, seed)
                if run is None:
                    raise Blocked("no finished Alignment trajectory for this seed")
                snap = _snap(g, *run, h["start"], "the Alignment trajectory")
                for every in h["rescoring_intervals"]:
                    check = max(25, every)
                    task = tasks.train(g.s.c, role="v11_f8", seed=seed, arm=f"alignment_every{every:03d}", base="on_continued", parent=snap,
                                       horizon=h["horizon"], stage="v11-f8", interval=k,
                                       block={"config": {"selection_interval": every, "check_interval": check, "first_check": check}},
                                       extra={"check_interval": check, "first_check": check, "monitor": False})
                    out += _train("f8", g, task, f"s{seed}.every{every:03d}", curve=True, seed=seed, arm=f"every{every}")
                for u in range(h["start"] + 25, h["horizon"] + 1, 25):
                    ev = eval_item("f8", g.cohort, *run, u, f"s{seed}.every025.u{u:03d}", loc=g.s.loc)
                    ev.update(seed=seed, arm="every25", run_id=run[1], update=u, late=u != h["horizon"])
                    out.append(ev)
            return out
        return _seeds("f8", g, seed_items)
    return _guard("f8", names("DEV"), one)


# ---------------------------------------------------------------- f9: from the initial model
def cheap_settings():
    c = spec.load()["cheap"]
    return {"observed": [{"kind": "observed", "rate": r} for r in c["observed"]["rate"]],
            "mixture": [{"kind": "mixture", "epsilon": e} for e in c["mixture"]["epsilon"]],
            "periodic": [{"kind": "periodic", "period": p} for p in c["periodic"]["period"]]}


def cheap_name(batch):
    v = next(v for k, v in batch.items() if k != "kind")
    return f"{batch['kind']}_{round(100 * v) if isinstance(v, float) else v:03d}"


def cheap_task(g, seed, batch):
    return tasks.train(g.s.c, role="v11_f9", seed=seed, arm=cheap_name(batch), base="sr_early", parent=INITIAL, horizon=g.s.H, stage="v11-f9",
                       block={"batch": batch}, interval=g.s.cl.interval)


def choose(path, options, value, what):
    """Write-once choice by mean reward on the validation prompts no pass uses; ties keep the first option."""
    def make():
        means = []
        for o in options:
            vs = value(o)
            if any(v is None for v in vs):
                raise Blocked(f"{what}: tuning runs are not finished")
            means.append(sum(vs) / len(vs))
        best = max(range(len(options)), key=lambda k: (means[k], -k))
        return {"chosen": options[best], "options": options, "means": means, "tuning_runs": sum(len(value(o)) for o in options),
                "spec_sha256": spec.sha()}
    return runs.frozen(path, make)["chosen"]


def _tuned(stage, g, task, key, seed, arm):
    if not is_complete(g.root, task["run_id"]):
        return _train(stage, g, task, key, evaluate=False, seed=seed, arm=arm)
    return [item(stage, g.cohort, key + ".train", "done", run_id=task["run_id"], seed=seed, arm=arm),
            _dev_eval(stage, g, g.root, task["run_id"], task["horizon"], key + ".tune", 8, "v11-tune", seed=seed, arm=arm)]


def _tune_value(g, task):
    if not is_complete(g.root, task["run_id"]):
        return None
    return _dev_eval("f9", g, g.root, task["run_id"], task["horizon"], "x", 8, "v11-tune").get("value")


def f9_items():
    c = spec.load()["cheap"]

    def one(g):
        def seed_items(seed):
            out = []
            for arm, mid in (("C0", "sr_early"), ("R0", "uniform_early")):
                if arm == "C0" and g.cohort == env.X27_COHORT:
                    continue                             # X27 `sr0` is this run
                task = tasks.train(g.s.c, role="v11_f9", seed=seed, arm=mid, base=mid, parent=INITIAL, horizon=g.s.H, stage="v11-f9",
                                   interval=g.s.cl.interval)
                out += _train("f9", g, task, f"s{seed}.{arm}", curve=True, seed=seed, arm=arm)
            if g.cohort not in c["cohorts"]:
                return out
            home = g if g.cohort == c["tune_cohort"] else runs.group("DEV", c["tune_cohort"])
            for kind, options in cheap_settings().items():
                if g.cohort == c["tune_cohort"] and seed in c["tune_seeds"]:
                    for b in options:
                        out += _tuned("f9", g, cheap_task(g, seed, b), f"s{seed}.{cheap_name(b)}", seed, cheap_name(b))
                try:
                    best = choose(runs.frozen_dir() / f"cheap_{kind}.json", options, lambda b: [
                        _tune_value(home, cheap_task(home, s, b)) for s in c["tune_seeds"]], kind)
                except Blocked as exc:
                    out.append(item("f9", g.cohort, f"s{seed}.{kind}", "blocked", str(exc), seed=seed, arm=kind))
                    continue
                out += _train("f9", g, cheap_task(g, seed, best), f"s{seed}.{kind}", seed=seed, arm=kind)
            return out
        return _seeds("f9", g, seed_items)
    return _distinct(_guard("f9", names("DEV"), one))


# ---------------------------------------------------------------- f10: external benchmarks
def f10_items():
    from v9lib import bench
    from v9lib.stages import _bench_items
    base = lambda cohort: [*bench.suites_for(cohort), *bench.X25_SUITES[bench.cohort_kind(cohort)]]  # noqa: E731
    plus = lambda cohort: ["humanevalplus"] if cohort.endswith("_mbpp") else []  # noqa: E731
    out = _bench_items("f10", lambda c: [*base(c), *plus(c)], sources={"e2": ("seq",), "e3": ("seq",)})
    out = _distinct(out + _bench_items("f10", plus, sources={"x1": ("random", "alignment", "sr", "staged")}))
    have = {i["cohort"] for i in out}
    return out + [item("f10", c, "all", "blocked", "waiting for the S3 runs of this setting") for c in
                  dict.fromkeys(c for _, c in runs.group_names()) if c not in have]


# ---------------------------------------------------------------- f11: MATH-500 as the test set
def standard_bundle(g, seed, rates=None):
    """Bundle of the new split: 400 candidates and 100 validation problems from the 500 stored MATH problems outside
    MATH-500 (v9/bench_data/mathrest.jsonl, part of the 12,000-problem training side of the MATH-500 split); the test
    set is MATH-500 itself. `rates`: success rates of the initial model, None for the provisional bundle."""
    import numpy as np
    from switching.cache import rewards_from_means
    from switching.common import atomic_write_json, sha256_json
    folder = Path(g.root) / "inputs"
    path = folder / f"v11-math500-{'cached' if rates else 'pool'}-s{seed}.json"
    if path.is_file():
        # the file has the split and the success rates it was made with; another split_seed or another cache is another
        # bundle and gets a file of its own
        have = read_json(path)
        ids = sorted(i for i in have["records"] if i.startswith("mathrest-"))
        cand = [ids[k] for k in np.random.default_rng(spec.load()["standard_math"]["split_seed"]).permutation(len(ids))][:400]
        want = rewards_from_means(rates, 8) if rates and set(have["candidate_ids"]) <= set(rates) else None
        if ((not ids or cand == have["candidate_ids"])
                and (not rates or want and all([int(x) for x in want[i]] == have["cached_rewards"][i] for i in have["candidate_ids"]))):
            return path
        tag = sha256_json([spec.load()["standard_math"]["split_seed"], rates])[:8]
        path = path.with_name(f"{path.stem}-{tag}.json")
        if path.is_file():
            return path
    old = seed_bundle(g.cohort, seed, g.s.loc)
    if g.s.loc["seeds"][str(seed)].get("fake"):          # local CPU check: the toy model knows its own prompts only
        records, cand, val, test = old["records"], old["candidate_ids"], old["validation_pool_ids"], old["evaluation_ids"]
    else:
        from srgc_rebuttal.build_inputs import MATH_PROMPT, normalized
        from v9lib import bench
        make = lambda suite: {f"{suite}-{k:04d}": {"question": q, "prompt": MATH_PROMPT.format(question=q), "answer": gold}  # noqa: E731
                              for k, q, gold, _ in bench.suite_rows(suite)[0]}
        pool, tests = make("mathrest"), make("math500")
        if {normalized(r["question"]) for r in pool.values()} & {normalized(r["question"]) for r in tests.values()}:
            raise Blocked("the new pool overlaps MATH-500")
        ids = sorted(pool)
        order = np.random.default_rng(spec.load()["standard_math"]["split_seed"]).permutation(len(ids))
        ids = [ids[k] for k in order]
        if len(ids) < 500:
            raise Blocked(f"the new pool has {len(ids)} of 500 problems")
        records, cand, val, test = {**pool, **tests}, ids[:400], ids[400:500], sorted(tests)
    rewards = rewards_from_means(rates, 8) if rates else {i: [0.0] * 8 for i in cand}
    body = {"schema": old["schema"], "records": records, "candidate_ids": cand, "validation_pool_ids": val,
            "ranking_validation_ids": val[:len(old["ranking_validation_ids"])], "evaluation_ids": test[:300],
            "cached_rewards": {i: [int(x) for x in rewards[i]] for i in cand},
            "provenance": {"prompt_format": "training prompt of the cohort", "split": "switch-v11 f11: MATH-500 is the test set",
                           "cache": "v11_rates at the initial model" if rates else "none yet", "experiment_seed": seed,
                           "verifier": (old.get("provenance") or {}).get("verifier"), "records_sha256": sha256_json(records)}}
    atomic_write_json(path, body)
    return path


def f11_items():
    m = spec.load()["standard_math"]

    def one(g):
        first = m["seeds"][0]
        pool = standard_bundle(g, first)
        data = read_json(pool)
        ids = data["candidate_ids"]
        cache = {"kind": "v11_rates", "task_id": tasks.measure_id("v11f11c", g.cohort, first, "cache", "initial", {"ids": ids}), "cohort_id": g.cohort,
                 "training_seed": first, "completed_update": 0, "snapshot_path": None, "snapshot_sha256": None,
                 "source": {"kind": "initial model"}, "prompt_ids": ids, "groups": None, "responses": 8, "purpose": "v11-math500-cache",
                 "phase": "cache_generation", "input_bundle": str(pool), "out_dir": "v11/math500/cache", "role": "rebuttal_bank"}
        out = [_measure("f11", g, cache, "cache")]
        if out[0]["state"] != "done":
            return [*out, item("f11", g.cohort, "all", "blocked", "waiting for the success rates of the new pool")]
        rates = read_json(out[0]["summary"])["rate"]

        def seed_items(seed):
            bundle = str(standard_bundle(g, seed, rates))
            test = read_json(bundle)
            everything = sorted(i for i in test["records"] if i.startswith("math500-")) or list(test["evaluation_ids"])
            found = []
            for arm, task in standard_tasks(g, seed, bundle).items():
                key = f"s{seed}.{arm}"
                if task is None:
                    found.append(item("f11", g.cohort, key, "blocked", "waiting for its start state", seed=seed, arm=arm))
                    continue
                found += _train("f11", g, task, key, evaluate=False, seed=seed, arm=arm)
                if arm == "prefix" or not is_complete(g.root, task["run_id"]):
                    continue
                snap = _snap(g, g.root, task["run_id"], g.s.H, f"the {arm} run")
                found.append(_measure("f11", g, {
                    "kind": "v11_rates", "task_id": tasks.measure_id("v11f11e", g.cohort, seed, arm, snap["sha256"], {"n": len(everything)}),
                    "cohort_id": g.cohort, "training_seed": seed, "completed_update": g.s.H, "snapshot_path": snap["path"],
                    "snapshot_sha256": snap["sha256"], "source": {"run_id": task["run_id"], "arm": arm}, "prompt_ids": everything,
                    "groups": None, "responses": 8, "purpose": "v11-math500-test", "phase": "evaluation", "input_bundle": bundle,
                    "out_dir": f"v11/math500/s{seed}/{arm}", "role": "rebuttal_bank"}, key + ".math500", seed=seed, arm=arm))
            return found
        return out + _seeds("f11", g, seed_items, m["seeds"])
    return _guard("f11", [("DEV", m["cohort"])], one)


def _four(g, seed, role, stage, block, top, suffix=""):
    """{arm: task or None}: shared update-25 prefix, then A, C, S3, and F50 from A at update 50."""
    from switching import matrix as mx
    t = int(spec.load()["fixed_time"])
    mk = lambda arm, base, parent, horizon, seq=False: tasks.train(  # noqa: E731
        g.s.c, role=role, seed=seed, arm=arm + suffix, base=base, parent=parent, horizon=horizon, stage=stage, block=block, seq=seq,
        interval=g.s.cl.interval, **top)
    out = {"prefix": mk("prefix", "on_continued", INITIAL, g.s.P), "A": None, "C": None, "S3": None, "F50": None}
    pre = mx.parent_from_snapshot(g.root, out["prefix"]["run_id"], g.s.P) if is_complete(g.root, out["prefix"]["run_id"]) else None
    if pre is None:
        return out
    out["A"] = mk("a", "on_continued", pre, g.s.H)
    out["C"] = mk("c", f"bank_sr_t{g.s.P:03d}", pre, g.s.H)
    out["S3"] = mk("s3", "on_continued", pre, g.s.H, True)
    snap = mx.parent_from_snapshot(g.root, out["A"]["run_id"], t)
    out["F50"] = None if snap is None else mk("f50", f"bank_sr_t{t:03d}", snap, g.s.H)
    return out


def standard_tasks(g, seed, bundle):
    return _four(g, seed, "v11_f11", "v11-f11", {}, {"input_bundle": bundle})


# ---------------------------------------------------------------- f12: RLOO
def rloo_tune(g, seed, objective, tag, rate):
    block = {"config": {"objective": "rloo"}} if objective == "rloo" else {}
    top = {} if rate == env.X24_BASE else {"learning_rate_override": rate}
    return tasks.train(g.s.c, role="v11_f12", seed=seed, arm=f"tune_{objective}_{tag}", base="sr_early", parent=INITIAL, horizon=g.s.H,
                       stage="v11-f12", block=block, interval=g.s.cl.interval, **top)


def rloo_runs(g, seed, objective, chosen):
    tag, rate = chosen
    if objective == "grpo" and rate == env.X24_BASE:
        return {}                                   # the DEV runs of the queue are these runs
    top = {} if rate == env.X24_BASE else {"learning_rate_override": rate}
    return _four(g, seed, "v11_f12", "v11-f12", {"config": {"objective": "rloo"}} if objective == "rloo" else {}, top, f"_{objective}")


def rloo_choice(g, objective):
    r = spec.load()["rloo"]
    options = sorted(r["rates"], key=lambda x: x[1] != env.X24_BASE)       # a tie keeps the rate of the paper
    return choose(Path(g.root) / "frozen" / f"v11_rate_{objective}.json", options, lambda o: [
        _tune_value(g, rloo_tune(g, s, objective, *o)) for s in r["tune_seeds"]], f"learning rate of {objective}")


def f12_items():
    r = spec.load()["rloo"]

    def one(g):
        out = []
        for objective in ("rloo", "grpo"):
            for seed in r["tune_seeds"]:
                for tag, rate in r["rates"]:
                    out += _tuned("f12", g, rloo_tune(g, seed, objective, tag, rate), f"s{seed}.{objective}.{tag}", seed, f"{objective}_{tag}")
            try:
                chosen = rloo_choice(g, objective)
            except Blocked as exc:
                out.append(item("f12", g.cohort, f"{objective}.all", "blocked", str(exc)))
                continue
            for seed in g.seeds:
                for arm, task in rloo_runs(g, seed, objective, chosen).items():
                    key = f"s{seed}.{objective}.{arm}"
                    if task is None:
                        out.append(item("f12", g.cohort, key, "blocked", "waiting for its start state", seed=seed, arm=arm))
                    else:
                        out += _train("f12", g, task, key, evaluate=arm != "prefix", curve=True, seed=seed, arm=f"{objective} {arm}")
        return out
    return _guard("f12", [("DEV", c) for c in r["cohorts"]], one)


# ---------------------------------------------------------------- f13: changed prompt mix
def f13_items():
    st = spec.load()["stress"]

    def one(base):
        out = []
        for condition, windows in st["windows"].items():
            g = runs.stress_group(base.cohort, condition)

            def seed_items(seed, g=g, windows=windows, condition=condition):
                found = []
                for arm, method, seq in (("s3", "on_continued", True), ("c", "bank_sr_t025", False)):
                    task = tasks.train(g.s.c, role="v11_f13", seed=seed, arm=f"{arm}_{condition}", base=method, parent=runs.prefix(base, seed),
                                       horizon=g.s.H, stage="v11-f13", block={"stress": windows}, seq=seq, interval=g.s.cl.interval)
                    found += _train("f13", g, task, f"{g.name}.s{seed}.{arm}", curve=True, seed=seed, arm=arm)
                found += _after_measures("f13", g, seed)
                for name in ("REV", "REF"):
                    found += _fork_items("f13", g, seed, name)
                return found
            out += _seeds("f13", g, seed_items)
        return out
    return _guard("f13", [("DEV", c) for c in st["cohorts"]], one)


# ---------------------------------------------------------------- f14: fresh seeds
def f14_items():
    f = spec.load()["fresh"]
    cohorts = [c for n, c in runs.group_names() if n != "CONF-S"]
    if not f["open"]:
        return [item("f14", c, "all", "blocked", "not needed: fresh seeds are opened by hand after the main decision "
                     "(v11/frozen/spec.json, fresh.open)", gate="closed") for c in cohorts]

    def one(g):
        add_seeds(g, f["seeds"])

        def seed_items(seed):
            pre = tasks.train(g.s.c, role="v11_f14", seed=seed, arm="prefix", base="on_continued", parent=INITIAL, horizon=g.s.P, stage="v11-f14")
            if not is_complete(g.root, pre["run_id"]):
                return [item("f14", g.cohort, f"s{seed}.prefix.train", "ready", task=pre, seed=seed)]
            start = _snap(g, g.root, pre["run_id"], g.s.P, "the prefix")
            out = [item("f14", g.cohort, f"s{seed}.prefix.train", "done", run_id=pre["run_id"], seed=seed)]
            t = int(spec.load()["fixed_time"])
            for arm, method, seq in (("A", "on_continued", False), ("C", "bank_sr_t025", False), ("T19", "srgc_current", False),
                                     ("S3", "on_continued", True), ("F50", f"bank_sr_t{t:03d}", False)):
                parent = start
                if arm == "F50":
                    from switching import matrix as mx
                    a = next(i for i in out if i.get("arm") == "A")
                    parent = a.get("run_id") and mx.parent_from_snapshot(g.root, a["run_id"], t)
                    if not parent:
                        out.append(item("f14", g.cohort, f"s{seed}.F50", "blocked", "waiting for the Alignment run", seed=seed, arm=arm))
                        continue
                task = tasks.train(g.s.c, role="v11_f14", seed=seed, arm=arm.lower(), base=method, parent=parent, horizon=g.s.H,
                                   stage="v11-f14", seq=seq, interval=g.s.cl.interval)
                out += _train("f14", g, task, f"s{seed}.{arm}", curve=True, seed=seed, arm=arm)
            return out
        return _seeds("f14", g, seed_items, f["seeds"])
    return _guard("f14", [("CONF-M" if c.startswith(("llama_", "gemma_")) else "DEV", c) for c in cohorts], one)


def add_seeds(g, seeds):
    """Locator entries of new training seeds: the split and cache of the first main seed, another training RNG."""
    from switching.common import atomic_write_json
    path = Path(g.root) / "locator.json"
    loc = read_json(path)
    missing = [s for s in seeds if str(s) not in loc["seeds"]]
    first = str(g.seeds[0])
    for seed in missing:
        src = loc["seeds"][first]
        data = read_json(src["input_bundle"])
        target = Path(g.root) / "inputs" / f"v11-seed-{seed}.json"
        atomic_write_json(target, dict(data, provenance=dict(data["provenance"], experiment_seed=seed, v11_source_seed=int(first))))
        keep = {k: v for k, v in src.items() if k not in ("prefix_path", "prefix_sha256", "prefix_completed_updates", "folder")}
        loc["seeds"][str(seed)] = {**keep, "input_bundle": str(target), "role": "v11_fresh", "folder": None,
                                   "runtime_source_seed": int(first), "attention_prefix_path": src.get("prefix_path")}
    if missing:
        atomic_write_json(path, loc)
    g.s.loc = loc


from .added import f15_items, f16_items  # noqa: E402,F401 - registered 2026-12-29 (v11/frozen/added.json)
from .added2 import f17_items, f18_items, f19_items  # noqa: E402,F401 - registered 2027-01-02 (v11/frozen/added2.json)

PLANNERS = {name: globals()[f"{name}_items"] for name in env.V11_STAGES}
