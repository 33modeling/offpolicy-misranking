"""V10 stage planners (joined to the V9 queue in v9lib/stages.py PLANNERS; same item format, same worker).

Queue order: e1 e2 e3 e5 e4. Every run is written under $V9_ROOT/<cohort>/ like the V9 runs it is compared with.

  e1  scoring only (no optimizer step) on saved states: the Alignment trajectory at every 25 updates and the
      Cached run at the updates the two-way arm would probe. One task per state, each a few minutes.
  e2  arm `seq` in the eight cohorts, seeds 5-9. Baselines: OLMo-3 / Qwen3.5 / Llama are the X1 runs of the same
      queue (read by the report); Gemma has none under this engine, so Alignment, Cached and Random are trained
      here from the same prefixes.
  e3  arm `seq` on the fresh seeds 10-14 of the four OLMo-3 / Qwen3.5 cohorts (baselines: X4, X23).
  e5  arm `seq_refresh` (cache rebuilt once after the switch when the frozen drift trigger fires), eight cohorts.
  e4  arm `seq2` (probes after the switch, may return), only in cohorts whose e1 reverse probe fires the
      mirrored rule; otherwise one line "not needed" with the reason.
"""

from __future__ import annotations

from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, bank, cfg, ensure_locator, eval_item, is_complete, item, read_json, v8c, v9c

from . import rule as rule_mod, tasks

GEMMA_COHORTS = ("gemma_math", "gemma_mbpp")
COHORTS = (*env.BANK_COHORTS, *env.LLAMA_COHORTS, *GEMMA_COHORTS)
FRESH_SEEDS = tuple(env.X4_SEEDS)
STAGES = ("e1", "e2", "e3", "e5", "e4")
TITLES = {"e1": "E1 V10 statistic on saved states (scoring only)",
          "e2": "E2 V10 seq, seeds 5-9, eight cohorts",
          "e3": "E3 V10 seq, fresh seeds 10-14",
          "e5": "E5 V10 seq with one cache rebuild",
          "e4": "E4 V10 two-way arm (gated)"}
COHORT_NAMES = {"gemma_math": "Gemma MATH", "gemma_mbpp": "Gemma MBPP"}
CONTROLS = ("three_v1", "budget_v1")
GEMMA_BASELINES = {"alignment": "on_continued", "sr": "bank_sr_t025", "random": "uniform_early"}
CACHED_BRANCH = 25                 # the Cached run: Cached from the 25-update prefix
SCORE_SPEC = "v10-score-v1"


class Setting:
    """Everything a cohort's planner needs, or Blocked with the reason."""

    def __init__(self, cohort):
        from switching.cluster import ClusterLocator
        self.cohort = cohort
        if cohort in env.LLAMA_COHORTS:
            from v9lib import llama
            self.loc = llama.locate(cohort)
        elif cohort in GEMMA_COHORTS:
            from . import gemma
            self.loc = gemma.locate(cohort)
        else:
            self.loc = ensure_locator(cohort)
        self.c = cfg(cohort)
        self.root = v9c(cohort)
        self.H = self.c["training"]["matched_update_endpoint"]
        self.P = self.c["training"]["prefix_updates"]
        self.cl = ClusterLocator(self.root, self.c)
        self.every = self.c["training"]["selection_interval"]
        self.seeds = list(self.c["seeds"]["training"])

    def prefix(self, seed):
        try:
            return self.cl.prefix(seed)
        except Exception as exc:  # noqa: BLE001
            raise Blocked(f"no update-{self.P} prefix recorded for seed {seed}: {exc}") from None


def _per_cohort(stage, cohorts, fn):
    out = []
    for cohort in cohorts:
        try:
            out += fn(Setting(cohort))
        except Blocked as exc:
            out.append(item(stage, cohort, "all", "blocked", str(exc)))
        except Exception as exc:  # noqa: BLE001 - one cohort must not stop the stage
            out.append(item(stage, cohort, "all", "blocked", f"planning error: {type(exc).__name__}: {exc}"))
    return out


def _train_eval(stage, s, task, key, *, curve=True, **extra):
    """Training, the update-H evaluation and (late: only when nothing else is ready) the held-out evaluations of
    the other retained states, so the reward curve exists at every 25 updates."""
    from v9lib.stages import _train_then_eval
    out = _train_then_eval(stage, s.cohort, s.root, task, s.H, key, loc=s.loc, **extra)
    if curve and is_complete(s.root, task["run_id"]):
        from switching import matrix as mx
        kept = mx.snapshot_index(s.root, task["run_id"])
        for u in range(task["parent"]["completed_update"] + s.every, s.H, s.every):
            if u not in kept:
                continue
            ev = eval_item(stage, s.cohort, s.root, task["run_id"], u, f"{key}.curve{u:03d}", loc=s.loc)
            ev.update(extra, run_id=task["run_id"], update=u, late=True, curve=True)
            out.append(ev)
    return out


def seq_run(s, seed, arm, role, parent):
    return tasks.seq_task(s.c, role=role, seed=seed, arm=arm, parent=parent, horizon=s.H, stage=f"v10-{arm}",
                          interval=s.cl.interval, root=s.root)


def _arm_stage(stage, arm, role, curve=True):
    """`curve`: also queue (last) the held-out evaluations of the other retained states. On for the main arm
    (e2, e3) and the Gemma baselines; off for e5 and e4, whose runs are evaluated at the final update only."""
    def cohort_items(s):
        out = []
        for seed in s.seeds:
            try:
                task = seq_run(s, seed, arm, role, s.prefix(seed))
            except Blocked as exc:
                out.append(item(stage, s.cohort, f"s{seed}.{arm}", "blocked", str(exc), seed=seed, arm=arm))
                continue
            out += _train_eval(stage, s, task, f"s{seed}.{arm}", curve=curve, seed=seed, arm=arm)
        return out
    return cohort_items


# ---------------------------------------------------------------- e2
def gemma_baseline(s, seed, arm):
    from switching import matrix as mx
    return mx.train_task(s.c, role="v10_e2", seed=seed, method_id=GEMMA_BASELINES[arm], parent=s.prefix(seed),
                         horizon=s.H, stage="v10-gemma-baseline", interval=s.cl.interval)


def baseline_curves(stage, s, seed):
    """Retained baseline checkpoints outside the V8 X19 and Gemma evaluation queues."""
    from switching import matrix as mx
    if stage == "e3":
        methods = ("on_continued", "sr_early")
        planned, _ = mx.build_stage("prospective", s.c, s.cl, s.root, role="test", seeds=[seed],
                                    prospective_methods=list(methods))
        ids = [next(t["run_id"] for t in planned if t["method_id"] == m or m in t.get("aliases", []))
               for m in methods]
    elif s.cohort in env.LLAMA_COHORTS:
        ids = [entry[1] for entry in saved_runs(s, seed)[:2]]
    else:
        return []
    out = []
    for arm, rid in zip(("alignment", "sr"), ids):
        if not is_complete(s.root, rid):
            continue
        for u in sorted(mx.snapshot_index(s.root, rid)):
            if s.P < u < s.H and u % s.every == 0:
                ev = eval_item(stage, s.cohort, s.root, rid, u, f"s{seed}.{arm}.curve{u:03d}", loc=s.loc)
                ev.update(seed=seed, arm=arm, run_id=rid, update=u, late=True, curve=True)
                out.append(ev)
    return out


def e2_items():
    def cohort_items(s):
        out = _arm_stage("e2", "seq", "v10_e2")(s)
        if s.cohort in GEMMA_COHORTS:
            for seed in s.seeds:
                for arm in GEMMA_BASELINES:
                    try:
                        task = gemma_baseline(s, seed, arm)
                    except Blocked as exc:
                        out.append(item("e2", s.cohort, f"s{seed}.{arm}", "blocked", str(exc), seed=seed, arm=arm))
                        continue
                    out += _train_eval("e2", s, task, f"s{seed}.{arm}", seed=seed, arm=arm)
        for arm in CONTROLS:
            out += _arm_stage("e2", arm, "v10_e2")(s)
        for seed in s.seeds:
            out += baseline_curves("e2", s, seed)
        return out
    return _per_cohort("e2", COHORTS, cohort_items)


def e5_items():
    return _per_cohort("e5", COHORTS, _arm_stage("e5", "seq_refresh", "v10_e5", curve=False))


# ---------------------------------------------------------------- e3
def fresh_setting(cohort):
    """Fresh seeds 10-14: the V9 `test` role prefixes of X4 (OLMo MATH) and X23 (the other three), same tasks."""
    from switching import matrix as mx
    from switching.cluster import ClusterLocator
    from v9lib.stages import x4_prepare
    s = Setting(cohort)
    s.loc = x4_prepare(cohort)
    s.c = cfg(cohort, role="test")
    s.cl = ClusterLocator(s.root, s.c)
    s.seeds = list(FRESH_SEEDS)
    prefixes, _ = mx.build_stage("prefix", s.c, s.cl, s.root, role="test", seeds=s.seeds)
    s.prefix_tasks = {t["training_seed"]: t for t in prefixes}
    return s


def fresh_parent(s, seed):
    from switching import matrix as mx
    tasks_, _ = mx.build_stage("prospective", s.c, s.cl, s.root, role="test", seeds=[seed],
                               prospective_methods=["on_continued"])
    return tasks_[0]["parent"]


def e3_items():
    out = []
    for cohort in env.BANK_COHORTS:
        try:
            s = fresh_setting(cohort)
            for seed in s.seeds:
                pre = s.prefix_tasks[seed]
                if not is_complete(s.root, pre["run_id"]):
                    # the same prefix task as X4 / X23 (same run id): whichever stage reaches it first runs it
                    out.append(item("e3", cohort, f"s{seed}.prefix", "ready", task=pre, seed=seed))
                    for arm in ("seq", *CONTROLS):
                        out.append(item("e3", cohort, f"s{seed}.{arm}", "blocked", "waiting for the prefix of this seed",
                                        seed=seed, arm=arm))
                    continue
                parent = fresh_parent(s, seed)
                for arm in ("seq", *CONTROLS):
                    task = seq_run(s, seed, arm, "v10_e3", parent)
                    out += _train_eval("e3", s, task, f"s{seed}.{arm}", seed=seed, arm=arm)
                out += baseline_curves("e3", s, seed)
        except Blocked as exc:
            out.append(item("e3", cohort, "all", "blocked", str(exc)))
        except Exception as exc:  # noqa: BLE001
            out.append(item("e3", cohort, "all", "blocked", f"planning error: {type(exc).__name__}: {exc}"))
    return out


# ---------------------------------------------------------------- e1
def probe_updates(s):
    step = int(rule_mod.load_rule()[0]["two_way"]["probe_every"])
    return list(range(CACHED_BRANCH + step, s.H, step))


def score_dir(s, seed, which, update, sha):
    """Folder of a scoring pass below the cohort root. A pass made with an older rule file keeps its folder."""
    plain = f"v10/e1/s{seed}/{which}-u{update:03d}"
    root = getattr(s, "root", None)
    p = None if root is None else Path(root) / plain / "summary.json"
    recorded = read_json(p).get("rule_sha256", "unrecorded") if p is not None and p.is_file() else None
    return plain + tasks.rule_suffix(sha, recorded)


def score_task(s, seed, which, update, snap, source):
    from switching.common import sha256_json
    _, sha = rule_mod.load_rule()
    spec = {"spec": SCORE_SPEC, "rule": sha, "snapshot": snap["sha256"], "which": which}
    return {"kind": "v10_score", "task_id": f"v10e1.{s.cohort}.s{seed}.{which}.u{update:03d}.{sha256_json(spec)[:8]}",
            "cohort_id": s.cohort, "training_seed": seed, "completed_update": update, "which": which,
            "snapshot_path": snap["path"], "snapshot_sha256": snap["sha256"], "source": source,
            "rule_sha256": sha, "out_dir": score_dir(s, seed, which, update, sha),
            "role": "rebuttal_bank"}


def saved_runs(s, seed):
    """(root, run id) of the Alignment trajectory and of the Cached run of a seed, None where there is none.
    OLMo-3 / Qwen3.5: the V8 Branch Bank. Llama: the X1 runs of V9. Gemma: the e2 baselines."""
    from switching import matrix as mx
    if s.cohort in env.BANK_COHORTS:
        b = bank(s.cohort, seed)
        branch = b.branches.get(("sr", CACHED_BRANCH))
        return ((v8c(s.cohort), b.traj["run_id"]) if b.traj else None,
                (v8c(s.cohort), branch["run_id"]) if branch else None, b)
    if s.cohort in env.LLAMA_COHORTS:
        mk = lambda m: mx.train_task(s.c, role="v9_x1", seed=seed, method_id=m, parent=s.prefix(seed),  # noqa: E731
                                     horizon=s.H, stage="x1-llama")["run_id"]
        return (s.root, mk("on_continued")), (s.root, mk("bank_sr_t025")), None
    return ((s.root, gemma_baseline(s, seed, "alignment")["run_id"]),
            (s.root, gemma_baseline(s, seed, "sr")["run_id"]), None)


def score_summary(s, seed, which, update):
    """The finished scoring pass of a state under the current rule file, else None (12-25: any summary.json counted,
    so a pass made with an older definition of D went into the e1 table and the e4 gate)."""
    sha = rule_mod.load_rule()[1]
    p = Path(s.root) / score_dir(s, seed, which, update, sha) / "summary.json"
    r = read_json(p) if p.is_file() else None
    return r if r is not None and r.get("rule_sha256") == sha else None


def recorded_checks(root, run_id):
    """{update: check} a record-only Alignment run (Llama, Gemma) wrote itself under the current rule file."""
    from .engine import read_checks
    sha = rule_mod.load_rule()[1]
    return {r["update"]: r for r in read_checks(Path(root) / "runs" / run_id)
            if r.get("kind") == "forward" and r.get("rule_sha256") == sha}


def older_rule_results():
    """[(cohort, "run" | "state", name, rule sha256, status)]: V10 results on disk made with a rule file other than
    the current one. They are kept, enter no table and no gate, and the current rule gets its own run or folder."""
    from switching import matrix as mx
    sha, out = rule_mod.load_rule()[1], []
    for cohort in COHORTS:
        root = v9c(cohort)
        for d in sorted((root / "runs").glob(f"{cohort}.v10_e*")):
            if d.name.split(".")[3] in GEMMA_BASELINES.values():
                continue                       # Alignment, Cached and Random of Gemma follow no rule
            recorded = tasks.run_rule(root, d.name)
            if recorded not in (None, sha):
                out.append((cohort, "run", d.name, recorded, (mx.manifest(root, d.name) or {}).get("status")))
        for p in sorted((root / "v10" / "e1").glob("s*/*/summary.json")):
            recorded = read_json(p).get("rule_sha256", "unrecorded")
            if recorded != sha:
                out.append((cohort, "state", f"{p.parent.parent.name}/{p.parent.name}", recorded, "scored"))
    return out


def older_rule_lines():
    """One line per cohort, kind and rule file, for the status screen."""
    groups = {}
    for cohort, kind, name, recorded, _ in older_rule_results():
        groups.setdefault((cohort, kind, recorded), []).append(name)
    return [f"{cohort}: {len(names)} {'training run(s)' if kind == 'run' else 'scored state(s)'} of an older rule file "
            f"({recorded[:12]}), kept on disk, in no table: {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}"
            for (cohort, kind, recorded), names in sorted(groups.items())]


def _e1_cohort(s):
    from switching import matrix as mx
    from v9lib.stages import _prefix_state
    from .engine import CHECKS_FILE
    out = []
    for seed in s.seeds:
        try:
            traj, cached, b = saved_runs(s, seed)
        except Blocked as exc:
            out.append(item("e1", s.cohort, f"s{seed}", "blocked", str(exc), seed=seed))
            continue
        except Exception as exc:  # noqa: BLE001
            out.append(item("e1", s.cohort, f"s{seed}", "blocked", f"saved runs unreadable: {exc}", seed=seed))
            continue
        plan = []
        if traj is None:
            out.append(item("e1", s.cohort, f"s{seed}.alignment", "blocked",
                            "skipped so far: no saved Alignment trajectory for this seed", seed=seed))
        else:
            wanted = list(range(s.P, s.H, s.every))
            if s.cohort in GEMMA_COHORTS or (Path(traj[0]) / "runs" / traj[1] / CHECKS_FILE).is_file():
                # The Alignment run records the statistic itself. Scored here: only the updates it has passed without
                # a record (12-25: a Llama run started before V10 and resumed at update 150 holds a check file with
                # 150.. only, and 25-125 were neither recorded nor scored nor shown as missing).
                have, kept = recorded_checks(*traj), mx.snapshot_index(*traj)
                passed = s.H if is_complete(*traj) else max(kept, default=0)
                wanted = [u for u in wanted if u < passed and u not in have]
            plan += [("alignment", u, traj) for u in wanted]
        if cached is None:
            out.append(item("e1", s.cohort, f"s{seed}.cached", "blocked",
                            "skipped so far: no saved Cached run for this seed", seed=seed))
        else:
            plan += [("cached", u, cached) for u in probe_updates(s)]
        for which, u, (root, run_id) in plan:
            key = f"s{seed}.{which}.u{u:03d}"
            if score_summary(s, seed, which, u) is not None:
                out.append(item("e1", s.cohort, key, "done", seed=seed, update=u, which=which))
                continue
            if which == "alignment" and u == s.P:
                snap, source, _ = _prefix_state("e1", s.cohort, seed, s.loc, b, s.P)
                if snap is None and s.loc["seeds"].get(str(seed), {}).get("prefix_path"):
                    rec = s.loc["seeds"][str(seed)]
                    snap, source = {"path": rec["prefix_path"], "sha256": rec["prefix_sha256"]}, {"kind": "prefix"}
            else:
                row = mx.snapshot_index(root, run_id).get(u)
                snap = None if row is None else {"path": str(Path(root) / "runs" / run_id / row["path"]),
                                                 "sha256": row["sha256"]}
                source = {"kind": "alignment_trajectory" if which == "alignment" else "cached_run", "run_id": run_id}
            if snap is None:
                out.append(item("e1", s.cohort, key, "blocked",
                                f"skipped so far: the saved state of update {u} is not there ({run_id})",
                                seed=seed, update=u, which=which))
                continue
            out.append(item("e1", s.cohort, key, "ready", task=score_task(s, seed, which, u, snap, source),
                            seed=seed, update=u, which=which))
    return out


def e1_items():
    return _per_cohort("e1", COHORTS, _e1_cohort)


# ---------------------------------------------------------------- e4 (gated)
def reverse_gate(s):
    """("open" | "closed" | "wait", reason, per-seed detail) from the e1 reverse probe of a cohort: open when the
    mirrored rule fires over the probes of some seed."""
    updates = probe_updates(s)
    detail, missing = {}, 0
    for seed in s.seeds:
        rows = [score_summary(s, seed, "cached", u) for u in updates]
        if any(r is None for r in rows):
            missing += sum(r is None for r in rows)
            continue
        ds = [(u, r["check"]["D"]) for u, r in zip(updates, rows)]
        at, trace = rule_mod.replay(ds, direction=+1)
        detail[seed] = {"D": ds, "fires_at": at, "S": trace[-1]["S"], "V": trace[-1]["V"]}
    fired = sorted(seed for seed, d in detail.items() if d["fires_at"] is not None)
    if fired:
        return "open", f"reverse probe fired in seed(s) {fired}", detail
    if missing:
        return "wait", (f"waiting for the e1 reverse probe of this cohort ({missing} state(s) not scored yet); "
                        "the arm is queued only if the probe turns positive"), detail
    return "closed", ("not needed: on the saved Cached states the accumulated statistic never passed the mirrored "
                      f"rule (S_n > V_n) in any of {len(detail)} seed(s)"), detail


def e4_items():
    def cohort_items(s):
        state, reason, _ = reverse_gate(s)
        if state != "open":
            return [item("e4", s.cohort, "all", "blocked", reason, gate=state)]
        return _arm_stage("e4", "seq2", "v10_e4", curve=False)(s)
    return _per_cohort("e4", COHORTS, cohort_items)


PLANNERS = {"e1": e1_items, "e2": e2_items, "e3": e3_items, "e5": e5_items, "e4": e4_items}
