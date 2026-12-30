"""Worker-side observation of rank-zero milestones and time-aware scheduling."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import statistics

from . import env, h100_ops as ops, storage

from . import h100_recovery as rec

NAME = "offpolicy-misranking"
_PREFIX = "V9_PROGRESS "
_ACTIVE = ContextVar("switch_worker_run", default=None)
_MEASUREMENTS = {"measure", "v11_rates", "v11_grams"}
_KINDS = {"train", "evaluate", "bench", "v10_score"} | _MEASUREMENTS


def workspace():
    return Path(os.environ.get("OM_WORK") or env.v9_root().parent)


def progress(step, total, *, stage, saved=False):
    """One child process per rank. The launcher alone owns the Run and knows its actual exit."""
    if os.environ.get("RANK", "0") == "0":
        print(_PREFIX + json.dumps([stage, int(step), int(total), bool(saved)]), flush=True)


def observe(line):
    run = _ACTIVE.get()
    if run and line.startswith("V9_SAVE_COST "):
        try:
            _, duration, size = line.split()
            seconds, size = float(duration), int(size)
            if math.isfinite(seconds) and seconds >= 0 and size > 0:
                run.checkpoint_cost(seconds, size)
        except ValueError:
            return
    if run and line.startswith(_PREFIX):
        try:
            stage, step, total, saved = json.loads(line[len(_PREFIX):])
        except (ValueError, TypeError):
            return
        if (isinstance(stage, str) and type(step) is int and type(total) is int
                and 0 <= step <= total and type(saved) is bool):
            run.progress(step, total, stage=stage, saved=saved)


def measured(it):
    return {"kind": (it.get("task") or {}).get("kind"), "gpus": int(os.getenv("V9_NPROC", "4"))}


def parts(cohort, task, since):
    """Seconds per part of a task that just ended: the measured intervals of its cost ledger since it started."""
    from .common import v9c
    folder = v9c(cohort) / ("runs/" + task["run_id"] if task.get("kind") == "train" else str(task.get("out_dir")))
    out = {}
    try:
        for path in [folder / "events.jsonl", *folder.glob("attempts/*/events.jsonl")]:
            for line in path.read_text().splitlines() if path.is_file() and path.stat().st_mtime >= since else ():
                e = json.loads(line)
                if e.get("wall_seconds") and e.get("attribution") == "interval" and (e.get("start_epoch_ns") or 0) / 1e9 >= since:
                    out[e.get("phase")] = out.get(e.get("phase"), 0.) + e["wall_seconds"]
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {str(k): v for k, v in out.items()}


def time_rows():
    """The finished tasks as records of gpu_time.table."""
    rows = []
    for path in (env.v9_root() / ".state" / "done-times").glob("*.json"):
        try:
            r = json.loads(path.read_text())
            rows.append({**r, "task": r["task_id"], "block": f"{r['stage']} {r['cohort']}", "hours": r["seconds"] / 3600,
                         "gpus": int(r.get("gpus") or 4), "worker": r.get("host"), "end": float(r["at"])})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return rows


class Schedule:
    """Prefer known fits near expiry. Preserve stage priority and opportunistically reuse cached model files."""
    def __init__(self):
        self.samples = defaultdict(list)
        self.loaded = False
        self.allocation = ops.remaining_seconds()
        self.deferred = set()
        self.warm = ()

    def completed(self, it):
        # A fresh process is required per task. Only node-local files can be warm.
        if (it.get("task") or {}).get("kind") in _KINDS:
            self.warm = (it["cohort"].split("_")[0],)

    def estimate(self, it):
        if not self.loaded:
            for file in (env.v9_root() / ".state" / "done-times").glob("*.json"):
                try:
                    rec = json.loads(file.read_text())
                    key = (rec["stage"], rec["cohort"], rec["kind"], rec["gpus"])
                    sec = float(rec["seconds"])
                    if math.isfinite(sec) and sec > 0:
                        self.samples[key].append(sec)
                except (KeyError, ValueError, TypeError, OSError):
                    continue
            self.loaded = True
        meta = measured(it)
        values = self.samples.get((it["stage"], it["cohort"], meta["kind"], meta["gpus"]))
        return statistics.median(values) if values else None

    def ready(self, items):
        left = ops.remaining_seconds()
        if left is None and not self.warm:
            return items
        candidates = []
        for it in items:
            task = it["task"]
            tid = task.get("task_id") or task["run_id"]
            duration = self.estimate(it) if left is not None else None
            fit, cold, sec = rec.rank(workspace(), tid, duration, remaining=None if left is None else left - 60,
                                      model=it["cohort"].split("_")[0], loaded=self.warm)
            if left is not None and (left <= 60 or fit == 2):
                # A 15 h evaluation on recurring 3 h allocations must still
                # make partial progress. Defer it behind jobs that can finish.
                if (left > 120 and sec and self.allocation and sec > self.allocation
                        and task.get("kind") in ({"train", "evaluate", "bench"} | _MEASUREMENTS)
                        and (task["kind"] in _MEASUREMENTS or os.getenv("V9_EVAL_RESUME", "1") != "0")):
                    candidates.append(((fit, cold, sec), it))
                else:
                    self.deferred.add(tid)
            else:
                candidates.append(((fit, cold, sec), it))
        return [it for _, it in sorted(candidates, key=lambda pair: pair[0])]


def monitored(call, stage, it, tid, tfile, code, failure):
    from .completion import verify_child
    task = it["task"]
    if task.get("kind") not in _KINDS:
        return call(stage, it["cohort"], tid, tfile)
    config = {k: task[k] for k in ("kind", "run_id", "config_hash", "training_seed", "horizon",
                                   "evaluation_spec_hash", "snapshot_sha256", "learning_rate_override",
                                   "plan_overrides", "method") if k in task}
    run = ops.Run(workspace(), NAME, tid, gpus=measured(it)["gpus"], config=config, code=code,
                  estimated_seconds=it.get("_estimate_seconds"))
    token = _ACTIVE.set(run)
    try:
        rc = call(stage, it["cohort"], tid, tfile)
        if rc == 0:
            try:
                storage.patient(verify_child)(it["cohort"], task)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                failure["why"] = f"incomplete output: {exc}"
                print(f"V9 INCOMPLETE {tid}: {exc}", flush=True)
                run.finish("failed", reason=str(exc))
                return 3
    except BaseException as exc:
        run.finish("failed", reason=exc)
        raise
    finally:
        _ACTIVE.reset(token)
    run.finish("done" if rc == 0 else "stopped" if rc == 75 else "failed",
               reason=None if rc == 0 else f"child exit {rc} {failure.get('why')} {failure.get('error')}")
    return rc


def publish(items, errors, report, *, full=False):
    from .completion import audit_curves
    counts = Counter(i["state"] for i in items)
    issues = [f"{stage}: {err}" for stage, err in errors]
    try:
        evidence = []
        issues.extend(audit_curves(items, evidence))
        issues.extend(rec.audit(workspace(), NAME, evidence))
        if not ops.publish(workspace(), NAME, len(items), counts["done"], failed=counts["failed"],
                           running=counts["running"], issues=issues):
            report("H100: failed to write current status")
            return
        summary = ops.summary(workspace())
        report(summary if full else summary.splitlines()[0] + "  (fleet: status --full)")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report(f"V9 operations status unavailable: {exc}")
