"""Worker-side observation of rank-zero milestones and time-aware scheduling."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import statistics

from . import env, h100_ops as ops

NAME = "offpolicy-misranking"
_PREFIX = "V9_PROGRESS "
_ACTIVE = ContextVar("switch_worker_run", default=None)
_KINDS = {"train", "evaluate", "bench", "measure", "v10_score"}


def workspace():
    return Path(os.environ.get("OM_WORK") or env.v9_root().parent)


def progress(step, total, *, stage, saved=False):
    """One child process per rank. The launcher alone owns the Run and knows its actual exit."""
    if os.environ.get("RANK", "0") == "0":
        print(_PREFIX + json.dumps([stage, int(step), int(total), bool(saved)]), flush=True)


def observe(line):
    run = _ACTIVE.get()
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


class Schedule:
    """Prefer shorter comparable tasks near node expiry. No deadline preserves planner order."""
    def __init__(self):
        self.samples = defaultdict(list)
        self.loaded = False
        self.allocation = ops.remaining_seconds()
        self.deferred = set()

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
        if left is None:
            return items
        candidates = []
        for it in items:
            task = it["task"]
            sec = self.estimate(it)
            if left <= 60 or sec is not None and sec + 60 > left:
                # A 15 h evaluation on recurring 3 h allocations must still
                # make partial progress. Defer it behind jobs that can finish.
                if (left > 120 and sec and self.allocation and sec > self.allocation
                        and task.get("kind") in ("train", "evaluate", "bench", "measure")
                        and (task["kind"] == "measure" or os.getenv("V9_EVAL_RESUME", "1") != "0")):
                    candidates.append((math.inf, it))
                else:
                    self.deferred.add(task.get("task_id") or task["run_id"])
            else:
                candidates.append((sec, it))
        return [it for _, it in sorted(candidates, key=lambda pair: pair[0] if pair[0] else math.inf)]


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
                verify_child(it["cohort"], task)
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
        issues.extend(audit_curves(items))
        if not ops.publish(workspace(), NAME, len(items), counts["done"], failed=counts["failed"],
                           running=counts["running"], issues=issues):
            report("H100: failed to write current status")
            return
        summary = ops.summary(workspace())
        report(summary if full else summary.splitlines()[0] + "  (fleet: status --full)")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report(f"V9 operations status unavailable: {exc}")
