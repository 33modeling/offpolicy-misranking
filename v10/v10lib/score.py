"""Stage e1 task (`kind: v10_score`): one Alignment scoring pass on a saved state, no optimizer step.

The state (an Alignment-trajectory snapshot, or a Cached-run snapshot for the reverse probe) is loaded into the V10
engine as an Alignment fork, and `seq_pass()` runs the refresh block of Engine.update with the seeds and draws that
update would use (tests: equal to the check a run makes at the same state). Output: <out_dir>/summary.json with the
whole check record and <out_dir>/events.jsonl with the pass cost (ledger). A pass is minutes, so the task itself is
the save unit; a finished task is skipped.
"""

from __future__ import annotations

from pathlib import Path
import time


def execute_score(task, ctx):
    from switching import snapshots
    from switching.common import atomic_write_json, read_json, utc_now
    from switching.ledger import Ledger
    from switching.methods import method as method_spec
    from . import rule as rule_mod
    out = Path(ctx.out_root) / task["out_dir"]
    summary = out / "summary.json"
    _, sha = rule_mod.load_rule()
    if sha != task["rule_sha256"]:
        raise ValueError("v10 rule file of this checkout is not the one the task was planned with; pull the same commit")
    saved = ctx.primary(lambda: read_json(summary).get("rule_sha256", "unrecorded") if summary.exists() else None)
    if saved is not None and saved != sha:
        raise ValueError(f"{summary} holds a result of another v10 rule file ({saved[:12]}); it is not overwritten")
    if saved is not None:
        return {"status": "skipped_complete", "path": str(summary)}
    state = snapshots.load_engine_state(task["snapshot_path"], task["snapshot_sha256"])
    if state["step"] != task["completed_update"]:
        raise ValueError(f"snapshot holds update {state['step']}, task expects {task['completed_update']}")
    c = ctx.config
    method = {**method_spec("on_continued", interval=c.selection_interval), "monitor": False,
              "v10": {"arm": "measure", "rule_sha256": sha, "decide": False}}
    if task.get("v11"):        # switch-v11: the candidate draw of a run with a changed prompt mix
        method["v11"] = task["v11"]
    engine = ctx.engine_class(ctx.backend, ctx.data["candidate_ids"], ctx.data["ranking_validation_ids"],
                              ctx.data["cached_rewards"], method=method, config=c, cache_context=ctx.cache_context,
                              run_id=None, primary=ctx.primary)
    engine.load_state_dict(state, fork_arm="on_policy")
    started = time.time()
    ledger = None
    if ctx.is_primary:
        out.mkdir(parents=True, exist_ok=True)
        ledger = Ledger(out / "events.jsonl", run_id=task["task_id"], attempt_id=f"a{int(started)}",
                        gpu_type=ctx.gpu_type, measurement_status=ctx.measurement_status)
    ctx.event_sink = ledger.on_meter_event if ledger else None
    if hasattr(type(ctx.backend), "v10_progress"):
        ctx.backend.v10_progress = True
    if ctx.is_primary:
        print(f"v10 score: {task['which']} state of update {task['completed_update']}, seed {task['training_seed']}: "
              f"{c.scoring_prompts} candidates + {len(ctx.data['ranking_validation_ids'])} validation prompts",
              flush=True)
    try:
        check = engine.seq_pass("measure")
    finally:
        ctx.event_sink = None
    v8 = state.get("v8") or {}
    result = {"task_id": task["task_id"], "cohort": task["cohort_id"], "seed": task["training_seed"],
              "update": task["completed_update"], "which": task["which"], "source": task.get("source"),
              "snapshot_sha256": task["snapshot_sha256"], "state_phase": v8.get("phase"),
              "state_cache_version": (v8.get("cache_state") or {}).get("version"), "rule_sha256": sha,
              "check": check, "measurement_status": ctx.measurement_status, "wall_seconds": time.time() - started,
              "finished_at": utc_now()}
    ctx.primary(lambda: atomic_write_json(summary, result))
    return {"status": "measured", "path": str(summary)}
