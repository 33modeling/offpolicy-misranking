"""V10 task specifications (the queue's planners and the tests build tasks here)."""

from __future__ import annotations

from . import rule as rule_mod

FAMILY = "fixed_srrefresh"     # ledger components of a v10 arm: on_selection, training, cache_refresh (+ shared)


def arm_block(arm, rule=None, sha=None):
    if rule is None:
        rule, sha = rule_mod.load_rule()
    spec = rule["arms"][arm]
    return {"arm": arm, "rule_sha256": sha, "decide": bool(spec.get("decide")),
            "refresh": bool(spec.get("refresh")), "two_way": bool(spec.get("two_way"))}


def seq_task(cfg, *, role, seed, arm, parent, horizon, stage, interval=None, deps=()):
    """Training task of a v10 arm: Alignment from `parent` (the seed's 25-update prefix), the frozen rule deciding
    at every refresh. Identity: the V8 on_continued task with the v10 block in the method (the block and so the
    rule file's SHA-256 enter method_hash, config_hash and run_id; the manifest stores the whole task)."""
    from switching import matrix as mx
    block = arm_block(arm)
    task = mx.train_task(cfg, role=role, seed=seed, method_id="on_continued", parent=parent, horizon=horizon,
                         stage=stage, interval=interval, deps=deps,
                         extra={"destination": "sr", "family": FAMILY, "monitor": False, "v10": block})
    task["method_id"] = arm
    task["run_id"] = f"{cfg['cohort_id']}.{role}.s{seed}.{arm}.{task['config_hash'][:10]}"
    return task
