"""V10 task specifications (the queue's planners and the tests build tasks here)."""

from __future__ import annotations

from . import rule as rule_mod

# The rule file (sha256) whose run ids and e1 folders carry no rule part: every V10 run so far was named without one,
# and those names must stay valid. Results of any other rule file get the suffix of `rule_suffix`.
UNNAMED_RULE = "cd4fbac6e06f883871196ee1ee56fbd9a12e71e44b571a457cb0c4a5194f650a"
FAMILY = "fixed_srrefresh"     # ledger components of a v10 arm: on_selection, training, cache_refresh (+ shared)


def arm_block(arm, rule=None, sha=None):
    if rule is None:
        rule, sha = rule_mod.load_rule()
    # Distinct versioned controls inherit only Seq's measurement protocol.
    # Do not change the frozen file or the identity of existing experiments.
    spec = rule["arms"]["seq" if arm in ("three_v1", "budget_v1") else arm]
    return {"arm": arm, "rule_sha256": sha, "decide": bool(spec.get("decide")),
            "refresh": bool(spec.get("refresh")), "two_way": bool(spec.get("two_way"))}


def rule_suffix(sha, recorded=None):
    """Name part of a result made with rule file `sha`; `recorded` = rule of the result that already holds the plain
    name (None: no such result). A result of an older rule keeps its name, so the new one gets its own."""
    return "" if sha == UNNAMED_RULE and recorded in (None, sha) else f"-r{sha[:8]}"


def run_rule(root, run_id):
    """rule_sha256 recorded in the manifest of a run, None when there is no such run."""
    from switching import matrix as mx
    man = mx.manifest(root, run_id)
    if man is None:
        return None
    return ((man.get("task", {}).get("method") or {}).get("v10") or {}).get("rule_sha256") or "unrecorded"


def seq_task(cfg, *, role, seed, arm, parent, horizon, stage, interval=None, deps=(), root=None):
    """Training task of a v10 arm: Alignment from `parent` (the seed's 25-update prefix), the frozen rule deciding
    at every refresh. Identity: the V8 on_continued task with the v10 block in the method. The manifest stores the
    whole task with the rule file's SHA-256, but method_hash and config_hash do not read the block (12-25), so a run
    of an older rule file has the same plain run id: `root` (the cohort's V9 root) is looked up and the run id gets
    the rule suffix when that name belongs to another rule."""
    from switching import matrix as mx
    block = arm_block(arm)
    task = mx.train_task(cfg, role=role, seed=seed, method_id="on_continued", parent=parent, horizon=horizon,
                         stage=stage, interval=interval, deps=deps,
                         extra={"destination": "sr", "family": FAMILY, "monitor": False, "v10": block})
    task["method_id"] = arm
    task["run_id"] = f"{cfg['cohort_id']}.{role}.s{seed}.{arm}.{task['config_hash'][:10]}"
    sha = block["rule_sha256"]
    task["run_id"] += rule_suffix(sha, None if root is None else run_rule(root, task["run_id"]))
    return task
