"""Task specifications of switch-v11."""

from __future__ import annotations

from v10lib import rule as v10rule
from v10lib.tasks import FAMILY

from . import spec


def seq_block(arm):
    return {"arm": arm, "rule_sha256": v10rule.load_rule()[1], "decide": True, "refresh": False, "two_way": False}


def train(cfg, *, role, seed, arm, base, parent, horizon, stage, block=None, seq=False, interval=None, budget_cap=None,
          cost_offset=None, extra=None, **top):
    """Training task. `base`: V8 method id that gives the selector and the family; `block`: the `v11` part of the method
    (None: a plain V8 method under a V11 role); `seq`: the frozen V10 statistic decides (SEQ, or block["rule"]).
    The run id hashes the block and the extra task fields, so other settings are always another run."""
    from switching import matrix as mx
    from switching.common import sha256_json
    more = dict(extra or {})
    if seq:
        more.update(destination="sr", family=FAMILY, monitor=False, v10=seq_block(arm))
    if block is not None:
        more["v11"] = {"arm": arm, "spec_sha256": spec.sha(), **block}
        if (block.get("batch") or {}).get("kind") == "periodic":
            more["family"] = FAMILY
    task = mx.train_task(cfg, role=role, seed=seed, method_id=base, parent=parent, horizon=horizon, stage=stage,
                         interval=interval, budget_cap=budget_cap, cost_offset=cost_offset, extra=more or None)
    named = {k: v for k, v in (block or {}).items()}
    if named or seq or top or arm != base:
        task["config_hash"] = sha256_json([task["config_hash"], named, bool(seq), more.get("v10"), top, arm])
        task["method_id"] = arm
        task["run_id"] = f"{cfg['cohort_id']}.{role}.s{seed}.{arm}.{task['config_hash'][:10]}"
    task.update(top)
    return task


def measure_id(kind, cohort, seed, name, snap_sha, body):
    from switching.common import sha256_json
    h = sha256_json({"kind": kind, "snapshot": snap_sha, **body})
    return f"{kind}.{cohort}.s{seed}.{name}.{h[:8]}"
