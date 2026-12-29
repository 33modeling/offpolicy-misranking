"""Verify child output and report gaps in measured training and fixed evaluation rewards."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

from switching.common import atomic_write_json, read_json, read_jsonl, sha256_file, sha256_json
from . import h100_ops as ops
from .common import v9c


def check_reward(record, task):
    fields = {"checkpoint_hash": task["snapshot_sha256"], "completed_update": task["completed_update"],
              "responses_per_question": task["responses"]}
    if task["kind"] == "evaluate":
        fields.update(split=task["split"], evaluation_spec_hash=task["evaluation_spec_hash"])
    else:
        fields.update(suite=task["suite"], bench_spec_hash=task["bench_spec_hash"])
    if any(record.get(k) != value for k, value in fields.items()):
        raise ValueError("evaluation belongs to another snapshot or specification")
    counts, n = record["per_question_correct"], task["responses"]
    if (not isinstance(counts, dict) or not counts or record["n_questions"] != len(counts)
            or type(n) is not int or n < 1 or any(type(v) is not int or not 0 <= v <= n for v in counts.values())):
        raise ValueError("invalid evaluation counts")
    if task["kind"] == "evaluate" and sha256_json(sorted(counts)) != task["question_ids_hash"]:
        raise ValueError("evaluation question set changed")
    value = record["reward_fraction"]
    if type(value) not in (int, float) or not math.isclose(value, sum(counts.values()) / (len(counts) * n),
                                                           abs_tol=1e-12, rel_tol=0):
        raise ValueError("evaluation reward differs from counts")
    return value


def check_train(folder, task, *, verify_bytes=False):
    manifest = read_json(folder / "manifest.json")
    if any(manifest[key] != task[key] for key in ("run_id", "config_hash")):
        raise ValueError("training identity changed")
    start, step = task["parent"]["completed_update"], manifest["completed_updates"]
    budget = task.get("budget_cap_gpu_seconds") is not None
    floor = start if budget and task["method"].get("extension_of") else task["horizon"]
    if (type(step) is not int or not floor <= step <= (task.get("hard_cap") or task["horizon"])
            or manifest["status"] != ("completed_horizon" if step == task["horizon"] else "completed_budget")):
        raise ValueError(f"training stopped at {step} outside planned endpoint")
    rows = read_jsonl(folder / "snapshots.jsonl")
    snapshots = {r["completed_update"]: r for r in rows}
    if len(snapshots) != len(rows):
        raise ValueError("duplicate snapshot update")
    needed = {s for s in task["retain_updates"] if start < s <= step} | {step}
    missing = sorted(needed - snapshots.keys())
    if missing:
        raise ValueError(f"retained updates missing: {missing}")
    final = folder / snapshots[step]["path"]
    if not final.is_file() or not final.stat().st_size:
        raise ValueError(f"missing final weights {final}")
    index = folder / "resume-v9" / "checkpoints.json"
    if index.exists():
        doc = read_json(index)
        if "checksum" in doc and doc.pop("checksum") != sha256_json(doc):
            raise ValueError(f"damaged checkpoint index: {index}")
        if any(doc[k] != task[k] for k in ("run_id", "config_hash")) or doc["entries"][0]["step"] != step:
            raise ValueError(f"last checkpoint disagrees with manifest: {folder}")
    if index.exists() or verify_bytes:
        stat = final.stat()
        receipt = index.parent / "final-verified.json"
        expected = {"sha256": snapshots[step]["sha256"], "step": step, "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}
        # Recheck changed bytes and missed receipts. Status never writes to a run.
        if verify_bytes or not receipt.is_file() or read_json(receipt) != expected:
            if sha256_file(final) != expected["sha256"]:
                raise ValueError(f"snapshot hash mismatch: {final}")
            if verify_bytes and index.exists():
                atomic_write_json(receipt, expected)
    return start, step


def verify_child(cohort, task):
    root = v9c(cohort)
    kind = task["kind"]
    if kind == "train":
        check_train(root / "runs" / task["run_id"], task, verify_bytes=True)
    elif kind == "evaluate":
        path = root / "evaluations" / f"{task['snapshot_sha256'][:16]}__{task['evaluation_spec_hash'][:12]}.json"
        check_reward(read_json(path), task)
    elif kind == "bench":
        from .bench import result_path, suite_path
        suite = read_json(suite_path(root, task["suite"]))
        ids = suite["question_ids"]
        if not ids and suite.get("n_questions") == 0:
            return  # all questions excluded by the pre-existing benchmark protocol
        result = read_json(result_path(root, task))
        check_reward(result, task)
        if set(ids) != set(result["per_question_correct"]) or result["question_ids_hash"] != sha256_json(ids):
            raise ValueError("benchmark question set changed")
    else:
        out = root / task["out_dir"]
        doc = read_json(out / "summary.json")
        if any(doc[k] != task[k] for k in ("task_id", "snapshot_sha256")):
            raise ValueError("measurement identity changed")
        if kind == "measure":
            rows = read_jsonl(out / "rows.jsonl")
            if not rows or not len(rows) == len({r["prompt_id"] for r in rows}) == doc["n_prompts"]:
                raise ValueError("measurement rows missing or duplicated")
        elif doc["rule_sha256"] != task["rule_sha256"] or not doc["check"]:
            raise ValueError("missing score or rule changed")


def audit_curves(items, evidence=None):
    """Per continuation, relative to its start. A raw training reward never fills an evaluation gap."""
    held = defaultdict(set)
    runs = set()
    for it in items:
        snap = it.get("snapshot") or {}
        if evidence is not None and it.get("key") is not None:
            # Each stage has its own split and snapshot selection. A later
            # evaluation must not change the identity of an older observation.
            record = dict(id=f'{it["stage"]}/{it["cohort"]}/{it["key"]}', done=it["state"] == "done",
                          model=it["cohort"].split("_")[0])
            if it.get("eval_file") and record["done"]:
                record.update(required=["reward_fraction"], metrics={"reward_fraction": it.get("value")})
                if snap.get("sha256"):
                    record["config"] = snap["sha256"]
                if it["stage"] != "x20" and snap.get("update") is not None:
                    record["heldout"] = {snap["update"]: it.get("value")}
            evidence.append(record)
        if it["state"] != "done":
            continue
        rid = snap.get("run_id") or it.get("run_id")
        if not rid:
            continue
        key = (it["cohort"], rid)
        runs.add(key)
        if it.get("eval_file") and snap.get("update") and it["stage"] != "x20":
            held[key].add(snap["update"])
    for cohort, rid in sorted(runs):
        folder = v9c(cohort) / "runs" / rid
        if not (folder / "manifest.json").is_file():
            continue  # V8 reference arm
        try:
            task = read_json(folder / "manifest.json")["task"]
            start, end = check_train(folder, task)
            if end == start:
                continue
            train = {}
            seen = set()
            for row in read_jsonl(folder / "training_stats.jsonl"):
                step = row["completed_update"]
                if step <= start:
                    continue
                if type(step) is not int or step > end or step in seen:
                    yield f"{rid}: duplicate or out-of-range training update {step}"
                    continue
                seen.add(step)
                total, count = row["reward_sum"], row["valid_response_count"]
                if type(total) in (float, int) and type(count) is int and count > 0 and 0 <= total <= count:
                    train[step - start] = total / count
                else:
                    yield f"{rid}: no valid training reward at {step}"
            if len(seen) != end - start:
                yield f"{rid}: missing training updates ({len(seen)}/{end - start})"
            if evidence is not None:
                final = next(r for r in read_jsonl(folder / "snapshots.jsonl") if r["completed_update"] == end)
                row = dict(id=f"runs/{cohort}/{rid}", done=True, model=cohort.split("_")[0],
                           config=task["config_hash"], train={s + start: v for s, v in train.items()},
                           required=["training_reward"], metrics={"training_reward": train.get(end - start)},
                           outputs={"final": final["sha256"]})
                if task.get("training_seed") is not None:
                    row["seed"] = task["training_seed"]
                if task.get("method_id"):
                    row["arm"] = task["method_id"]
                # A time-capped arm need not consume its entire GPU allocation.
                if task.get("budget_cap_gpu_seconds") is None:
                    row.update(budget=task["horizon"] - start, used=end - start)
                evidence.append(row)
            fixed = [s - start for s in held[cohort, rid] if s > start]
            for problem in ops.audit_curve(list(train), fixed, end - start):
                yield f"{rid} (from {start}): {problem}"
        except (KeyError, IndexError, TypeError, OSError, ValueError) as exc:
            yield f"{rid}: incomplete records: {exc}"
