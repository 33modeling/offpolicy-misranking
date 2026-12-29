"""An evaluation that was killed continues from the questions it had finished (V9-003).

`execute_eval` (V8 runner) evaluates all questions of a snapshot in one call and writes the result file once at the
end. A Qwen MBPP X20 evaluation (300 questions x 32 responses) takes about 15 h on a 4xH100 node (V8 measured 15.5
GPU-hours for 8 responses; 4.2 h is the OLMo time) and nodes live about 3 to 9 hours, so it never finished: every attempt started again at question 1 (12-05..12-16: one task was
started over 30 times and no Qwen X20 evaluation finished).

Here each rank keeps the rewards of finished questions and appends them at an adaptive interval (V9_SAVE_SECONDS, default ceiling
3600; also on a stop signal and before every gather) to

    $V9/<cohort>/evaluations/partial/<snapshot16>__<spec12>/rank<r>of<w>.jsonl

and a later attempt reads them instead of generating again. The draw seed of a question is
`stream_seed(seed, rank, question)` and is set anew for every question (`torch_state.rollout_rng`), and ranks take
`ids[rank::world]`, so a question that is generated later gets the same draw as in an attempt that was never
killed. A stored line is used only for the same seed, response count, rank and verifier packages,
and only for a question this rank owns. The result file and its reward are computed by the unchanged V8 code from
the same per-question means.

The GPU seconds of the evaluation phase recorded for the last attempt cover only the questions it generated;
evaluation is outside every equal-compute budget (V8 `continuation_algorithm`). `V9_EVAL_RESUME=0` turns this off.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from . import h100_ops as ops
from .operations import progress
from .resume_rows import digest, matching, read_lines, scope, seal

PACKAGES = ("math-verify", "sympy", "latex2sympy2_extended", "antlr4-python3-runtime")


def enabled():
    return os.environ.get("V9_EVAL_RESUME", "1") != "0"


def save_seconds():
    return ops.interval(float(os.environ.get("V9_SAVE_SECONDS", "3600")))


def append_lines(path, lines):
    with open(path, "a") as handle:
        handle.write("".join(x + "\n" for x in lines))
        handle.flush()
        os.fsync(handle.fileno())


def partial_dir(cohort_root, task):
    if task.get("kind") == "bench":
        return Path(cohort_root) / "evaluations" / "partial" / f"bench-{task['task_id']}"
    return Path(cohort_root) / "evaluations" / "partial" / (f"{task['snapshot_sha256'][:16]}__"
                                                            f"{task['evaluation_spec_hash'][:12]}")


def verifier_packages():
    import importlib.metadata as metadata
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def end_torn_line(path):
    """A file whose last write was cut ends without a newline: close that line so the next record is its own line."""
    try:
        with open(path, "rb+") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                return
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
    except OSError:
        pass


def usable(row, *, seed, responses, packages):
    rewards = row.get("rewards")
    return (type(row.get("seed")) is int and row["seed"] == seed
            and type(row.get("responses")) is int and row["responses"] == responses and row.get("packages") == packages
            and isinstance(row.get("question"), str) and isinstance(rewards, list) and len(rewards) == responses
            and all(r in (0, 1, 0.0, 1.0) and not isinstance(r, bool) for r in rewards))


def _experiment(task):
    if task is None:
        return None
    return digest({k: task.get(k) for k in ("kind", "snapshot_sha256", "evaluation_spec_hash", "suite",
                                            "training_seed", "cohort_id", "run_id", "task_id")})


def _rows(directory, rank, world, info):
    return matching(directory, rank, world, info["ids"], info["context"], "question",
                    lambda r: usable(r, seed=info["seed"], responses=info["responses"], packages=info["packages"]))


def resumable_class(base_class, directory, task=None):
    """Subclass of a TorchBackend-like class (`evaluate` loops `ids[rank::world]` over `_rollout`, which returns
    `(sequences, rewards, start)`) that stores and reuses the rewards of finished questions."""
    import numpy as np

    class EvalResume(base_class):
        _v9_eval = None

        def evaluate(self, ids, *, seed, responses=8):
            rank, world = int(getattr(self, "rank", 0)), int(getattr(self, "world", 1))
            path = Path(directory) / f"rank{rank}of{world}.jsonl"
            mine = set(list(ids)[rank::world])
            packages = verifier_packages()
            experiment = _experiment(task)
            policy = None
            if task is None and getattr(self, "train_parameters", ()):
                from .step_resume import policy_digest
                policy = policy_digest(self)
            context = scope(self, directory, ids, [experiment, policy])
            info = dict(questions=len(ids), ids=list(ids), seed=seed, responses=responses, packages=packages,
                        context=context, experiment=experiment, world=world)
            stored = {p: row["rewards"] for p, (_, row) in _rows(directory, rank, world, info).items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            end_torn_line(path)
            if rank == 0:
                from switching.common import atomic_write_json
                atomic_write_json(path.parent / "total.json", dict(info, checksum=digest(info)))
            if stored:
                print(f"V9 evaluation resumes: rank {rank} reuses {len(stored)} of {len(mine)} finished question(s) "
                      f"from {path}", flush=True)
            self._v9_eval = {"path": path, "stored": stored, "context": context, "seed": seed, "responses": responses,
                             "packages": packages, "total": len(mine), "done": len(stored), "waiting": [], "last": time.monotonic()}
            if rank == 0:
                progress(len(stored), len(mine), stage="evaluation-rank0", saved=bool(stored))
            try:
                return super().evaluate(ids, seed=seed, responses=responses)
            finally:
                self._v9_save()
                self._v9_eval = None

        def _v9_save(self):
            state = self._v9_eval
            if state["waiting"]:
                append_lines(state["path"], state["waiting"])
                if int(getattr(self, "rank", 0)) == 0:
                    progress(state["done"], state["total"], stage="evaluation-rank0", saved=True)
            state["waiting"], state["last"] = [], time.monotonic()

        def _gather(self, local):
            # A rank may wait here for hours. A hard kill during the collective
            # skips evaluate's finally, so persist this rank's last batch first.
            if self._v9_eval is not None:
                self._v9_save()
            return super()._gather(local)

        def _rollout(self, prompt_id, responses, seed):
            state = self._v9_eval
            if state is None or responses != state["responses"] or seed != state["seed"]:
                return super()._rollout(prompt_id, responses, seed)
            if prompt_id in state["stored"]:
                return None, np.asarray(state["stored"][prompt_id], dtype=np.float64), None
            sequences, rewards, start = super()._rollout(prompt_id, responses, seed)
            values = [float(r) for r in np.asarray(rewards, dtype=np.float64).tolist()]
            row = dict(question=prompt_id, seed=seed, responses=responses, rewards=values, packages=state["packages"])
            line = json.dumps(seal(row, state["context"], int(getattr(self, "rank", 0)),
                                   int(getattr(self, "world", 1))), sort_keys=True)
            state["waiting"].append(line)
            state["done"] += 1
            if time.monotonic() - state["last"] >= save_seconds():
                self._v9_save()
            elif int(getattr(self, "rank", 0)) == 0:
                progress(state["done"], state["total"], stage="evaluation-rank0")
            if int(getattr(self, "rank", 0)) == 0 and (state["done"] % 5 == 0 or state["done"] == state["total"]):
                print(f"question {state['done']} of {state['total']} (rank 0; evaluation)",
                      flush=True)
            return sequences, rewards, start

    EvalResume.__name__ = f"EvalResume{base_class.__name__}"
    return EvalResume


def saved(cohort_root, task):
    """(saved questions, all questions or None) of an unfinished evaluation."""
    try:
        d = partial_dir(cohort_root, task)
        info = json.loads((d / "total.json").read_text())
        total = int(info["questions"])
        if "checksum" not in info:
            # Legacy totals did not store seed, verifier or prompt order. Never announce unvalidated rows.
            return 0, total
        if info.pop("checksum") != digest(info) or info["experiment"] not in (None, _experiment(task)):
            return 0, None
        world = int(os.environ.get("V9_NPROC", info["world"]))
        if world < 1 or len(info["ids"]) != total or not enabled():
            return 0, total
        ranks = range(min(world, total))
        return sum(len(_rows(d, r, world, info)) for r in ranks), total
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return 0, None


def install(cluster_child, cohort_root, task):
    """Make the backend class of this child resumable when the task is an evaluation. Returns True when installed."""
    need = {"evaluate": ("snapshot_sha256", "evaluation_spec_hash"), "bench": ("snapshot_sha256", "task_id")}
    if not enabled() or not all(task.get(k) for k in need.get(task.get("kind"), ("missing",))):
        return False
    original = cluster_child.protected_backend_class
    if getattr(original, "_v9_eval_resume", False):
        return True
    directory = partial_dir(cohort_root, task)

    def protected_backend_class(base_class):
        return resumable_class(original(base_class), directory, task)
    protected_backend_class._v9_eval_resume = True
    cluster_child.protected_backend_class = protected_backend_class
    return True
