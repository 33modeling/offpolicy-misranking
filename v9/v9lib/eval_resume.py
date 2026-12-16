"""An evaluation that was killed continues from the questions it had finished (V9-003).

`execute_eval` (V8 runner) evaluates all questions of a snapshot in one call and writes the result file once at the
end. A Qwen MBPP X20 evaluation (300 questions x 32 responses) takes about 4.2 h on a 4xH100 node; on nodes that
live shorter than that it never finished: every attempt started again at question 1 (12-05..12-16: one task was
started over 30 times and no Qwen X20 evaluation finished).

Here each rank appends the rewards of every finished question to

    $V9/<cohort>/evaluations/partial/<snapshot16>__<spec12>/rank<r>of<w>.jsonl

and a later attempt reads them instead of generating again. The draw seed of a question is
`stream_seed(seed, rank, question)` and is set anew for every question (`torch_state.rollout_rng`), and ranks take
`ids[rank::world]`, so a question that is generated later gets the same draw as in an attempt that was never
killed. A stored line is used only for the same seed, response count, rank, number of ranks and verifier packages,
and only for a question this rank owns. The result file and its reward are computed by the unchanged V8 code from
the same per-question means.

The GPU seconds of the evaluation phase recorded for the last attempt cover only the questions it generated;
evaluation is outside every equal-compute budget (V8 `continuation_algorithm`). `V9_EVAL_RESUME=0` turns this off.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGES = ("math-verify", "sympy", "latex2sympy2_extended", "antlr4-python3-runtime")


def enabled():
    return os.environ.get("V9_EVAL_RESUME", "1") != "0"


def partial_dir(cohort_root, task):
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


def read_lines(path):
    """Stored lines of one rank file; a torn last line (kill inside the write) is left out."""
    rows = []
    try:
        text = Path(path).read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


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
    return (row.get("seed") == seed and row.get("responses") == responses and row.get("packages") == packages
            and isinstance(row.get("question"), str) and isinstance(rewards, list) and len(rewards) == responses
            and all(r in (0, 1, 0.0, 1.0) and not isinstance(r, bool) for r in rewards))


def resumable_class(base_class, directory):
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
            stored = {}
            for row in read_lines(path):
                if usable(row, seed=seed, responses=responses, packages=packages) and row["question"] in mine:
                    stored[row["question"]] = [float(r) for r in row["rewards"]]
            path.parent.mkdir(parents=True, exist_ok=True)
            end_torn_line(path)
            if stored:
                print(f"V9 evaluation resumes: rank {rank} reuses {len(stored)} of {len(mine)} finished question(s) "
                      f"from {path}", flush=True)
            self._v9_eval = {"path": path, "stored": stored, "seed": seed, "responses": responses,
                             "packages": packages, "total": len(mine), "done": len(stored)}
            try:
                return super().evaluate(ids, seed=seed, responses=responses)
            finally:
                self._v9_eval = None

        def _rollout(self, prompt_id, responses, seed):
            state = self._v9_eval
            if state is None or responses != state["responses"] or seed != state["seed"]:
                return super()._rollout(prompt_id, responses, seed)
            if prompt_id in state["stored"]:
                return None, np.asarray(state["stored"][prompt_id], dtype=np.float64), None
            sequences, rewards, start = super()._rollout(prompt_id, responses, seed)
            values = [float(r) for r in np.asarray(rewards, dtype=np.float64).tolist()]
            line = json.dumps({"question": prompt_id, "seed": seed, "responses": responses, "rewards": values,
                               "packages": state["packages"]}, sort_keys=True)
            with open(state["path"], "a") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            state["done"] += 1
            if int(getattr(self, "rank", 0)) == 0 and (state["done"] % 5 == 0 or state["done"] == state["total"]):
                print(f"question {state['done']} of {state['total']} (rank 0; evaluation, saved per question)",
                      flush=True)
            return sequences, rewards, start

    EvalResume.__name__ = f"EvalResume{base_class.__name__}"
    return EvalResume


def install(cluster_child, cohort_root, task):
    """Make the backend class of this child resumable when the task is an evaluation. Returns True when installed."""
    if not enabled() or task.get("kind") != "evaluate" or not task.get("snapshot_sha256") \
            or not task.get("evaluation_spec_hash"):
        return False
    original = cluster_child.protected_backend_class
    if getattr(original, "_v9_eval_resume", False):
        return True
    directory = partial_dir(cohort_root, task)

    def protected_backend_class(base_class):
        return resumable_class(original(base_class), directory)
    protected_backend_class._v9_eval_resume = True
    cluster_child.protected_backend_class = protected_backend_class
    return True
