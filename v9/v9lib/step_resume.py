"""A long generation or scoring block inside a training update continues after a kill (V9-005).

A training saves its state after every update, but one update can hold a block that is itself hours long: the SR cache
rebuild of X16 generates for the whole candidate pool (Qwen about 4.5 h on 4xH100) and an On selection scores 40
candidates plus the validation prompts (Qwen about 1.4 h). Nodes live between about 3 and 9 hours, so a killed block
used to start again from its first prompt, and a rebuild longer than the node's life never ended.

Each rank keeps the result of every finished prompt of such a block and appends them at an adaptive interval
(V9_SAVE_SECONDS, default ceiling 3600; also on a stop signal and before every gather) to

    $V9/<cohort>/partial-updates/<run_id>/rank<r>of<w>.jsonl

(evaluate: the rewards; score_gradients: the projected gradient). A later attempt takes a prompt from there only when
the block is the same: kind, draw seed (it contains the update), response count, group size, verifier packages and the
SHA-256 of the trainable parameters. The draw seed of a prompt is set anew per prompt (`rollout_rng`), so the prompts
that are still generated get the draws of an attempt that was never killed. JSON keeps float64 values exactly.

Cost: equal-compute budgets read the GPU seconds of these blocks, and the events of a killed phase are not counted.
The seconds each stored prompt took are therefore added to the meter's clock when it is reused, inside the same phase,
so the block is charged as if one attempt had done all of it. Blocks under MIN_PROMPTS prompts are left alone, as is
the training step itself. `V9_EVAL_RESUME=0` turns this off.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from .eval_resume import append_lines, enabled, end_torn_line, read_lines, save_seconds, verifier_packages
from .operations import progress
from .resume_rows import digest, finite, matching, scope, seal

MIN_PROMPTS = 12


def partial_dir(cohort_root, run_id):
    return Path(cohort_root) / "partial-updates" / str(run_id)


def policy_digest(backend):
    digest = hashlib.sha256()
    for name, p in backend.train_parameters:
        digest.update(name.encode())
        digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def credit(meter, seconds):
    """Advance the meter's clock by work that an earlier attempt did (it lands in the open stage and phase)."""
    if not hasattr(meter, "_v9_credit"):
        meter._v9_credit = 0.0
        base = meter.clock
        meter.clock = lambda: base() + meter._v9_credit
    if getattr(meter, "active", False):
        with meter.stage("generation"):
            meter._v9_credit += float(seconds)


def _valid(row, key, dim):
    values, seconds = row.get("value"), row.get("seconds")
    if row.get("key") != key or not finite(seconds) or seconds < 0 or not isinstance(values, list):
        return False
    if key["kind"] == "evaluate":
        return len(values) == key["responses"] and all(finite(v) and v in (0, 1) for v in values)
    return len(values) == dim and all(finite(v) for v in values)


def resumable_class(base_class, directory, experiment=None):
    import numpy as np
    # the projected gradient of a prompt is rebuilt from the _project calls; only for a backend that adds them up so
    try:
        source = "".join(inspect.getsource(c.__dict__["score_gradients"]) for c in base_class.__mro__
                         if "score_gradients" in c.__dict__)
        scoring = "projected += self._project(name, gradient)" in source
    except (OSError, TypeError):
        scoring = False

    class StepResume(base_class):
        _v9_step = None
        _v9_waiting = ()      # finished rows that are not in the file yet (they outlive one block of an update)
        _v9_last = None

        def _v9_open(self, kind, ids, **spec):
            rank, world = int(getattr(self, "rank", 0)), int(getattr(self, "world", 1))
            mine = list(ids)[rank::world]
            key = {"kind": kind, **spec, "packages": verifier_packages(), "policy": policy_digest(self)}
            context = scope(self, directory, ids, [experiment, bool(getattr(self, "v10_split", False))])
            path = Path(directory) / f"rank{rank}of{world}.jsonl"
            self._v9_rank_path = path
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = read_lines(path)
            # one block at a time is kept: the selection of one update has several (validation, candidates), so rows
            # of the same policy stay and rows of an earlier policy are dropped
            keep = [r for r in rows if isinstance(r.get("key"), dict) and r["key"].get("policy") == key["policy"]]
            if len(keep) != len(rows):
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "w") as handle:
                    handle.writelines(json.dumps(r) + "\n" for r in keep)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            end_torn_line(path)
            self._v9_waiting = [r for r in self._v9_waiting if r["key"]["policy"] == key["policy"]]
            if self._v9_last is None:
                self._v9_last = time.monotonic()
            found = matching(directory, rank, world, ids, context, "prompt",
                             lambda r: _valid(r, key, getattr(self, "projection_dim", None)),
                             local=keep + self._v9_waiting)
            stored = {p: row for p, (_, row) in found.items()}
            if stored:
                print(f"V9 update resumes: rank {rank} reuses {len(stored)} of {len(mine)} finished prompt(s) of this "
                      f"{kind} block from {path}", flush=True)
            self._v9_step = {"kind": kind, "key": key, "path": path, "stored": stored, "open": None, "reused": {},
                             "sources": {p: size for p, (size, _) in found.items()}, "context": context,
                             "rank": rank, "world": world,
                             "done": 0, "completed": len(stored), "stage": f"{kind}-rank0-{context[:12]}-{spec['seed']}",
                             "total": len(mine), "responses": spec["responses"], "seed": spec["seed"]}

        def _v9_write(self, prompt, value, seconds):
            s = self._v9_step
            row = {"key": s["key"], "prompt": prompt, "value": value, "seconds": seconds}
            split = getattr(self, "_v10", None)
            if s["kind"] == "score" and split is not None:
                # The V10 scorer writes its companion vector before this projection.
                self._v10_close(split)
                row["half"] = digest(split["done"][prompt])
            self._v9_waiting.append(seal(row, s["context"], s["rank"], s["world"]))
            s["completed"] += 1
            if time.monotonic() - self._v9_last >= save_seconds():
                self._v9_save(s["path"])
            elif s["rank"] == 0:
                progress(s["completed"], s["total"], stage=s["stage"])

        def _v9_save(self, path):
            if self._v9_waiting:
                append_lines(path, [json.dumps(r) for r in self._v9_waiting])
                s = self._v9_step
                if s is not None and s["rank"] == 0:
                    progress(s["completed"], s["total"], stage=s["stage"], saved=True)
            self._v9_waiting, self._v9_last = [], time.monotonic()

        def _v9_save_pending(self):
            # Between blocks _v9_step is None, but earlier completed prompts
            # can still be waiting for the hourly flush. Never save an open prompt.
            if self._v9_waiting:
                self._v9_save(self._v9_rank_path)

        def _v9_flush(self):
            """The prompt being scored is finished when the next one starts or the results are gathered."""
            s = self._v9_step
            if s["open"] is not None:
                prompt, vector, began = s["open"]
                s["open"] = None
                s["computed"] = {**s.get("computed", {}), prompt: vector}
                self._v9_write(prompt, vector.tolist(), time.perf_counter() - began)

        def _rollout(self, prompt_id, responses, seed):
            s = self._v9_step
            if s is None or responses != s["responses"] or seed != s["seed"]:
                return super()._rollout(prompt_id, responses, seed)
            if s["kind"] == "score":
                self._v9_flush()
            s["done"] += 1
            if int(getattr(self, "rank", 0)) == 0 and (s["done"] % 10 == 0 or s["done"] == s["total"]):
                print(f"{s['kind']} block: {s['done']} / {s['total']} on rank 0", flush=True)
            row = s["stored"].get(prompt_id)
            if row is not None:
                credit(self.cost_meter, row["seconds"])
                if s["kind"] == "evaluate":
                    return None, np.asarray(row["value"], dtype=np.float64), None
                s["reused"][prompt_id] = np.asarray(row["value"], dtype=np.float64)
                return None, np.zeros(responses), None      # no advantage: no forward or backward pass
            began = time.perf_counter()
            sequences, rewards, start = super()._rollout(prompt_id, responses, seed)
            if s["kind"] == "evaluate":
                self._v9_write(prompt_id, np.asarray(rewards, dtype=np.float64).tolist(), time.perf_counter() - began)
            else:
                s["open"] = (prompt_id, np.zeros(self.projection_dim, dtype=np.float64), began)
            return sequences, rewards, start

        def _project(self, name, gradient):
            # The frozen scorer reads 256K floats per iteration. Stage one bounded
            # tensor per copy, preserving its NumPy RNG draws and reduction order.
            if (getattr(gradient, "is_cuda", False)
                    and 262144 < gradient.numel() <= 64 * 1024 * 1024):
                gradient = gradient.detach().cpu()
            out = super()._project(name, gradient)
            s = self._v9_step
            if s is not None and s["open"] is not None:
                s["open"][1][:] += out
            return out

        def _gather(self, local):
            s = self._v9_step
            if s is not None and s["kind"] == "score":
                self._v9_flush()
                for prompt, vector in s.get("computed", {}).items():
                    if not np.array_equal(vector, local[prompt]):
                        s["path"].unlink(missing_ok=True)
                        self._v9_waiting = []
                        raise RuntimeError(f"stored scoring gradient of {prompt} differs from the computed one")
                local = {p: s["reused"].get(p, v) for p, v in local.items()}
            if s is not None:
                # SIGKILL during an all-gather bypasses every exception and finally handler.
                self._v9_save_pending()
            return super()._gather(local)

        def evaluate(self, ids, *, seed, responses=8):
            if len(ids) < MIN_PROMPTS:
                return super().evaluate(ids, seed=seed, responses=responses)
            self._v9_open("evaluate", ids, seed=seed, responses=responses)
            try:
                return super().evaluate(ids, seed=seed, responses=responses)
            except BaseException:
                self._v9_save(self._v9_step["path"])
                raise
            finally:
                self._v9_step = None

        def score_gradients(self, ids, *, responses, group_size, seed):
            if not scoring or len(ids) < MIN_PROMPTS:
                return super().score_gradients(ids, responses=responses, group_size=group_size, seed=seed)
            self._v9_open("score", ids, seed=seed, responses=responses, group_size=group_size)
            try:
                return super().score_gradients(ids, responses=responses, group_size=group_size, seed=seed)
            except BaseException:
                self._v9_save(self._v9_step["path"])
                raise
            finally:
                self._v9_step = None

    StepResume.__name__ = f"StepResume{base_class.__name__}"
    return StepResume


def install(cluster_child, cohort_root, task):
    """Wrap the backend class of a training child. Returns True when installed."""
    if not enabled() or task.get("kind", "train") != "train" or not task.get("run_id"):
        return False
    original = cluster_child.protected_backend_class
    if getattr(original, "_v9_step_resume", False):
        return True
    directory = partial_dir(cohort_root, task["run_id"])

    fields = ("run_id", "training_seed", "cohort_id", "method_id", "method", "input_bundle", "learning_rate_override")
    experiment = digest({k: task.get(k) for k in fields})

    def protected_backend_class(base_class):
        return resumable_class(original(base_class), directory, experiment)
    protected_backend_class._v9_step_resume = True
    cluster_child.protected_backend_class = protected_backend_class
    return True
