"""Half sums of the Alignment scoring gradient, taken inside the scoring pass that already runs.

The frozen scorer (srgc_rebuttal.torch_backend.TorchBackend.score_gradients, also under the Qwen, Llama and Gemma
backends, which change `_logps_batch` only) does, per prompt: one rollout of R responses, leave-one-out advantages,
one backward per micro-batch of responses with a nonzero advantage, the dense gradients added up, one projection
per parameter. `half_class` wraps the backend class without touching that code and without changing its result:

  p_j   the vector the scorer returns, bit for bit what it returns without this wrapper
  p_j^A the same sum over the responses of half A only (rule `split`: responses 0 .. R/2-1); p_j^B = p_j - p_j^A

How p^A is obtained, per prompt (advantages are known after the rollout):
  no response of half A has a nonzero advantage      p^A = 0            nothing is computed
  no response of half B has a nonzero advantage      p^A = p            nothing is computed
  both halves have some                              the gradients of the half-A micro-batches are added up on the
      host (read from the scorer's own torch.autograd.grad results: no extra backward pass, no extra GPU memory)
      and projected during the scorer's own projection of that parameter with the same bucket and sign draws
      (one more bincount per chunk). If the scorer does not draw them the audited way, or the first comparison
      with a separate projection differs, the process falls back to a separate projection of the half-A sum.
  a micro-batch holding responses of both halves     one extra backward pass for its half-A part (counted;
      cannot happen when the micro-batch size divides the leave-one-out group, as in every plan: 1 or 2 into 4)

With the V9 step-resume wrapper above this class (v9lib/step_resume.py), a prompt whose p was saved by a killed
attempt is not scored again, so its p^A is saved too: `<partial-updates>/<run>/v10-half-rank<r>of<w>.jsonl`, one
line per prompt, appended before the prompt's p can reach the step-resume file. The key is the block (draw seed,
responses, group size) and the SHA-256 of the trainable parameters.

Ranks: every rank adds its own halves to the dictionary the scorer gathers (one more key per rank in the same
all_gather_object call; no additional collective) and takes them out again before the scorer returns.
`toy_half_class` does the same for the numpy ToyBackend (CPU software checks).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import time

from . import rule as rule_mod

KEY = "\x00v10-half-rank"          # never a prompt id
FILE = "v10-half-rank{rank}of{world}.jsonl"


class _SketchTap:
    """Stands in for the generator the scorer's `_project` creates: hands every draw through unchanged and applies
    the same buckets and signs to a second (half-A) gradient. `ok` turns False on any call pattern other than
    integers(dim, size=n) followed by choice([-1.0, 1.0], size=n)."""

    def __init__(self, generator, flat, dim, np):
        self._g, self._flat, self._dim, self._np = generator, flat, dim, np
        self._buckets, self._offset = None, 0
        self.ok, self.seconds = True, 0.0
        self.output = np.zeros(dim, dtype=np.float64)

    def integers(self, *a, **k):
        out = self._g.integers(*a, **k)
        if self._buckets is not None or len(a) != 1 or a[0] != self._dim or set(k) != {"size"}:
            self.ok = False
        self._buckets = out
        return out

    def choice(self, *a, **k):
        out = self._g.choice(*a, **k)
        b, self._buckets = self._buckets, None
        if b is None or len(a) != 1 or list(a[0]) != [-1.0, 1.0] or set(k) != {"size"} or len(out) != len(b):
            self.ok = False
            return out
        if self.ok:
            began = time.perf_counter()
            n = len(b)
            chunk = self._flat[self._offset:self._offset + n].numpy()
            if len(chunk) != n:
                self.ok = False
            else:
                self.output += self._np.bincount(b, weights=chunk * out, minlength=self._dim)
                self._offset += n
            self.seconds += time.perf_counter() - began
        return out

    def __getattr__(self, name):          # anything else: not the audited sketch
        self.ok = False
        return getattr(self._g, name)

    def complete(self):
        return self.ok and self._buckets is None and self._offset == self._flat.numel()


@contextmanager
def _generator_tap(np, flat, dim):
    """np.random.default_rng returns a _SketchTap for the one generator `_project` creates inside this block."""
    original = np.random.default_rng
    made = []

    def default_rng(*a, **k):
        tap = _SketchTap(original(*a, **k), flat, dim, np)
        made.append(tap)
        return tap
    np.random.default_rng = default_rng
    try:
        yield made
    finally:
        np.random.default_rng = original


class _Prompt:
    def __init__(self, prompt, sequences, advantages, a_set, n_params, np):
        self.prompt = prompt
        self.index = {id(s): i for i, s in enumerate(sequences)}
        self.adv = advantages
        active = [i for i, a in enumerate(advantages) if a != 0]
        in_a = [i for i in active if i in a_set]
        self.mode = "zero" if not in_a else "total" if len(in_a) == len(active) else "vector"
        self.acc = [None] * n_params      # host-side sum of the half-A gradients (mode "vector" only)
        self.seen = [False] * n_params    # parameters the scorer will project for this prompt
        self.batch, self.values = None, None
        self.projected, self.pa = 0, None
        self.closed = False


def half_class(base_class, directory=None):
    """Subclass of a TorchBackend-like class. `directory`: where finished half vectors are kept for a later attempt
    (None: not kept; then nothing above this class may skip a prompt)."""
    import numpy as np
    import torch

    class HalfSplit(base_class):
        v10_split = False        # set by the engine around the Alignment candidate scoring call
        v10_progress = False     # scoring-only tasks: print a moving count (trainings: the step-resume class does)
        v10_last = None          # {"half_a": {prompt: vector}, "extra_seconds", "extra_backward", ...} of that call
        _v10 = None
        _v10_mode = "tap"        # process-wide: "tap" (shared draws) or "separate" (second projection)
        _v10_checked = False

        # ---- one scoring block
        def score_gradients(self, ids, *, responses, group_size, seed):
            if not self.v10_split:
                return super().score_gradients(ids, responses=responses, group_size=group_size, seed=seed)
            a_idx, _ = rule_mod.half_indices(responses, group_size)
            rank, world = int(getattr(self, "rank", 0)), int(getattr(self, "world", 1))
            st = {"ids": list(ids), "mine": list(ids)[rank::world], "responses": responses, "group": group_size,
                  "seed": seed, "a": set(a_idx), "cur": None, "done": {}, "extra_seconds": 0.0, "extra_backward": 0,
                  "taps": 0, "separate": 0, "rank": rank, "world": world, "stored": {}, "path": None, "key": None,
                  "started": 0}
            if directory is not None:
                self._v10_open(st)
            self._v10, self.v10_last = st, None
            params = [p for _, p in self.score_parameters]
            original = torch.autograd.grad

            def grad(outputs, inputs, *a, **k):
                cur = st["cur"]
                same = (cur is not None and cur.batch is not None and len(inputs) == len(params)
                        and all(x is y for x, y in zip(inputs, params)))
                if not same:
                    return original(outputs, inputs, *a, **k)
                idx, values = cur.batch, cur.values
                cur.batch = cur.values = None
                in_a = [i for i in idx if i in st["a"]]
                part = None
                if cur.mode == "vector" and in_a and len(in_a) != len(idx):
                    # a micro-batch with responses of both halves: its half-A part needs its own backward pass
                    began = time.perf_counter()
                    objective = sum(lp.sum() * (float(cur.adv[i]) / responses)
                                    for i, lp in zip(idx, values) if i in st["a"])
                    part = original(objective, inputs, allow_unused=True, retain_graph=True)
                    st["extra_backward"] += len(in_a)
                    st["extra_seconds"] += time.perf_counter() - began
                gradients = original(outputs, inputs, *a, **k)
                began = time.perf_counter()
                for j, g in enumerate(gradients):
                    if g is not None:
                        cur.seen[j] = True
                if cur.mode == "vector" and in_a:
                    for j, g in enumerate(gradients if part is None else part):
                        if g is None:
                            continue
                        host = g.detach().to("cpu", torch.float32, copy=True)
                        if cur.acc[j] is None:
                            cur.acc[j] = host
                        else:
                            cur.acc[j].add_(host)
                st["extra_seconds"] += time.perf_counter() - began
                return gradients
            torch.autograd.grad = grad
            try:
                return super().score_gradients(ids, responses=responses, group_size=group_size, seed=seed)
            finally:
                torch.autograd.grad = original
                self._v10 = None

        # ---- the scorer's calls, per prompt
        def _rollout(self, prompt_id, responses, seed):
            st = self._v10
            if st is None or responses != st["responses"] or seed != st["seed"]:
                return super()._rollout(prompt_id, responses, seed)
            self._v10_close(st)
            out = super()._rollout(prompt_id, responses, seed)
            sequences, rewards, _ = out
            from srgc_rebuttal.objectives import loo_advantages
            cur = _Prompt(prompt_id, sequences, loo_advantages(rewards, st["group"]), st["a"],
                          len(self.score_parameters), np)
            cur.names = {name: j for j, (name, _) in enumerate(self.score_parameters)}
            st["cur"] = cur
            st["started"] += 1
            if (self.v10_progress and st["rank"] == 0
                    and (st["started"] % 10 == 0 or st["started"] == len(st["mine"]))):
                print(f"v10 scoring: prompt {st['started']} of {len(st['mine'])} on rank 0", flush=True)
            if cur.mode != "vector":
                self._v10_finish(st, cur)       # known now, kept before the prompt's p exists
            return out

        def _logps_batch(self, sequences, start):
            values = super()._logps_batch(sequences, start)
            st = self._v10
            cur = st["cur"] if st is not None else None
            if cur is not None and not cur.closed:
                try:
                    cur.batch = [cur.index[id(s)] for s in sequences]
                except KeyError:
                    raise RuntimeError("v10 half split: the scorer passed a response this rollout did not "
                                       "return") from None
                cur.values = values
            return values

        def _project(self, name, gradient):
            st = self._v10
            cur = st["cur"] if st is not None else None
            if cur is None or cur.closed or cur.mode != "vector":
                return super()._project(name, gradient)
            cur.projected += 1
            ga = cur.acc[cur.names[name]]
            if cur.pa is None:
                cur.pa = np.zeros(self.projection_dim, dtype=np.float64)
            if ga is None:
                out = super()._project(name, gradient)
            elif type(self)._v10_mode == "separate":
                out = super()._project(name, gradient)
                began = time.perf_counter()
                cur.pa += super()._project(name, ga)
                st["extra_seconds"] += time.perf_counter() - began
                st["separate"] += 1
            else:
                with _generator_tap(np, ga.reshape(-1), self.projection_dim) as made:
                    out = super()._project(name, gradient)
                tap = made[0] if len(made) == 1 else None
                good = tap is not None and tap.complete()
                if good and not type(self)._v10_checked:
                    # once per process: the shared-draw projection must equal a separate one, bit for bit
                    began = time.perf_counter()
                    good = bool(np.array_equal(tap.output, super()._project(name, ga)))
                    st["extra_seconds"] += time.perf_counter() - began
                    type(self)._v10_checked = good
                if good:
                    cur.pa += tap.output
                    st["extra_seconds"] += tap.seconds
                    st["taps"] += 1
                else:
                    type(self)._v10_mode = "separate"
                    if st["rank"] == 0:
                        print("v10 half split: this scorer does not draw its projection the audited way; half A "
                              "is projected separately from here on (same values, one more projection per "
                              "prompt)", flush=True)
                    began = time.perf_counter()
                    cur.pa += super()._project(name, ga)
                    st["extra_seconds"] += time.perf_counter() - began
                    st["separate"] += 1
            cur.acc[cur.names[name]] = None
            if cur.projected == sum(cur.seen):
                self._v10_finish(st, cur)       # before the scorer stores p for this prompt
            return out

        def _gather(self, local):
            st = self._v10
            if st is None:
                return super()._gather(local)
            self._v10_close(st)
            st["cur"] = None
            halves = {}
            for prompt in st["mine"]:
                row = st["done"].get(prompt) or st["stored"].get(prompt)
                if row is None:
                    self._v10_drop(st)
                    raise RuntimeError(f"v10 half split: no half vector for {prompt}, a prompt an earlier attempt "
                                       "had scored; the saved partial block was removed and the next attempt "
                                       "scores it again")
                halves[prompt] = row
            payload = {"halves": halves, "extra_seconds": st["extra_seconds"],
                       "extra_backward": st["extra_backward"], "taps": st["taps"], "separate": st["separate"],
                       "reused": sum(1 for p in st["mine"] if p not in st["done"])}
            merged = super()._gather({**local, f"{KEY}{st['rank']}": payload})
            half_a, totals = {}, {"extra_seconds": 0.0, "extra_backward": 0, "taps": 0, "separate": 0, "reused": 0}
            modes = {"zero": 0, "total": 0, "vector": 0}
            for key in [k for k in merged if isinstance(k, str) and k.startswith(KEY)]:
                part = merged.pop(key)
                for name in totals:
                    totals[name] += part[name]
                for prompt, row in part["halves"].items():
                    modes[row["mode"]] += 1
                    if row["mode"] == "zero":
                        half_a[prompt] = np.zeros(self.projection_dim, dtype=np.float64)
                    elif row["mode"] == "total":
                        half_a[prompt] = np.array(merged[prompt], dtype=np.float64, copy=True)
                    else:
                        half_a[prompt] = np.asarray(row["value"], dtype=np.float64)
            if set(half_a) != set(st["ids"]):
                raise RuntimeError("v10 half split: the gathered halves do not cover the scored prompts")
            self.v10_last = {"half_a": half_a, "modes": modes, "split_mode": type(self)._v10_mode, **totals}
            return merged

        # ---- bookkeeping
        def _v10_finish(self, st, cur):
            if cur.closed:
                return
            cur.closed = True
            row = {"mode": cur.mode}
            if cur.mode == "vector":
                row["value"] = (cur.pa if cur.pa is not None else np.zeros(self.projection_dim)).tolist()
            st["done"][cur.prompt] = row
            cur.acc, cur.values, cur.batch = [], None, None
            if st["path"] is not None:
                from v9lib.eval_resume import append_lines
                append_lines(st["path"], [json.dumps({"key": st["key"], "prompt": cur.prompt, **row})])

        def _v10_close(self, st):
            cur = st["cur"]
            if cur is not None and not cur.closed:
                if cur.mode == "vector" and cur.projected != sum(cur.seen):
                    raise RuntimeError(f"v10 half split: {cur.prompt} was projected for {cur.projected} of "
                                       f"{sum(cur.seen)} parameters; the scorer is not the audited loop")
                self._v10_finish(st, cur)

        def _v10_open(self, st):
            from v9lib.eval_resume import end_torn_line, read_lines
            from v9lib.step_resume import policy_digest
            from v9lib.resume_rows import digest, finite
            import os
            from pathlib import Path
            path = Path(directory) / FILE.format(rank=st["rank"], world=st["world"])
            path.parent.mkdir(parents=True, exist_ok=True)
            key = {"seed": st["seed"], "responses": st["responses"], "group_size": st["group"],
                   "policy": policy_digest(self)}
            rows = read_lines(path)
            keep = [r for r in rows if isinstance(r.get("key"), dict) and r["key"].get("policy") == key["policy"]]
            if len(keep) != len(rows):          # rows of an earlier policy state are dropped
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "w") as handle:
                    handle.writelines(json.dumps(r) + "\n" for r in keep)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            end_torn_line(path)
            step = getattr(self, "_v9_step", None)
            if step is not None:
                # A reused projection needs its own half from the same rank and layout.
                # No other file is modified when the number of ranks changes.
                for world in set(step["sources"].values()):
                    source = keep if world == st["world"] else read_lines(
                        Path(directory) / FILE.format(rank=st["rank"], world=world))
                    for r in source:
                        p = r.get("prompt")
                        if not isinstance(p, str) or step["sources"].get(p) != world or r.get("key") != key:
                            continue
                        half = {k: r[k] for k in ("mode", "value") if k in r}
                        v = half.get("value")
                        if half.get("mode") == "vector":
                            if not isinstance(v, list) or len(v) != self.projection_dim or not all(finite(x) for x in v):
                                continue
                        elif half.get("mode") not in ("total", "zero"):
                            continue
                        check = step["stored"][p].get("half")
                        if (check is None and world == st["world"]) or check == digest(half):
                            st["stored"][p] = half
                for p, world in step["sources"].items():
                    if world != st["world"] and p not in st["stored"]:
                        # An incomplete foreign pair must be regenerated without dropping this rank's good work.
                        step["stored"].pop(p, None)
            st["path"], st["key"] = path, key

        def _v10_drop(self, st):
            from pathlib import Path
            if directory is None:
                return
            for path in Path(directory).glob(f"*rank{st['rank']}of{st['world']}.jsonl"):
                path.unlink(missing_ok=True)
            if hasattr(self, "_v9_waiting"):
                self._v9_waiting = []      # the step-resume class above must not write this block's rows back

    HalfSplit.__name__ = f"HalfSplit{base_class.__name__}"
    return HalfSplit


def toy_half_class(base_class):
    """The same contract for srgc_rebuttal.toy_backend.ToyBackend: its rollout is a pure function of the seed, so
    half A is recomputed from a second call of `_rollout` after the unchanged scorer has run."""
    import numpy as np

    class ToyHalf(base_class):
        v10_split = False
        v10_last = None

        def score_gradients(self, ids, *, responses, group_size, seed):
            out = super().score_gradients(ids, responses=responses, group_size=group_size, seed=seed)
            if not self.v10_split:
                return out
            from srgc_rebuttal.objectives import loo_advantages
            began = time.perf_counter()
            a_idx, _ = rule_mod.half_indices(responses, group_size)
            half_a = {}
            for prompt in ids:
                rewards, gradients = self._rollout(prompt, responses, seed)
                adv = loo_advantages(rewards, group_size)
                part = (adv[a_idx, None, None] * gradients[a_idx]).sum(axis=0) / responses
                half_a[prompt] = self.projection(part.ravel())
            self.v10_last = {"half_a": half_a, "modes": {"zero": 0, "total": 0, "vector": len(half_a)},
                             "split_mode": "toy-second-rollout", "extra_seconds": time.perf_counter() - began,
                             "extra_backward": 0, "taps": 0, "separate": 0, "reused": 0}
            return out

    ToyHalf.__name__ = f"ToyHalf{base_class.__name__}"
    return ToyHalf


def wrap_backend_class(base_class, directory=None):
    """The right wrapper for a backend class (torch scorer or the numpy toy)."""
    if hasattr(base_class, "score_parameters") or hasattr(base_class, "_logps_batch"):
        return half_class(base_class, directory)
    return toy_half_class(base_class)
