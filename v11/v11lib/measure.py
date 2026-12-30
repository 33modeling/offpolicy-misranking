"""Two measurement tasks of switch-v11 (no optimizer step). Both save what they finished and continue after a kill.

v11_rates   success rate of given prompts (fresh responses) at a saved state, or at the initial model. One row per
            prompt in rows.jsonl, written per chunk.
v11_grams   per-response projected gradients of candidate and validation prompts at a saved state. The first 8
            responses are those of the Alignment pass at that state (same seeds, same rank per prompt); the others are
            independent. One file per prompt; the last step stores the inner products (grams.npz) and the statistics of
            split.py and removes the per-prompt files.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from v9lib.operations import progress
from v9lib.completion import v11_complete

KINDS = ("v11_rates", "v11_grams")
CHUNK = 20
PASS_RESPONSES = 8


@contextmanager
def _phase(backend, name, update):
    meter = getattr(backend, "cost_meter", None)
    if meter is None:
        yield
    else:
        with meter.phase(name, update, getattr(backend, "gpu_count", 0)):
            yield


def _load(task, ctx):
    from switching import snapshots
    if task.get("snapshot_path") is None:
        return None
    state = snapshots.load_engine_state(task["snapshot_path"], task["snapshot_sha256"])
    if state["step"] != task["completed_update"]:
        raise ValueError(f"snapshot holds update {state['step']}, task expects {task['completed_update']}")
    ctx.backend.load_state_dict(state["backend"])
    return state


def _ledger(task, ctx, out):
    from switching.ledger import Ledger
    if not ctx.is_primary:
        return None
    out.mkdir(parents=True, exist_ok=True)
    return Ledger(out / "events.jsonl", run_id=task["task_id"], attempt_id=f"a{time.time_ns()}",
                  gpu_type=ctx.gpu_type, measurement_status=ctx.measurement_status)


def execute(task, ctx):
    summary = Path(ctx.out_root) / task["out_dir"] / "summary.json"
    if ctx.broadcast(ctx.primary(lambda: v11_complete(summary.parent, task))):
        return {"status": "skipped_complete", "path": str(summary)}
    return {"v11_rates": execute_rates, "v11_grams": execute_grams}[task["kind"]](task, ctx, summary)


# ---------------------------------------------------------------- success rates
def saved(root, task):
    """Saved work for status. F2 counts the final matrix publication separately."""
    out = Path(root) / task["out_dir"]
    if task["kind"] == "v11_rates":
        f = out / "rows.jsonl"
        return (sum(1 for _ in open(f, "rb")) if f.is_file() else 0), len(task["prompt_ids"])
    # The final matrix products and summary publication are a distinct safe point.
    count = len(list((out / "parts").glob("[!.]*.npz")))
    complete = v11_complete(out, task)
    total = int(task["candidates"]) + 101
    return (total if complete else count), total


def _resume_rates(path, ids, responses):
    """Keep valid independent rows, recompute ambiguous prompts and preserve the damaged input."""
    from switching.common import atomic_write_bytes
    if not path.is_file():
        return []
    raw = path.read_bytes()
    allowed, kept, seen = set(ids), {}, set()
    for line in raw.splitlines():
        try:
            row = json.loads(line)
            key = row["prompt_id"]
            if key in seen:
                kept.pop(key, None)
                continue
            seen.add(key)
            if (key in allowed and row["responses"] == responses
                    and type(row["rate"]) in (int, float) and 0 <= row["rate"] <= 1):
                kept[key] = line
        except (KeyError, ValueError, TypeError):
            continue
    clean = b"".join(line + b"\n" for line in kept.values())
    if clean != raw:
        atomic_write_bytes(path.with_name(f"rows.invalid-{time.time_ns()}.jsonl"), raw)
        atomic_write_bytes(path, clean)
    return list(kept)


def execute_rates(task, ctx, summary):
    from switching.common import JsonlLog, atomic_write_json, read_jsonl, utc_now
    out, ids, n = summary.parent, list(task["prompt_ids"]), int(task["responses"])
    _load(task, ctx)
    u, rows_path = task["completed_update"], out / "rows.jsonl"
    ledger = _ledger(task, ctx, out)
    ctx.event_sink = ledger.on_meter_event if ledger else None
    try:
        have = set(ctx.broadcast(ctx.primary(lambda: _resume_rates(rows_path, ids, n))))
        for k in range(0, len(ids), CHUNK):
            chunk = ids[k:k + CHUNK]
            if all(i in have for i in chunk):
                continue
            with _phase(ctx.backend, task.get("phase", "cache_refresh"), u):
                means = dict(ctx.backend.evaluate(chunk, responses=n, seed=ctx.srgc.stream_seed(
                    task["training_seed"], u, f"{task['purpose']}-{k // CHUNK}")))

            def write(chunk=chunk, means=means):
                log = JsonlLog(rows_path, ("prompt_id",))
                for i in chunk:
                    if i not in have:
                        log.append({"prompt_id": i, "rate": float(means[i]), "responses": n})
                progress(min(k + CHUNK, len(ids)), len(ids), stage="v11_rates", saved=True)
                print(f"rates: prompt {min(k + CHUNK, len(ids))} of {len(ids)}", flush=True)
            ctx.primary(write)

        def finish():
            rate = {r["prompt_id"]: r["rate"] for r in read_jsonl(rows_path)}
            if set(rate) != set(ids):
                raise ValueError("rate rows do not cover the prompt list")
            atomic_write_json(summary, {**{k: task.get(k) for k in (
                "task_id", "cohort_id", "training_seed", "completed_update", "purpose", "source", "responses", "groups",
                "snapshot_sha256")}, "rate": rate, "measurement_status": ctx.measurement_status,
                "finished_at": utc_now()})
        ctx.primary(finish)
    finally:
        ctx.event_sink = None
        if ledger is not None:
            ledger.close_interrupted()
    return {"status": "measured", "path": str(summary)}


# ---------------------------------------------------------------- per-response gradients
class TorchGradients:
    """Per-response gradients of the dense scoring parameters through the backend's own rollout and log-prob code, and
    their CountSketch with the buckets and signs of TorchBackend._project (kept on the device, one set per size)."""

    def __init__(self, backend, dims):
        import torch
        from srgc_rebuttal.srgc import stream_seed
        self.b, self.torch, self.dims = backend, torch, list(dims)
        self.params = [p for _, p in backend.score_parameters]
        self.batch = min(2, max(1, int(getattr(backend, "logprob_micro_batch", 1))))
        self.maps = {}
        for d in self.dims:
            for name, p in backend.score_parameters:
                rng = np.random.default_rng(stream_seed(backend.projection_seed, 0, name))
                buckets, signs = np.empty(p.numel(), np.int32), np.empty(p.numel(), np.int8)
                for s in range(0, p.numel(), 262144):
                    m = min(262144, p.numel() - s)
                    buckets[s:s + m] = rng.integers(d, size=m)
                    signs[s:s + m] = rng.choice([-1.0, 1.0], size=m)
                self.maps[d, name] = (torch.from_numpy(buckets).to(p.device), torch.from_numpy(signs).to(p.device))

    @contextmanager
    def scoring(self):
        every = list(self.b.model.parameters())
        prior = [p.requires_grad for p in every]
        for p in every:
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
        try:
            yield
        finally:
            for p, r in zip(every, prior):
                p.requires_grad_(r)

    def responses(self, prompt, n, seed):
        """Keep the seed and rollout intact. Only batch the independent log-probability derivatives."""
        sequences, rewards, start = self.b._rollout(prompt, n, seed)
        lengths = [len(s) - start for s in sequences]

        def dense():
            offset = 0
            while offset < len(sequences):
                group = sequences[offset:offset + self.batch]
                try:
                    rows = self._derivatives(group, start)
                except (RuntimeError, NotImplementedError) as exc:
                    # Some model kernels do not implement batched vector-Jacobian products.
                    msg = str(exc).lower()
                    if len(group) == 1 or not any(t in msg for t in (
                            "vmap", "batching rule", "batchedtensor", "out of memory")):
                        raise
                    self.batch = 1
                    print("F2: using single-response derivatives for this backend", flush=True)
                    continue
                yield from rows
                del rows
                offset += len(group)
        return [float(r) for r in rewards], lengths, dense

    def _derivatives(self, group, start):
        torch = self.torch
        values = self.b._logps_batch(group, start)
        if len(group) == 1:
            return [torch.autograd.grad(values[0].sum(), self.params, allow_unused=True)]
        # A sum over answers would destroy the individual gradients needed by split.analyse.
        scores = torch.stack([value.sum() for value in values])
        basis = torch.eye(len(group), device=scores.device, dtype=scores.dtype)
        grads = torch.autograd.grad(scores, self.params, grad_outputs=basis,
                                    is_grads_batched=True, allow_unused=True)
        return [tuple(g[j] if g is not None else None for g in grads) for j in range(len(group))]

    def sketch(self, gradient):
        out = {}
        for d in self.dims:
            v = self.torch.zeros(d, dtype=self.torch.float64, device=self.params[0].device)
            for (name, _), g in zip(self.b.score_parameters, gradient):
                if g is not None:
                    index, sign = self.maps[d, name]
                    v.index_add_(0, index, (g.detach().reshape(-1).float() * sign).double())
            out[d] = v
        # One transfer of the small sketches, irrespective of the number of projections.
        if len(out) == 1:
            return {d: v.cpu().numpy()}
        packed = self.torch.cat(list(out.values())).cpu()
        return {k: t.numpy() for k, t in zip(out, packed.split(list(out)))}

    def combine(self, acc, gradient, weight):
        if acc is None:
            acc = [self.torch.zeros_like(p, dtype=self.torch.float32) for p in self.params]
        for a, g in zip(acc, gradient):
            if g is not None:
                a.add_(g.detach().float(), alpha=float(weight))
        return acc

    def reduce(self, acc):
        if acc is None:
            acc = [self.torch.zeros_like(p, dtype=self.torch.float32) for p in self.params]
        if self.b.world > 1:
            for a in acc:
                self.torch.distributed.all_reduce(a)
        return acc

    def inner(self, a, b):
        return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))


class ToyGradients:
    def __init__(self, backend, dims):
        from srgc_rebuttal.objectives import CountSketch
        self.b, self.dims = backend, list(dims)
        self.maps = {d: CountSketch(backend.weights.size, d, seed=0) for d in self.dims}

    @contextmanager
    def scoring(self):
        yield

    def responses(self, prompt, n, seed):
        rewards, gradients = self.b._rollout(prompt, n, seed)
        return [float(r) for r in rewards], [1] * n, lambda: (g.ravel() for g in gradients)

    def sketch(self, gradient):
        return {d: np.asarray(self.maps[d](gradient), float) for d in self.dims}

    def combine(self, acc, gradient, weight):
        return (0 if acc is None else acc) + weight * gradient

    def reduce(self, acc):
        return np.zeros(self.b.weights.size) if acc is None else acc

    def inner(self, a, b):
        return float(np.dot(a, b))


def optimizer_moments(state):
    """Norms of the saved AdamW moments (torch optimizer state or the toy backend's m, v)."""
    b = (state or {}).get("backend") or {}
    if "m" in b:
        return {"exp_avg_norm": float(np.linalg.norm(b["m"])), "exp_avg_sq_mean": float(np.mean(b["v"]))}
    rows = [s for s in ((b.get("optimizer") or {}).get("state") or {}).values() if "exp_avg" in s]
    if not rows:
        return None
    count = sum(s["exp_avg_sq"].numel() for s in rows)
    return {"exp_avg_norm": float(sum(float((s["exp_avg"].double() ** 2).sum()) for s in rows) ** 0.5),
            "exp_avg_sq_mean": float(sum(float(s["exp_avg_sq"].double().sum()) for s in rows) / count)}


def draws(responses):
    """[(purpose suffix, count)]: the pass's own 8 responses first, then independent blocks of 8."""
    if responses < PASS_RESPONSES or responses % PASS_RESPONSES:
        raise ValueError("responses must be a multiple of 8")
    return [(None if b == 0 else f"v11-independent-{b}", PASS_RESPONSES) for b in range(responses // PASS_RESPONSES)]


def execute_grams(task, ctx, summary):
    from switching.common import atomic_write_json, utc_now
    from . import split
    out, backend, c = summary.parent, ctx.backend, ctx.config
    state = _load(task, ctx)
    seed, u, dims = task["training_seed"], task["completed_update"], list(task["dims"])
    if c.projection_dim not in dims:
        dims = [c.projection_dim, *dims]
    data, srgc = ctx.data, ctx.srgc
    rng = np.random.default_rng(srgc.stream_seed(seed, u, "candidate-draw"))
    cands = [str(i) for i in rng.choice(srgc._unique(data["candidate_ids"], "candidate pool"), c.scoring_prompts,
                                        replace=False)]
    extra = int(task["candidates"]) - len(cands)
    if extra > 0:
        rest = [i for i in data["candidate_ids"] if i not in set(cands)]
        more = np.random.default_rng(srgc.stream_seed(seed, u, "v11-more-candidates"))
        cands += [str(i) for i in more.choice(rest, extra, replace=False)]
    ranking = list(data["ranking_validation_ids"])
    held = [i for i in data["validation_pool_ids"] if i not in set(ranking)]
    vals = ranking + held
    rank, world = int(getattr(backend, "rank", 0) or 0), int(getattr(backend, "world", 1) or 1)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    ledger = _ledger(task, ctx, out)
    ctx.event_sink = ledger.on_meter_event if ledger else None
    cls = TorchGradients if hasattr(backend, "score_parameters") else ToyGradients
    began = time.time()
    try:
        grads = cls(backend, dims)
        with _phase(backend, "evaluation", u), grads.scoring():
            exact = _parts(task, ctx, grads, parts, vals, cands, dims, rank, world)
        backend.synchronize()
        peak = _peak_memory(backend)

        def finish():
            load = lambda role, ids: [np.load(parts / f"{role}-{j:03d}.npz") for j in range(len(ids))]  # noqa: E731
            cs, vs = load("cand", cands), load("val", vals)
            grams = {"cand_rewards": np.stack([x["rewards"] for x in cs]), "val_rewards": np.stack([x["rewards"] for x in vs]),
                     "cand_lengths": np.stack([x["lengths"] for x in cs]), "val_lengths": np.stack([x["lengths"] for x in vs])}
            for d in dims:
                a = np.stack([x[f"d{d}"] for x in cs]).astype(np.float64)
                b = np.stack([x[f"d{d}"] for x in vs]).astype(np.float64).reshape(-1, d)
                nc, r, _ = a.shape
                grams[f"cv{d}"] = (a.reshape(-1, d) @ b.T).reshape(nc, r, len(vals), -1)
                grams[f"cc{d}"] = np.einsum("jad,jbd->jab", a, a)
                grams[f"vv{d}"] = b @ b.T
            p0 = [float(np.mean(data["cached_rewards"][i])) for i in cands]
            order = {i: k for k, i in enumerate(srgc.cached_sr_set(
                data["candidate_ids"], data["cached_rewards"], len(data["candidate_ids"]), c.seed, c.responses))}
            meta = {"dim": c.projection_dim, "n": c.scoring_prompts, "k": c.training_prompts, "ranking": len(ranking),
                    "p0": p0, "cache_position": [order[i] for i in cands]}
            stats = split.analyse(grams, meta, assignments=int(task["assignments"]), wide=task.get("wide"))
            tmp = out / f".grams.{os.getpid()}.npz"
            np.savez_compressed(tmp, **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in grams.items()})
            os.replace(tmp, out / "grams.npz")
            atomic_write_json(summary, {**{k: task.get(k) for k in (
                "task_id", "cohort_id", "training_seed", "completed_update", "source", "snapshot_sha256")},
                "candidate_ids": cands, "validation_ids": vals, "dims": dims, "statistics": stats, "exact": exact,
                "optimizer": optimizer_moments(state), "peak_memory_bytes": peak,
                "mean_response_tokens": float(grams["cand_lengths"].mean()),
                "wall_seconds_last_attempt": time.time() - began, "measurement_status": ctx.measurement_status,
                "finished_at": utc_now()})
            rank_steps = len(vals[::world]) + len(cands[::world]) + 1
            progress(rank_steps, rank_steps, stage="v11_grams", saved=True)
            print(f"gradients: step {rank_steps} of {rank_steps} (matrices published)", flush=True)
            for path in parts.glob("*.npz"):
                path.unlink()
            for path in parts.glob(".*.npz"):
                path.unlink()
            parts.rmdir()
        ctx.primary(finish)
    finally:
        ctx.event_sink = None
        if ledger is not None:
            ledger.close_interrupted()
    return {"status": "measured", "path": str(summary)}


def _peak_memory(backend):
    device = getattr(backend, "device", None)
    if device is None or device.type != "cuda":
        return None
    import torch
    return int(torch.cuda.max_memory_allocated(device))


def _publish(path, arrays):
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _compute(grads, prompt, purpose, count, dims, draw, exact, legacy):
    """The exact check uses precisely the first eight responses and their original order."""
    from srgc_rebuttal.objectives import loo_advantages
    blocks = [grads.responses(prompt, n, draw(name or purpose))
              for name, n in draws(PASS_RESPONSES if legacy else count)]
    rewards = np.asarray([r for block in blocks for r in block[0]])
    lengths = np.asarray([n for block in blocks for n in block[1]])
    if legacy:
        if not (np.array_equal(legacy["rewards"][:PASS_RESPONSES], rewards)
                and np.array_equal(legacy["lengths"][:PASS_RESPONSES], lengths)):
            raise ValueError("first draw differs from the saved measurement")
        arrays = legacy
    else:
        arrays = {"rewards": rewards, "lengths": lengths,
                  **{f"d{d}": np.zeros((count, d), dtype=np.float32) for d in dims}}
    acc = None
    adv = loo_advantages(rewards[:PASS_RESPONSES], PASS_RESPONSES) if exact else None
    mixed = exact and bool(np.any(adv))
    if np.any(rewards != rewards[0]):
        for b, (_, _, dense) in enumerate(blocks):
            for k, g in enumerate(dense()):
                if not legacy:
                    for d, v in grads.sketch(g).items():
                        arrays[f"d{d}"][b * PASS_RESPONSES + k] = v
                if mixed and b == 0:
                    acc = grads.combine(acc, g, adv[k] / PASS_RESPONSES)
                del g
    return arrays, acc


def _save_sum(path, key, index, total, grads):
    # A single rolling validation sum per rank, never a dense gradient per answer.
    state = {"key": key, "index": index}
    if total is not None:
        if isinstance(grads, TorchGradients):
            state.update({f"p{i}": x.detach().cpu().numpy() for i, x in enumerate(total)})
        else:
            state["toy"] = total
    _publish(path, state)


def _load_sum(path, key, grads):
    if not path.exists():
        return -1, None
    with np.load(path, allow_pickle=False) as state:
        if str(state["key"]) != key:
            raise ValueError("incompatible F2 validation checkpoint")
        total = None
        if "p0" in state:
            total = [grads.torch.from_numpy(state[f"p{i}"]).to(p.device)
                     for i, p in enumerate(grads.params)]
        elif "toy" in state:
            total = state["toy"]
        return int(state["index"]), total


def _parts(task, ctx, grads, parts, vals, cands, dims, rank, world):
    backend = ctx.backend
    seed, u = task["training_seed"], task["completed_update"]
    def draw(purpose):
        return ctx.srgc.stream_seed(seed, u, purpose)

    m = int(task.get("exact_prompts", 0))
    key = json.dumps([task["task_id"], task["snapshot_sha256"], seed, u, world, m, dims, vals[:m], cands[:m]])
    state = parts / f".exact-{rank}of{world}.npz"
    last, total = _load_sum(state, key, grads) if m else (-1, None)
    local = {}
    done = 0
    steps = len(range(rank, len(vals), world)) + len(range(rank, len(cands), world))
    # Preserve global rank assignment. Finish the exact subset early so the dense sum can be released.
    for role, ids, lo, hi in (("val", vals, 0, m), ("cand", cands, 0, m),
                              ("val", vals, m, len(vals)), ("cand", cands, m, len(cands))):
        if m and role == "cand" and lo == 0:
            total = grads.reduce(total)
            projected = grads.sketch(total)
        if role == "val" and lo == m:
            total = None
        for j in range(rank, min(hi, len(ids)), world):
            if j < lo:
                continue
            prompt = ids[j]
            path = parts / f"{role}-{j:03d}.npz"
            done += 1
            legacy = None
            if path.exists():
                if j >= m or (role == "val" and j <= last):
                    continue
                with np.load(path, allow_pickle=False) as data:
                    if role == "cand" and "exact" in data:
                        if str(data["exact_key"]) != key:
                            raise ValueError("incompatible F2 candidate checkpoint")
                        local[prompt] = json.loads(str(data["exact"]))
                        continue
                    legacy = dict(data)
            count = int(task["candidate_responses" if role == "cand" else "validation_responses"])
            arrays, acc = _compute(grads, prompt, "selection" if role == "cand" else "validation",
                                   count, dims, draw, j < m, legacy)
            if j < m and role == "val" and j > last:
                if acc is not None:
                    total = grads.combine(total, acc, 1.0 / m)
                _save_sum(state, key, j, total, grads)
            elif j < m and role == "cand":
                if acc is None:
                    item = {"exact": 0.0, "sketched": {str(d): 0.0 for d in dims}}
                else:
                    sketch = grads.sketch(acc)
                    item = {"exact": grads.inner(acc, total),
                            "sketched": {str(d): float(sketch[d] @ projected[d]) for d in dims}}
                local[prompt] = item
                arrays.update(exact=json.dumps(item), exact_key=key)
            del acc
            if not legacy or role == "cand":
                _publish(path, arrays)
            if rank == 0:
                progress(done, steps + 1, stage="v11_grams", saved=True)
                print(f"gradients: step {done} of {steps + 1} (rank 0; final step publishes matrices)", flush=True)
    if rank == 0:
        progress(steps, steps + 1, stage="v11_grams", saved=True)
        print(f"gradients: step {steps} of {steps + 1} (assembling matrices)", flush=True)
    return getattr(backend, "_gather", lambda obj: obj)(local) if m else None
