"""Two measurement tasks of switch-v11 (no optimizer step). Both save what they finished and continue after a kill.

v11_rates   success rate of given prompts (fresh responses) at a saved state, or at the initial model. One row per
            prompt in rows.jsonl, written per chunk.
v11_grams   per-response projected gradients of candidate and validation prompts at a saved state. The first 8
            responses are those of the Alignment pass at that state (same seeds, same rank per prompt); the others are
            independent. One file per prompt; the last step stores the inner products (grams.npz) and the statistics of
            split.py and removes the per-prompt files.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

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
    if ctx.broadcast(ctx.primary(summary.exists)):
        return {"status": "skipped_complete", "path": str(summary)}
    return {"v11_rates": execute_rates, "v11_grams": execute_grams}[task["kind"]](task, ctx, summary)


# ---------------------------------------------------------------- success rates
def saved(root, task):
    """(finished prompts, all prompts) of a measurement that has not ended, for the status screen."""
    out = Path(root) / task["out_dir"]
    if task["kind"] == "v11_rates":
        f = out / "rows.jsonl"
        return (sum(1 for _ in open(f, "rb")) if f.is_file() else 0), len(task["prompt_ids"])
    return len(list((out / "parts").glob("[!.]*.npz"))), int(task["candidates"]) + 100


def execute_rates(task, ctx, summary):
    from switching.common import JsonlLog, atomic_write_json, read_jsonl, utc_now
    out, ids, n = summary.parent, list(task["prompt_ids"]), int(task["responses"])
    _load(task, ctx)
    u, rows_path = task["completed_update"], out / "rows.jsonl"
    ledger = _ledger(task, ctx, out)
    ctx.event_sink = ledger.on_meter_event if ledger else None
    try:
        have = set(ctx.broadcast(ctx.primary(lambda: [r["prompt_id"] for r in read_jsonl(rows_path)])))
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
        """(rewards, lengths, iterator of dense gradients). A prompt whose rewards are all equal has no advantage under
        any grouping, so its gradients are never used: the iterator is then None."""
        sequences, rewards, start = self.b._rollout(prompt, n, seed)
        lengths = [len(s) - start for s in sequences]
        rewards = [float(r) for r in rewards]

        def dense():
            for s in sequences:
                lp = self.b._logps_batch([s], start)[0].sum()
                yield self.torch.autograd.grad(lp, self.params, allow_unused=True)
        return rewards, lengths, dense

    def sketch(self, gradient):
        out = {}
        for d in self.dims:
            v = self.torch.zeros(d, dtype=self.torch.float64, device=self.params[0].device)
            for (name, _), g in zip(self.b.score_parameters, gradient):
                if g is not None:
                    index, sign = self.maps[d, name]
                    v.index_add_(0, index, (g.detach().reshape(-1).float() * sign).double())
            out[d] = v.cpu().numpy()
        return out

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
        # index order fixes the rank of a prompt and hence its draw seed, as in score_gradients(ids[rank::world])
        work = [("val", j, i) for j, i in enumerate(vals)] + [("cand", j, i) for j, i in enumerate(cands)]
        mine = [w for w in work if w[1] % world == rank]
        with _phase(backend, "evaluation", u), grads.scoring():
            for done, (role, j, prompt) in enumerate(mine, 1):
                path = parts / f"{role}-{j:03d}.npz"
                if path.exists():
                    continue
                purpose = "selection" if role == "cand" else "validation"
                rewards, lengths, blocks = [], [], []
                count = int(task["candidate_responses" if role == "cand" else "validation_responses"])
                for name, n in draws(count):
                    blocks.append(grads.responses(prompt, n, srgc.stream_seed(seed, u, name or purpose)))
                    rewards += blocks[-1][0]
                    lengths += blocks[-1][1]
                vectors = {d: np.zeros((count, d), dtype=np.float32) for d in dims}
                if len(set(rewards)) > 1:
                    row = 0
                    for _, _, dense in blocks:
                        for g in dense():
                            for d, v in grads.sketch(g).items():
                                vectors[d][row] = v
                            row += 1
                tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
                np.savez(tmp, rewards=np.asarray(rewards), lengths=np.asarray(lengths),
                         **{f"d{d}": vectors[d] for d in dims})
                os.replace(tmp, path)
                if rank == 0:
                    print(f"gradients: prompt {done} of {len(mine)} (rank 0; every finished prompt is saved)", flush=True)
            exact = _exact(task, backend, grads, srgc, seed, u, vals, cands, dims, rank, world) \
                if task.get("exact_prompts") else None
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


def _exact(task, backend, grads, srgc, seed, u, vals, cands, dims, rank, world):
    """Exact inner products of a few dense gradients next to their sketched ones (minutes; not saved in parts)."""
    from srgc_rebuttal.objectives import loo_advantages
    m = int(task["exact_prompts"])
    gather = getattr(backend, "_gather", lambda x: x)

    def vector(prompt, purpose):
        rewards, _, dense = grads.responses(prompt, PASS_RESPONSES, srgc.stream_seed(seed, u, purpose))
        adv, acc = loo_advantages(np.asarray(rewards), PASS_RESPONSES), None
        if any(adv):
            for a, g in zip(adv, dense()):
                acc = grads.combine(acc, g, a / PASS_RESPONSES)
        return acc
    total = None
    for j in range(rank, min(m, len(vals)), world):
        acc = vector(vals[j], "validation")
        if acc is not None:
            total = grads.combine(total, acc, 1.0 / m)
    total = grads.reduce(total)
    v = grads.sketch(total)
    local = {}
    for j in range(rank, min(m, len(cands)), world):
        acc = vector(cands[j], "selection")
        if acc is None:
            local[cands[j]] = {"exact": 0.0, "sketched": {str(d): 0.0 for d in dims}}
        else:
            s = grads.sketch(acc)
            local[cands[j]] = {"exact": grads.inner(acc, total), "sketched": {str(d): float(s[d] @ v[d]) for d in dims}}
    return gather(local)
