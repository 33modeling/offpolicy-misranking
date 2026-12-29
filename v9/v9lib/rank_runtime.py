"""Rank-local state and deterministic forward recovery for one Switch child."""
from __future__ import annotations

import gc
import os
import random

import numpy as np


def capture(torch):
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    if torch is not None:
        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            # Capture only this rank's device. Opening every GPU can itself cause OOM.
            state["cuda_local"] = torch.cuda.get_rng_state()
    return state


def restore(torch, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if torch is not None:
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "cuda_local" in state:
            torch.cuda.set_rng_state(state["cuda_local"])


def gather_rng(torch):
    dist = getattr(torch, "distributed", None)
    if not dist or not dist.is_available() or not dist.is_initialized() or dist.get_world_size() < 2:
        return None
    rank, world = dist.get_rank(), dist.get_world_size()
    parts = [None] * world if rank == 0 else None
    dist.gather_object((rank, capture(torch)), parts, dst=0)
    if parts is not None:
        if [part[0] for part in parts] != list(range(world)):
            raise ValueError("incomplete RNG state across ranks")
        return [state for _, state in parts]
    return None


def local_rng(payload, torch):
    """V8 retained snapshots and old checkpoints use their original RNG contract."""
    states = payload.get("rank_rng")
    if states is None:
        return payload
    if not isinstance(states, list) or not states:
        raise ValueError("invalid rank RNG state")
    dist = getattr(torch, "distributed", None)
    rank = dist.get_rank() if dist and dist.is_available() and dist.is_initialized() else 0
    if rank >= len(states):
        print(f"V9: rank {rank} newly assigned, using the V8 parent RNG", flush=True)
        return payload
    state = states[rank]
    if not isinstance(state, dict) or not {"python", "numpy"} <= state.keys():
        raise ValueError(f"missing RNG state for rank {rank}")
    return {**payload, "rng": {"rank_local": state}}


def forward_class(base):
    """Wrap only deterministic per-response log probabilities, below v10's half-batch observer.

    The original caller still forms one loss, executes one backward, and applies
    one optimizer step. Sampling, verification, backward and collectives never
    retry here. A failed attempt is still charged to the phase wall time.
    """
    import torch
    if getattr(base, "_v9_forward", False) or not hasattr(base, "_logps_batch"):
        return base

    class ResilientForward(base):
        _v9_forward = True

        def _logps_batch(self, sequences, start):
            call = super()._logps_batch
            if len(sequences) < 2 or self.model.training or os.getenv("V9_SPLIT_LOGPS", "1") == "0":
                return call(sequences, start)

            def forward(batch):
                if len(batch) == 1:
                    return call(batch, start)
                rng = capture(torch)
                meter = getattr(self, "cost_meter", None)
                prior = dict(meter.counts) if getattr(meter, "active", False) and hasattr(meter, "counts") else None
                try:
                    return call(batch, start)
                except torch.cuda.OutOfMemoryError:
                    pass
                # Leave the exception scope first: its traceback owns the tensors.
                if prior is not None:
                    meter.counts.clear()
                    meter.counts.update(prior)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                restore(torch, rng)
                mid = len(batch) // 2
                print(f"V9 OOM in log probabilities: {len(batch)} -> {mid} + {len(batch) - mid} responses", flush=True)
                return forward(batch[:mid]) + forward(batch[mid:])

            return forward(sequences)

    return ResilientForward


def install(cluster_child):
    original = cluster_child.protected_backend_class
    if getattr(original, "_v9_forward", False):
        return

    def protected(base):
        return forward_class(original(base))

    protected._v9_forward = True
    cluster_child.protected_backend_class = protected
