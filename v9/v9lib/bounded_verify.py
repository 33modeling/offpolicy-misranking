"""A math verifier call that cannot hold a rank for hours (V9-X15 SR hang, 12-20 / 12-21).

What the cluster showed: X15 OLMo MATH SR stopped three times (11-30, 12-20 twice at the first update after a resume,
once at NCCL SeqNum 2536). Rank 0 waited 6 h in the first gradient ALLREDUCE of the update (65,536 elements = one
LoRA r=16 q/v matrix); ranks 1-3 had completed collective 34 and never enqueued 35. Collective 34 is the barrier
that opens the training phase (CostMeter.begin_phase), so every rank was past it, and between it and the ALLREDUCE a
rank only does its own rollouts of TorchBackend.train: generation, decode, the math verifier, log-probs and backward.
The draws are seeded by (training seed, rank, prompt), so a resume regenerates the same responses and stops at the
same place, as seen twice at SeqNum 35.

math-verify bounds parse/verify with SIGALRM, which Python only delivers between bytecodes: work inside one C call
(SymPy/mpmath big-integer arithmetic, a backtracking regular expression) is not interrupted, so such a response can
hold the rank until the 6-h NCCL limit ends the attempt. Here the verifier runs in a separate worker process (one per
rank, started once, `sys.executable`, the parent's sys.path); a call that takes longer than V9_VERIFY_HARD_SECONDS
(default 60 s; math-verify's own limits are 5 s per parse/verify) kills the worker, scores the response 0 - the
value math-verify itself returns on a timeout - writes the case to
$SRGC_PROGRESS_DIR/verify-timeouts-rank-<r>.jsonl and prints one line. Every other call returns exactly the value the
in-process verifier returns (same function, same packages). V9_VERIFY_HARD_SECONDS=0 turns this off.

Each rollout also records where the rank is: progress stage "generate" (prompt) before generation and "verify"
(prompt) before the first verifier call of the prompt, so the report's "last record of each rank" names the step.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

MATH_VERIFIERS = ("tolerant_math_reward", "math_reward")
WORKER = Path(__file__).with_name("verify_worker.py")


def hard_seconds():
    return float(os.environ.get("V9_VERIFY_HARD_SECONDS", "60"))


def _progress(stage, **details):
    try:
        from srgc_rebuttal.progress import record
    except Exception:  # noqa: BLE001 - progress is diagnostic only
        return
    try:
        record(stage, **details)
    except OSError:
        pass


class Worker:
    def __init__(self, fn, limit):
        module = sys.modules.get(fn.__module__)
        self.spec = {"module": fn.__module__, "name": fn.__name__, "file": getattr(module, "__file__", None) or fn.__code__.co_filename,
                     "sys_path": [p for p in sys.path if isinstance(p, str)]}
        self.limit = float(limit)
        self.proc = None

    def _start(self):
        self.proc = subprocess.Popen([sys.executable, str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self.proc.stdin.write(json.dumps(self.spec) + "\n")
        self.proc.stdin.flush()
        ready = self._read(max(self.limit, 120.0))
        if ready is None or not ready.get("ready"):
            self.stop()
            raise RuntimeError(f"bounded verifier worker did not start ({self.spec['module']}:{self.spec['name']})")

    def _read(self, limit):
        deadline = time.monotonic() + limit
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if ready:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"bounded verifier worker exited (code {self.proc.poll()})")
                return json.loads(line)

    def stop(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def __call__(self, record, response):
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        self.proc.stdin.write(json.dumps({"record": record, "response": response}, default=str) + "\n")
        self.proc.stdin.flush()
        reply = self._read(self.limit)
        if reply is None:
            self.stop()
            return None
        if "error" in reply:
            raise RuntimeError(f"verifier error in worker: {reply['error']}")
        return reply["reward"]


def bound(fn, owner=None, limit=None):
    """fn wrapped so that one call ends within `limit` seconds (math verifiers only; others are returned as is)."""
    limit = hard_seconds() if limit is None else float(limit)
    if (fn is None or limit <= 0 or getattr(fn, "_v9_bounded", False)
            or getattr(fn, "__name__", None) not in MATH_VERIFIERS):
        return fn
    worker = Worker(fn, limit)
    seen = {"prompt": None}

    @functools.wraps(fn)
    def verify(record, response):
        prompt = getattr(owner, "_v9_prompt", None) if owner is not None else None
        if prompt != seen["prompt"]:
            seen["prompt"] = prompt
            _progress("verify", prompt=prompt)
        started = time.monotonic()
        reward = worker(record, response)
        if reward is None:
            rank = os.environ.get("RANK", "0")
            case = {"time": time.time(), "rank": int(rank), "prompt": prompt, "seconds": round(time.monotonic() - started, 1),
                    "limit_seconds": limit, "response_sha256": hashlib.sha256(str(response).encode()).hexdigest(),
                    "response_tail": str(response)[-300:], "reward": 0.0}
            print(f"VERIFY hard timeout rank {rank} prompt {prompt}: worker killed after {limit:.0f}s, reward 0 "
                  f"(math-verify's value on a timeout)", flush=True)
            directory = os.environ.get("SRGC_PROGRESS_DIR")
            if directory:
                try:
                    path = Path(directory) / f"verify-timeouts-rank-{rank}.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with open(path, "a") as handle:
                        handle.write(json.dumps(case) + "\n")
                except OSError:
                    pass
            return 0.0
        return reward
    verify._v9_bounded = True
    verify._v9_worker = worker
    return verify


def bounded_class(base_class):
    class BoundedVerify(base_class):
        _v9_prompt = None

        @property
        def verifier(self):
            if "_v9_verifier" not in self.__dict__ and "verifier" in self.__dict__:   # class set after __init__
                self.__dict__["_v9_verifier"] = bound(self.__dict__.pop("verifier"), owner=self)
            return self.__dict__.get("_v9_verifier")

        @verifier.setter
        def verifier(self, fn):
            self.__dict__["_v9_verifier"] = bound(fn, owner=self)

        def _rollout(self, prompt_id, responses, seed):
            self._v9_prompt = prompt_id
            _progress("generate", prompt=prompt_id, responses=responses)
            return super()._rollout(prompt_id, responses, seed)

    BoundedVerify.__name__ = f"BoundedVerify{base_class.__name__}"
    return BoundedVerify


def install(cluster_child):
    """Wrap the backend class of this child (every task kind). Returns True when installed."""
    if hard_seconds() <= 0:
        return False
    original = cluster_child.protected_backend_class
    if getattr(original, "_v9_bounded_verify", False):
        return True

    def protected_backend_class(base_class):
        return bounded_class(original(base_class))
    protected_backend_class._v9_bounded_verify = True
    cluster_child.protected_backend_class = protected_backend_class
    return True
