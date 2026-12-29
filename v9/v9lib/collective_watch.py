"""Observe a stalled all-rank collective even if unrelated diagnostics keep printing."""
from __future__ import annotations

from functools import wraps
import os
import threading
import time

PREFIX = "V9_COLLECTIVE "
OPS = ("all_reduce", "all_gather_object", "gather_object", "broadcast_object_list", "barrier")


class Watch:
    def __init__(self, rank, world):
        self.rank, self.world = rank, world
        self.lock = threading.Lock()
        self.active = self.announced = None
        self.number = 0

    def emit(self, state, token):
        print(f"{PREFIX}{self.rank} {self.world} {token[0]} {token[1]} {state}", flush=True)

    def sample(self, after=30):
        with self.lock:
            token = self.active
            if token and token != self.announced and time.monotonic() - token[2] >= after:
                self.emit("waiting", token)
                self.announced = token

    def run(self):
        while True:
            time.sleep(10)
            self.sample()

    def wrap(self, operation, fn):
        @wraps(fn)
        def blocked(*args, **kwargs):
            if kwargs.get("async_op") or threading.current_thread() != threading.main_thread() or self.active:
                return fn(*args, **kwargs)
            with self.lock:
                self.number += 1
                self.active = token = (self.number, operation, time.monotonic())
            try:
                return fn(*args, **kwargs)
            finally:
                with self.lock:
                    self.active = None
                    if self.announced == token:
                        self.emit("returned", token)
                        self.announced = None
        return blocked


def install():
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world < 2:
        return
    import torch.distributed as dist
    if getattr(dist, "_switch_watch", None):
        return
    watch = Watch(int(os.environ["RANK"]), world)
    dist._switch_watch = watch
    for name in OPS:
        if hasattr(dist, name):
            setattr(dist, name, watch.wrap(name, getattr(dist, name)))
    threading.Thread(target=watch.run, name="switch-collective", daemon=True).start()


def observe(heard, line):
    if not line.startswith(PREFIX):
        return
    try:
        r, w, seq, op, state = line[len(PREFIX):].split()
        rank, world, sequence = int(r), int(w), int(seq)
    except ValueError:
        return
    if world < 2 or not 0 <= rank < world or sequence < 1 or op not in OPS:
        return
    waiting = dict(heard.get("collectives", {}))
    key = (world, sequence, op)
    if state == "waiting":
        if waiting.get(rank, (None,))[0] != key:
            waiting[rank] = (key, time.monotonic())
    elif state == "returned" and waiting.get(rank, (None,))[0] == key:
        del waiting[rank]
    heard["collectives"] = waiting


def stalled(heard, limit):
    """A slow peer still generating is not a communication deadlock."""
    group = heard.get("collectives") or {}
    if not group or any(key[0] != len(group) for key, _ in group.values()):
        return None
    seconds = time.monotonic() - max(at for _, at in group.values())
    if seconds < limit:
        return None
    waits = ", ".join(f"rank {rank} {key[2]} #{key[1]}" for rank, (key, _) in sorted(group.items()))
    return f"collective stalled on all ranks for {seconds:.0f}s: {waits}"
