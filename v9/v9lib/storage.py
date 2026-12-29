"""Short faults of the shared volume (full, stale handle, no answer) are waited out by the worker: no task failure, and
the worker does not end. Status and collect do not wait: they show the error."""
from __future__ import annotations

import errno
import functools
import os
import re
import time
import uuid

ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ESTALE, errno.ETIMEDOUT}
# the same faults in the last error line of a task's output (without the time-out, which a network error gives too)
TEXT = re.compile(r"\[Errno (?:%s)\]|No space left on device|Disk quota exceeded|Stale (?:NFS )?file handle"
                  % "|".join(str(e) for e in sorted(ERRNOS - {errno.ETIMEDOUT})), re.I)
SECONDS = float(os.environ.get("V9_STORAGE_SECONDS", "60"))
PROBE_MB = 256
# Set by a running worker: sleep(seconds) returns False when the worker was asked to stop; say(text).
HOOKS = {"sleep": None, "say": None}
_said = {"at": 0.0, "text": None}


def is_fault(exc):
    return isinstance(exc, OSError) and (exc.errno in ERRNOS or isinstance(exc, TimeoutError))


def wait(exc):
    """One pause after a fault; one log line per fault and hour. False: do not try again (no worker, or it stops)."""
    if HOOKS["sleep"] is None:
        return False
    text = f"{type(exc).__name__}: {exc.strerror or exc}"
    if text != _said["text"] or time.monotonic() - _said["at"] > 3600:
        _said.update(at=time.monotonic(), text=text)
        HOOKS["say"](f"storage fault, waiting and trying again every {SECONDS:.0f} s, nothing is counted: "
                     f"{type(exc).__name__}: {exc}")
    return HOOKS["sleep"](SECONDS)


def patient(fn):
    """fn (safe to repeat) is called again after a storage fault while a worker runs."""
    @functools.wraps(fn)
    def call(*a, **k):
        while True:
            try:
                return fn(*a, **k)
            except OSError as exc:
                if not is_fault(exc) or not wait(exc):
                    raise
    return call


@patient
def until_writable(folder):
    """Returns when PROBE_MB can be written below folder: about a checkpoint, a nearly full volume still takes a small file."""
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder / f".write-test-{uuid.uuid4().hex}"
    try:
        with open(probe, "wb") as fh:
            for _ in range(PROBE_MB):
                fh.write(bytes(1 << 20))
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
