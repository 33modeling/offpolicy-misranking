"""One worker per node, and the screen that shows it.

`sh v9/run.sh` runs this module. It starts the worker (v9lib.orchestrate) in a session of its own, writing only to its log
file, and shows that file. A closed terminal, a lost connection or a screen that is not read therefore ends or blocks the
display, never the worker. Ctrl-C (or SIGTERM) here stops the worker as before: the task saves, exit code 75. When a
worker already runs on this node, no second one is started: this command shows the running one.

The node lock: a task uses all GPUs of the node, and its lease protects the task, not the GPUs. The worker holds an flock
per GPU on node-local files (/tmp, never the group volume: host names can repeat) from before the GPU test until it ends.
The kernel drops it with the process, so nothing stale is left to clear. The files name the holder."""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

BUSY = 17                # exit code of a worker that found another one on this node; the display then follows that one
_held = []               # descriptors of the lock files while this process is the node's worker (not inherited)
_record = {}


# ------------------------------------------------------------------ lock
def gpu_ids():
    """The GPUs a task gets; [] when CUDA_VISIBLE_DEVICES is set and empty (CPU tests)."""
    ids = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")]
    ids = [x for x in ids if x and x != "-1"]
    nproc = os.environ.get("V9_NPROC", "4")
    return ids[:int(nproc)] if nproc.isdigit() else ids


def lock_dir():
    if os.environ.get("V9_NODE_LOCK_DIR"):
        return Path(os.environ["V9_NODE_LOCK_DIR"])
    base = "/tmp" if os.access("/tmp", os.W_OK) else tempfile.gettempdir()
    return Path(base) / f"offpolicy-misranking-v9-{os.getuid()}"


def lock_paths():
    names = sorted(set(gpu_ids()))
    if not names:            # no GPU: two queues do not disturb each other
        from . import env
        names = ["none-" + hashlib.sha256(str(env.v9_root()).encode()).hexdigest()[:12]]
    return [lock_dir() / ("gpu-" + "".join(c if c.isalnum() or c == "-" else "_" for c in n) + ".lock") for n in names]


def _open(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)


def _lock(fd):
    for left in range(4, -1, -1):        # holder() of another process touches the lock for a moment
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if left:
                time.sleep(0.2)
    return False


def take():
    """True when this process is now the worker of these GPUs."""
    if _held:
        return True
    got = []
    for path in lock_paths():
        fd = _open(path)
        if not _lock(fd):
            os.close(fd)
            for f in got:
                os.close(f)
            return False
        got.append(fd)
    _held.extend(got)
    _record.clear()
    mark(pid=os.getpid(), began=started(os.getpid()), log=None, stopping=False, exit=None)
    return True


def mark(**fields):
    """Add to the holder's record (also called from the signal handler). Without the lock nothing happens."""
    if not _held:
        return
    _record.update(fields)
    body = json.dumps(_record).encode()
    for fd in _held:
        try:
            os.pwrite(fd, body + b" " * max(0, 4096 - len(body)), 0)     # one write: a reader sees one whole record
        except OSError:
            pass


def release():
    while _held:
        os.close(_held.pop())


def read_record(path):
    try:
        rec = json.loads(path.read_bytes().rstrip(b" \0") or b"null")
        return rec if isinstance(rec, dict) else None
    except (OSError, ValueError):
        return None


def holder():
    """The record of the live worker on one of these GPUs, {} when it has not written one yet, None without a worker."""
    for path in lock_paths():
        if not path.exists():
            continue
        fd = _open(path)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return read_record(path) or {}
        finally:
            os.close(fd)
    return None


def started(pid):
    """Start time of a process in clock ticks, None when it is gone: with the pid it names one process."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()
        return None if f[0] in "ZX" else f[19]
    except (OSError, IndexError):
        return None


# ------------------------------------------------------------------ output of the worker
class LogOutput(io.TextIOBase):
    """stdout of a worker that runs without a terminal: the log file. A full or stale volume loses lines, not the worker."""
    encoding = "utf-8"

    def writable(self):
        return True

    def write(self, text):
        data = text.encode("utf-8", "replace")
        try:
            while data:
                data = data[os.write(1, data):]
        except OSError:
            pass
        return len(text)


def log_only(path):
    """From here on this process and what it starts write to `path` only."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    sys.stdout = sys.stderr = LogOutput()


# ------------------------------------------------------------------ display
STOPPED = {"asked": False, "target": None}


def screen(data):
    """Bytes to the terminal; False when nobody reads it any more."""
    try:
        while data:
            data = data[os.write(1, data):]
        return True
    except OSError:
        return False


def note(text):
    return screen(f"[v9] {text}\n".encode())


def ask_to_stop(signum=None, frame=None):  # noqa: ARG001
    """Ctrl-C or SIGTERM: one SIGTERM to the worker. A second one would cut off the ranks that are saving."""
    first, STOPPED["asked"] = not STOPPED["asked"], True
    target = STOPPED["target"]
    if target and first:
        _terminate(*target)


def _terminate(pid, began):
    if began is not None and started(pid) == began:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def aim(pid, began):
    STOPPED["target"] = (pid, began)
    if STOPPED["asked"]:                 # asked before the worker was there
        _terminate(pid, began)


def follow(pid, began, log, *, proc=None, tail=None, poll=0.3):
    """Show the log until the worker ends. Returns False when the screen is gone (the worker goes on)."""
    aim(pid, began)
    at, told = None, False
    while True:
        ended = proc.poll() is not None if proc is not None else started(pid) != began     # before reading: then all is there
        try:
            with open(log, "rb") as fh:
                if at is None:
                    at = max(0, fh.seek(0, 2) - tail) if tail is not None else 0
                    if at:
                        fh.seek(at)
                        at += len(fh.readline())
                fh.seek(at)
                while data := fh.read(65536):
                    if not screen(data):
                        return False
                    at += len(data)
        except OSError:                  # the volume does not answer: the lines come later
            pass
        if STOPPED["asked"] and not told and not ended:
            told = True
            if not note("stopping: the task saves what it has finished, this takes up to a few minutes"):
                return False
        if ended:
            return True
        time.sleep(poll)


def spawn(args):
    """(process, file that holds what it prints before it has its log)."""
    folder = lock_dir()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, early = tempfile.mkstemp(prefix="start-", suffix=".txt", dir=folder)
    try:
        proc = subprocess.Popen([os.environ.get("V9_PYTHON") or sys.executable, "-m", "v9lib.orchestrate", *args],
                                env=dict(os.environ, V9_DETACHED="1"), stdin=subprocess.DEVNULL, stdout=fd, stderr=fd,
                                start_new_session=True)
    finally:
        os.close(fd)
    return proc, Path(early)


def ended_with(pid, code=None):
    """Exit code of the worker: of our own process, else what it wrote into the lock file before it ended."""
    if code is None:
        rec = next((r for r in map(read_record, lock_paths()) if r and r.get("pid") == pid), None)
        code = rec.get("exit") if rec else None
        if code is None:
            note("the worker ended without a word (killed?). Its task goes on from what it saved: give the same command again")
            return 1
    if code == -signal.SIGTERM and STOPPED["asked"]:
        return 75                        # stopped before it had started to work
    if code < 0:
        note(f"the worker was ended by signal {-code}. Its task goes on from what it saved: give the same command again")
        return 128 - code
    return code


def run_own(args):
    """Start a worker and show it; its exit code, None when the screen is gone."""
    proc, early = spawn(args)
    try:
        began = started(proc.pid)
        aim(proc.pid, began)
        while True:
            over = proc.poll() is not None
            rec = next((r for r in map(read_record, lock_paths()) if r and r.get("pid") == proc.pid
                        and r.get("log") and began in (None, r.get("began"))), None)     # not an older worker with this pid
            if rec or over:
                break
            time.sleep(0.1)
        if early.stat().st_size and proc.returncode != BUSY and not screen(early.read_bytes()):
            return None
        if rec and not follow(proc.pid, started(proc.pid), rec["log"], proc=proc):
            return None
        return ended_with(proc.pid, proc.wait())
    finally:
        early.unlink(missing_ok=True)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    signal.signal(signal.SIGINT, ask_to_stop)
    signal.signal(signal.SIGTERM, ask_to_stop)
    unseen = 0
    while not STOPPED["asked"]:
        rec = holder()
        if rec is None:
            code = run_own(args)
            if code != BUSY:             # else two starts at the same moment: the other one is the worker
                return 0 if code is None else code
            rec = holder() or {}
        pid, log = rec.get("pid"), rec.get("log")
        if not log or started(pid) != rec.get("began"):
            unseen += 1                  # it is starting or ending at this moment
            if unseen > 100:
                note(f"another worker holds the GPUs of this node and cannot be seen from here (pid {pid}); nothing was started")
                return 3
            time.sleep(0.3)
            continue
        unseen = 0
        if rec.get("stopping"):
            if not note(f"the worker of this node (pid {pid}) was asked to stop and still saves; the next one starts after it"):
                return 0
            while started(pid) == rec["began"] and not STOPPED["asked"]:
                time.sleep(0.3)
            continue
        if not note(f"a worker already runs on this node (pid {pid}, stages {rec.get('word') or '?'}); no second one is started. "
                    f"Showing {log} (Ctrl-C stops that worker)"):
            return 0
        if not follow(pid, rec["began"], log, tail=6000):
            return 0
        return ended_with(pid)
    return 75


if __name__ == "__main__":
    raise SystemExit(main())
