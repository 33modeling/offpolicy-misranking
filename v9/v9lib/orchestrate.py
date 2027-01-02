"""V9 worker: `sh v9/run.sh [stage]` -> python -m v9lib.orchestrate [stage].

No stage: freeze-tau -> x1 -> e1 -> e2 -> e3 -> e5 -> e4 -> x2 -> x5 -> x3 -> x4 -> x8 -> x9 -> x10 -> x11 -> x12 -> x13 -> x14 -> x15 -> x16 -> x17 -> x21 -> x19 -> x20 -> x23 -> x24 -> x25 -> x26 -> x27 -> x28 -> f1 -> f2 -> f3 -> f4 -> f5 -> f6 -> f7 -> f8 -> f9 -> f10 -> f11 -> f12 -> f13 -> f14 -> f15 -> f16 -> f17 -> f18 -> f19 -> collect. GPU tasks are taken in that priority
order, one at a time; after each finished task the worker starts again from the first stage, so a
newly unlocked high-priority task goes first. Stages with nothing ready are skipped. A failing
stage or task is recorded and the worker continues with the rest. When nothing is ready anywhere
the worker runs collect and exits. The same command on every node: a task is leased (flock) while
it runs; a run resumes from its latest.pt; finished outputs are never redone. A node with a broken GPU
takes no task, or no further one, and exits with code 5.

Word x23_x24 (bash v9/run.sh): the X23-X24 stages x23 -> x24, then collect.

Words: status | x23_x24 | freeze-tau | x1 | e1 | e2 | e3 | e5 | e4 | x2 | x3 | x4 | x5 | x8 | x9 | x10 | x11 | x12 | x13 | x14 | x15 | x16 | x17 | x21 | x19 | x20 | x23 | x24 | x25 | x26 | x27 | x28 | f1 | f2 | f3 | f4 | f5 | f6 | f7 | f8 | f9 | f10 | f11 | f12 | f13 | f14 | f15 | f16 | f17 | f18 | f19 | collect | retry-failed
"""

from __future__ import annotations

import codecs
import io
import json
import re
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from . import env, gpu_check, gpu_time, node, source, storage

env.activate()

from . import collective_watch, operations  # noqa: E402

from .common import Blocked, item, read_record, v9c  # noqa: E402

MAX_FAILURES = 2
STOP = {"flag": False, "child": None}
# A worker with nothing ready waits while work can still open up (another node runs a V9 task, or a live V8 worker
# is producing the V8 results a V9 task waits for), instead of exiting and leaving the opened task to nobody.
WAIT_SECONDS = float(os.environ.get("V9_WAIT_SECONDS", "300"))
BEAT_SECONDS = 60
LIVE_SECONDS = 300          # a heartbeat older than this is not a live worker
V8_LIVE_SECONDS = 900       # V8 worker heartbeat age that still counts as "V8 is running"
# When nothing is ready or running anywhere and only stopped tasks remain, each stopped task restarts from its
# checkpoint with a fresh failure count, at most AUTO_RETRIES times (V8 idle-retry grant, ead4399).
AUTO_RETRIES = int(os.environ.get("V9_AUTO_RETRIES", "3"))
# 12-23: one node with a broken GPU could start every ready task twice and stop them all. A node whose last
# BROKEN_AFTER tasks (different ones, nothing finished in between) all failed takes no more work.
BROKEN_AFTER = 3


# ------------------------------------------------------------------ heartbeat
def workers_dir():
    return env.v9_root() / ".state" / "workers"


class Beat:
    """`.state/workers/<host>-<pid>.json`, rewritten every BEAT_SECONDS: what this worker does now."""

    def __init__(self):
        self.path = workers_dir() / f"{socket.gethostname()}-{os.getpid()}.json"
        self.rec = {"host": socket.gethostname(), "pid": os.getpid(), "started": time.time(), "state": "starting",
                    "doing": "starting"}
        self.stop = threading.Event()
        self.thread = None

    def set(self, **fields):
        for k in ("task_id", "stage", "cohort", "key", "task_started", "after_wait", "progress_from"):
            self.rec.pop(k, None)
        self.rec.update(fields)
        self.write()

    def write(self):
        from switching.common import atomic_write_json
        try:
            self.rec.update(at=time.time(), log=str(say.path) if say.path else None)
            atomic_write_json(self.path, dict(self.rec))     # a copy: the main thread adds fields meanwhile
        except OSError:
            pass   # a status aid only; never stops the worker

    def start(self):
        self.write()

        def loop():
            while not self.stop.wait(BEAT_SECONDS):
                self.write()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


BEAT = {"beat": None}


def beat(**fields):
    if BEAT["beat"] is not None:
        BEAT["beat"].set(**fields)


@storage.patient
def live_workers(now=None):
    """Heartbeat records of live V9 workers (this one included)."""
    now = time.time() if now is None else now
    out = []
    d = workers_dir()
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            r = read_record(p)
            if now - float(r.get("at", 0)) < LIVE_SECONDS:
                out.append(r)
        except (OSError, ValueError, TypeError):
            continue
    return out


def others_working():
    """Live workers (not this one) from which new work can still come: running a task, or choosing the next one right
    after it (12-25: only `working` counted, so a node that looked while a peer was between two tasks ended or spent
    the automatic restarts, minutes before the peer's result opened new tasks). A worker that chooses after a wait
    (`after_wait`) finished nothing since it last found nothing; counting it would keep two idle workers waiting
    for each other for ever."""
    me = (socket.gethostname(), os.getpid())
    return [r for r in live_workers() if (r.get("host"), r.get("pid")) != me
            and (r.get("state") == "working" or (r.get("state") == "choosing" and not r.get("after_wait")))]


def other_nodes(stage=None):
    """Live workers on other hosts (another worker on this host shares its GPUs) that take tasks of `stage`."""
    return [r for r in live_workers() if r.get("host") != socket.gethostname()
            and (stage is None or stage in r.get("stages", (stage,)))]


class NodeHealth:
    """The tasks that failed on this node since the last one that finished here: {task id: cohort}."""

    def __init__(self):
        self.failed = {}
        self.proved_healthy = False
        self.fault = None        # why this node's GPUs, not a task, are to blame

    def failure(self, tid, cohort):
        self.failed[tid] = cohort
        self.publish()

    def success(self):
        self.failed.clear()
        self.proved_healthy = True
        self.publish()

    def publish(self):
        if BEAT["beat"] is not None:
            BEAT["beat"].rec["failed_in_a_row"] = len(self.failed)

    def broken(self):
        return self.fault is not None or len(self.failed) >= BROKEN_AFTER

    def doubtful_cohort(self, cohort):
        """Two tasks in a row failed: a task of another cohort (model and data) is tried before a third one of the
        same, so an error of one cohort does not stop a good node."""
        return len(self.failed) >= 2 and cohort in self.failed.values()

    def left_to_others(self, stage, tid):
        """True when the task last failed on this node, this node has finished nothing since, and another live node
        can take it: one broken node must not use up both attempts."""
        if self.proved_healthy and not self.failed:
            return False
        record = failures(tid)
        if not self.failed and not record.get("count"):
            return False
        errors = record.get("errors") or [{}]
        return (errors[-1].get("host") == socket.gethostname() and errors[-1].get("code") == code_version()
                and any(not peer.get("failed_in_a_row") for peer in other_nodes(stage)))

    def may_restart_stopped(self):
        """Whether this node may use the automatic restarts of stopped tasks: not while its own tasks fail in a row,
        except a single failing task when no node in better health is live."""
        if not self.failed:
            return True
        return len(self.failed) == 1 and not healthy_nodes()


def healthy_nodes():
    return [r for r in other_nodes() if not r.get("failed_in_a_row")]


@storage.patient
def v8_live():
    """Cohorts whose V8 queue has a worker heartbeat younger than V8_LIVE_SECONDS."""
    out = []
    now = time.time()
    for d in sorted(env.v8_root().glob("*/.multi-node/workers")) if env.v8_root().is_dir() else []:
        try:
            if any(now - p.stat().st_mtime < V8_LIVE_SECONDS for p in d.glob("*.json")):
                out.append(d.parent.parent.name)
        except OSError:
            continue
    return out


def done_times_dir():
    return env.v9_root() / ".state" / "done-times"


def record_done_time(stage, it, tid, seconds, spent=None):
    """Wall time of a finished task (the status estimates time left from these)."""
    from switching.common import atomic_write_json
    try:
        atomic_write_json(done_times_dir() / f"{tid}.json", {"task_id": tid, "stage": stage, "cohort": it["cohort"],
                                                             "key": it.get("key"), "seconds": round(seconds, 1),
                                                             **operations.measured(it),
                                                             **{k: v for k, v in (spent or {}).items()
                                                                if k in ("parts", "gpu_busy")},
                                                             "host": socket.gethostname(), "at": time.time()})
    except OSError:
        pass


def log_path():
    d = env.v9_root() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"worker-{socket.gethostname()}-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}.log"


class Out:
    """The worker's own lines: to the screen and the log, or to the log only (`log_only`: v9lib/node.py runs the worker
    without a terminal). A screen that is gone or a volume that is full loses the line, never the worker."""

    def __init__(self):
        self.path, self.log_only = None, False

    def __call__(self, text):
        if self.path is None:
            self.path = log_path()
        self.lines(f"[v9] {text}\n")

    def lines(self, text):
        try:
            sys.stdout.write(text)
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
        if not self.log_only:
            try:
                with open(self.path, "a") as fh:
                    fh.write(text)
            except OSError:
                pass


say = Out()


# ------------------------------------------------------------------ failures
def failure_file(task_id):
    return env.v9_root() / ".state" / "failures" / f"{task_id}.json"


CODE = {}


def code_version():
    """The commit this process runs (read once: a later git pull in the checkout does not change a running worker)."""
    if "commit" not in CODE:
        from .status_view import code_commit
        CODE["commit"] = code_commit()
    return CODE["commit"]


@storage.patient
def failure_record(task_id):
    """The stored record, with `by_code` = {commit: {"count", "auto_retries"}}. The top-level `code`, `count` and
    `auto_retries` are those of the last writer: the whole record in files written before 12-25 and by nodes that
    still run such code, so they always replace the entry of that commit."""
    p = failure_file(task_id)
    try:
        f = read_record(p) if p.is_file() else {"count": 0, "errors": []}
        if not isinstance(f.setdefault("errors", []), list):
            raise ValueError("errors is not a list")
        by = {c: {"count": int(v.get("count", 0)), "auto_retries": list(v.get("auto_retries", []))}
              for c, v in (f.get("by_code") or {}).items()}
        int(f.get("count", 0)), list(f.get("auto_retries", []))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        if storage.is_fault(exc):
            raise
        from .status_view import UNREADABLE          # the count starts again; status names the file
        UNREADABLE[str(p)] = f"{type(exc).__name__}: {exc}"
        f, by = {"count": 0, "errors": []}, {}
    f["by_code"] = by
    if f.get("code") or f.get("count") or f.get("auto_retries"):
        by[f.get("code") or "unrecorded"] = {"count": int(f.get("count", 0)),
                                             "auto_retries": list(f.get("auto_retries", []))}
    return f


@storage.patient
def save_failures(task_id, f, code, mine):
    from switching.common import atomic_write_json
    f["by_code"][code] = mine
    f.update(code=code, count=mine["count"], auto_retries=mine["auto_retries"])
    atomic_write_json(failure_file(task_id), f)


def own_failures(f):
    """(commit, its {"count", "auto_retries"}) of this worker in a record; without git the last writer's."""
    code = code_version()
    if code == "?":
        code = f.get("code") or "?"
        return code, f["by_code"].get(code) or f["by_code"].get("unrecorded") or {"count": 0, "auto_retries": []}
    return code, f["by_code"].get(code) or {"count": 0, "auto_retries": []}


def failures(task_id):
    """The failure record of a task as this code version counts it. The limit is per (task, code version): failures
    and automatic restarts counted under another commit stay in the record (errors, history_count,
    earlier_auto_retries) and do not stop the task, so a pulled fix is tried without `retry-failed`
    (12-21: X15 s6.sr.train stayed stopped after its restarts were used up under older code). Each commit has its own
    count (12-25: nodes on two commits reset each other's count in turn, and a task that always fails never
    stopped)."""
    f = failure_record(task_id)
    code, mine = own_failures(f)
    others = [v for c, v in f["by_code"].items() if v is not mine]
    if any(v["count"] or v["auto_retries"] for v in others):
        f["history_count"] = int(f.get("history_count", 0)) + sum(v["count"] for v in others)
        f["earlier_auto_retries"] = (list(f.get("earlier_auto_retries", []))
                                     + [g for v in others for g in v["auto_retries"]])
    f["count"] = mine["count"]
    if mine["auto_retries"] or "auto_retries" in f:
        f["auto_retries"] = list(mine["auto_retries"])
    return f


def record_failure(task_id, error, node_fault=None):
    """node_fault: why the GPU check blames this node. The error is kept and the count stays as it is, until the task
    has met such faults on MAX_NODE_FAULTS different hosts: then the task may be the cause and they all count
    (gpu_check.counted). Nodes on older code read only the count, so they agree."""
    from switching.common import utc_now
    f = failure_record(task_id)
    code, mine = own_failures(f)
    entry = {"at": utc_now(), "host": socket.gethostname(), "code": code, "error": str(error)[:1500]}
    f.setdefault("errors", []).append(entry)
    add = 1
    if node_fault:
        entry["node_fault"] = str(node_fault)[:600]
        faults = [e for e in f["errors"] if e.get("node_fault") and e.get("code") == code and not e.get("fault_counted")]
        add = len(gpu_check.counted(faults))
        if add:
            for e in faults:
                e["fault_counted"] = True
    # a cleared record keeps its history_count and auto_retries (else the restart limit would never be reached)
    mine = {"count": mine["count"] + add, "auto_retries": mine["auto_retries"]}
    save_failures(task_id, f, code, mine)


def record_stage_failure(stage, error):
    from switching.common import JsonlLog, utc_now
    row = {"at": utc_now(), "host": socket.gethostname(), "stage": stage, "error": str(error)[:2000]}
    try:
        storage.patient(lambda: JsonlLog(env.v9_root() / ".state" / "stage-failures.jsonl", ("at", "host", "stage")).append(row))()
    except OSError as exc:               # the log has the text; this file is for the status screen
        say(f"{stage}: failure not recorded for the status screen: {exc}")


def retry_failed():
    from switching.common import atomic_write_json, utc_now
    d = env.v9_root() / ".state" / "failures"
    n = 0
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        f = failure_record(p.name[:-len(".json")])
        total = sum(v["count"] for v in f["by_code"].values())      # under every commit
        if total:
            f["history_count"] = f.get("history_count", 0) + total
            for v in f["by_code"].values():
                v["count"] = 0
            f["count"], f["cleared_at"] = 0, utc_now()
            atomic_write_json(p, f)
            n += 1
    say(f"retry-failed: cleared the failure count of {n} task(s); history kept")


def restart_limit(record):
    code = code_version()
    errors = (e.get("error", "") for e in reversed(record.get("errors", []))
              if code == "?" or e.get("code", code) == code)
    return operations.rec.retry_limit(next(errors, ""), AUTO_RETRIES)


def restarts_left(items):
    return any(it["state"] == "failed" and it.get("task")
               and len((record := failures(task_id(it["task"]))).get("auto_retries", [])) < restart_limit(record)
               for it in items)


def auto_retry(items):
    """Give each stopped task (failed MAX_FAILURES times) one more fresh failure budget, at most AUTO_RETRIES times
    per task. Only called when nothing is ready or running anywhere. Returns the task ids granted."""
    from switching.common import utc_now
    if AUTO_RETRIES <= 0:
        return []
    granted = []
    for it in items:
        if it["state"] != "failed" or not it.get("task"):
            continue
        tid = task_id(it["task"])
        f = failure_record(tid)
        code, mine = own_failures(f)
        grants = mine["auto_retries"]
        if len(grants) >= restart_limit(f) or mine["count"] < MAX_FAILURES:
            continue
        grants.append({"at": utc_now(), "host": socket.gethostname(), "count_before": mine["count"]})
        f["history_count"] = f.get("history_count", 0) + mine["count"]
        f["cleared_at"] = utc_now()
        save_failures(tid, f, code, {"count": 0, "auto_retries": grants})
        granted.append(tid)
    return granted


# ------------------------------------------------------------------ planning
@storage.patient
def plan(stage):
    from . import stages, tau
    if stage == "freeze-tau":
        return tau.status_items()
    if stage == "collect":
        from . import collect
        return collect.status_items()
    items = stages.PLANNERS[stage]()
    for it in items:
        if it["state"] == "ready" and it.get("task"):
            tid = task_id(it["task"])
            f = failures(tid)
            if f.get("count", 0) >= MAX_FAILURES:
                left = max(0, restart_limit(f) - len(f.get("auto_retries", [])))
                it.update(state="failed", reason=(f"failed {f['count']} times · restarts by itself from its checkpoint when "
                                                  f"no other V9 work is left ({left} automatic restart(s) left)" if left else
                                                  f"failed {f['count']} times, no more automatic retries")
                          + f" · last error: {f['errors'][-1]['error'][:400]}")
            elif f.get("count", 0) > 0 and f.get("errors"):
                it["retry_note"] = (f"failed {f['count']} time(s); the next free node retries it from its checkpoint "
                                    f"(attempt {f['count'] + 1} of {MAX_FAILURES}) · last error: "
                                    f"{f['errors'][-1]['error'][:400]}")
    return items


def task_id(task):
    return task.get("task_id") or task["run_id"]


def record_start(tid):
    """One line per start of a task in `.state/starts/<task id>.jsonl`: the status counts a task that was started
    again and again without finishing (12-16: a 4.2 h evaluation on nodes that stop earlier was started over 30
    times and the screen showed only RUNNING). A status aid only; never stops the worker."""
    from .status_view import starts_dir
    try:
        d = starts_dir()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{tid}.jsonl", "a") as fh:
            fh.write(json.dumps({"at": time.time(), "host": socket.gethostname(), "pid": os.getpid()}) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ GPU check
# A task uses all GPUs of the node together, so one broken GPU or link makes the node unusable. v9lib/gpu_check.py (the
# same file in every cluster project) really computes on each GPU, with a time limit. It runs as a script with the
# interpreter of a cohort: the worker's own may have a torch without CUDA.
NODE = {"fault": None, "env": None, "reload": False}     # env: why no interpreter here can run a task
NO_TORCH = {}                # {interpreter: why it cannot run a task}, from the GPU check
NO_PYTHON = {}               # {cohort: why}: its tasks are not started by this worker
NOT_TESTED = re.compile(r"not tested \((cannot import torch: .*|this torch has no CUDA support)\); it stays in use")
GPU_FAULT = "GPU fault"      # first words of the node record; status_view tells it from failures in a row by them
# The check has its own limits; this one is for a check that hangs itself.
CHECK_SECONDS = 4 * (gpu_check.IMPORT_SECONDS + gpu_check.GPU_SECONDS) + 300
# These words are about the GPU whatever torch says them. Another error (for example a torch built for a newer driver) is
# believed only when no other interpreter of this node can compute on the GPUs.
SURE_FAULT = re.compile(r"no answer in|wrong result|is wrong:|memory gives back|launch failure|illegal memory access")


def gpu_ids():
    """The GPUs a task gets (as _run_child sets them); [] when CUDA_VISIBLE_DEVICES is set and empty (CPU tests)."""
    return node.gpu_ids()


def interpreters(first=()):
    cohorts = [*first, *env.X1_COHORTS, "gemma_math", "gemma_mbpp"]
    return list(dict.fromkeys([env.cohort_python(c, sys.executable) for c in cohorts] + [sys.executable]))


def run_gpu_check(py, ids, *, idle):
    """(broken: [text], tested: bool) by gpu_check.py under one interpreter. No answer, or a check that fails itself,
    is ([], False): it says nothing about the GPUs."""
    cmd = [py, str(env.V9_DIR / "v9lib" / "gpu_check.py"), "--ids", ",".join(ids), "--group"] + (["--idle"] if idle else [])
    # the NCCL dump settings belong to the task: its trace must not be overwritten by the check
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("TORCH_NCCL_")}
    with tempfile.TemporaryFile("w+", errors="replace") as out:
        # a session of its own: a closed terminal must not end the check before its GPU processes
        proc = subprocess.Popen(cmd, env=child_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=out,
                                start_new_session=True)
        end = time.monotonic() + CHECK_SECONDS
        while proc.poll() is None:
            if STOP["flag"] or time.monotonic() > end:
                end_check(proc)
                return [], False
            time.sleep(0.2)
        out.seek(0)
        lines = [ln.strip()[:600] for ln in out if ln.strip()]
    for line in lines[-12:]:
        say(f"GPU check: {line}")
    no_torch = [m.group(1) for m in map(NOT_TESTED.search, lines) if m]
    if len(no_torch) >= len(ids) and not storage.TEXT.search(no_torch[0]):     # a volume that did not answer is no verdict
        NO_TORCH[py] = no_torch[0]
    broken = [ln[len("BROKEN "):] for ln in lines if ln.startswith(("BROKEN GPU ", "BROKEN NODE "))]
    return broken, proc.returncode == 0 and not any("not tested (" in ln for ln in lines)


def end_check(proc):
    """Kill the check with its GPU processes (each in its own session). Stopped first, so that it starts no more."""
    try:
        os.kill(proc.pid, signal.SIGSTOP)
        found = descendants(proc.pid)
        proc.kill()
        kill_left(found)
        proc.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def gpu_fault(*, idle=False, cohort=None):
    """Why the GPUs of this node cannot run a task, else None. Never raises. `idle`: nothing of ours is on them now."""
    try:
        ids, doubt, began = gpu_ids(), None, time.monotonic()
        for py in interpreters((cohort,) if cohort else ()) if ids else ():
            if doubt is None and time.monotonic() - began > gpu_check.IMPORT_SECONDS:
                say("GPU check gave no result in time (slow shared disk?); the node stays in use")
                return None                  # the next interpreters read from the same disk, up to 15 min each
            try:
                broken, tested = run_gpu_check(py, ids, idle=idle)
            except OSError as exc:           # this interpreter does not start
                say(f"GPU check not possible with {py}: {exc}")
                NO_TORCH[py] = f"does not start: {exc}"
                continue
            if STOP["flag"]:
                return None
            if broken:
                doubt = doubt or "; ".join(broken)
                if any(SURE_FAULT.search(b) or gpu_check.hardware_error(b) for b in broken):
                    return "; ".join(broken)
            elif tested:
                return None
        return doubt
    except Exception as exc:  # noqa: BLE001 - an error of the check says nothing about the GPUs
        try:
            say(f"GPU check failed itself, the node stays in use: {type(exc).__name__}: {exc}")
        except OSError:
            pass
        return None


PEER_SECONDS = 150.0


def local_workers():
    """Pids of other live V9 workers on this host."""
    return [r["pid"] for r in live_workers() if r.get("host") == socket.gethostname()
            and r.get("pid") != os.getpid() and Path(f"/proc/{r.get('pid')}").exists()]


def without_python():
    """Fills NO_PYTHON and returns why no cohort has an interpreter that can run its tasks, else None. An import that was
    only slow is not in NO_TORCH."""
    missing = os.environ.get("V9_NO_VENV")       # v9/run.sh: this worker runs under the system's python3 instead
    pythons = {c: env.cohort_python(c, sys.executable) for c in (*env.X1_COHORTS, "gemma_math", "gemma_mbpp")}
    why = {c: f"no Python at {missing}" if missing and py == sys.executable else NO_TORCH.get(py) and f"{py}: {NO_TORCH[py]}"
           for c, py in pythons.items()}
    if all(why.values()):
        return "; ".join(dict.fromkeys(why.values()))
    NO_PYTHON.update({c: w for c, w in why.items() if w})
    return None


def node_unusable(stages):
    """Before the first task: why this node must take none, else None."""
    ids, nproc = gpu_ids(), os.environ.get("V9_NPROC", "4")
    if not ids or not set(stages) - {"freeze-tau", "collect"}:
        return None
    if nproc.isdigit() and len(ids) < int(nproc):
        return f"a task needs {nproc} GPUs and CUDA_VISIBLE_DEVICES names {len(ids)}"
    if BEAT["beat"] is not None:
        BEAT["beat"].rec["stages"] = []      # other nodes leave no task to this one yet
    beat(state="checking", doing="testing the GPUs")
    end_orphans()
    say(f"testing GPU {','.join(ids)}")
    fault = gpu_fault(idle=True)
    if fault and "another program holds" in fault and local_workers():
        # a worker whose terminal was closed is still saving: this start is not a second one
        say(f"another V9 worker of this node is on the GPUs; waiting up to {PEER_SECONDS:.0f} s for it to end")
        end = time.monotonic() + PEER_SECONDS
        while local_workers() and time.monotonic() < end and not STOP["flag"]:
            time.sleep(0.5)
        fault = gpu_fault(idle=True)
    if fault is None and not STOP["flag"]:
        NODE["env"] = without_python()
    return fault


# ------------------------------------------------------------------ launching one GPU task
class NoInterpreter(Exception):
    """The Python of a cohort does not start on this node: nothing is wrong with the task."""


def launch(stage, it):
    from switching.common import Busy, atomic_write_json, file_lock
    cohort, task = it["cohort"], it["task"]
    tid = task_id(task)
    tfile = v9c(cohort) / "matrix" / stage / f"{tid}.json"
    atomic_write_json(tfile, {"stage": stage, "cohort": cohort, "tasks": [task]})
    lease = v9c(cohort) / "leases" / f"{tid}.lock"
    try:
        with file_lock(lease):
            from .status_view import running_dir
            if say.path is None:
                say.path = log_path()   # the record names the log this task's output goes to
            record = running_dir() / f"{tid}.json"
            atomic_write_json(record, {"task_id": tid, "stage": stage, "cohort": cohort, "key": it.get("key"),
                                       "host": socket.gethostname(), "pid": os.getpid(), "started_at": time.time(),
                                       "log": str(say.path)})
            t0 = time.time()
            record_start(tid)
            beat(state="working", doing="running a task", task_id=tid, stage=stage, cohort=cohort, key=it.get("key"),
                 task_started=t0)
            try:
                gpu_time.CLOCK.begin(operations.measured(it)["gpus"])
                rc = operations.monitored(_run_child, stage, it, tid, tfile, code_version(), CRASH)
                CRASH["seconds"] = time.time() - t0
                CRASH["time"] = gpu_time.CLOCK.end(**operations.parts(cohort, task, t0)) if rc == 0 else None
                if rc == 0:
                    pass                     # attempt() asks the planner whether the output counts
                elif rc != RESUMABLE and not STOP["flag"]:
                    # still under the lease: no other node starts the task before its failure is judged
                    beat(state="working", doing="testing the GPUs after a failure", task_id=tid, stage=stage,
                         cohort=cohort, key=it.get("key"), task_started=t0)
                    fault = gpu_fault(cohort=cohort)
                    if fault is None and CRASH.get("hardware"):
                        fault = f"the error names the GPU: {CRASH['hardware']}"
                    # a stop during the check: nothing is known about the node, so the failure is not counted
                    CRASH.update(judged=fault is not None or not STOP["flag"], fault=fault)
                return rc
            finally:
                gpu_time.CLOCK.end()
                try:
                    record.unlink(missing_ok=True)
                except OSError:
                    pass                     # the exit code matters more; the record of an ended worker is not shown
                beat(state="choosing", doing="choosing the next task")
    except Busy:
        return 75


class TaskLog:
    """The task's output: to the log, and to the screen unless the log is all there is. Lines can be lost (closed terminal,
    full volume); the task goes on."""

    def __init__(self):
        try:
            self.fh = None if say.log_only else open(say.path or log_path(), "a")
        except OSError:
            self.fh = None

    def write(self, line):
        for out in (sys.stdout, self.fh):
            try:
                if out is not None:
                    out.write(line)
            except (OSError, ValueError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if self.fh is not None:
                self.fh.close()
        except OSError:
            pass


def exit_marker(path):
    """exit code that rank 0 wrote for this task, else None."""
    try:
        return storage.patient(read_record)(path).get("exit_code")
    except (OSError, ValueError):
        return None


# {"question/300": [first number seen, when]} of the running task: the time left is counted from here, because a task that
# continues begins at the number it had saved
def note_progress(line):
    from .status_view import PROGRESS
    found = PROGRESS.findall(line)
    if not found or BEAT["beat"] is None:
        return
    word, n, m = found[-1][0].lower(), int(found[-1][1]), int(found[-1][2])
    first = BEAT["beat"].rec.get("progress_from") or {}
    key = f"{word}/{m}"
    if key not in first or n < first[key][0]:        # n smaller: the next block of the same kind
        BEAT["beat"].rec["progress_from"] = {**first, key: [n, time.time()]}


def _run_child(stage, cohort, tid, tfile):
    py = env.cohort_python(cohort, sys.executable)
    exit_file = env.v9_root() / ".state" / "exit" / f"{socket.gethostname()}-{os.getpid()}.json"
    exit_file.parent.mkdir(parents=True, exist_ok=True)
    exit_file.unlink(missing_ok=True)
    nproc = os.environ.get("V9_NPROC", "4")
    cmd = [py, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", "--max_restarts=0",
           str(env.V9_DIR / "child.py"), "--cohort", cohort, "--task-file", str(tfile), "--root", str(env.v9_root())]
    token = f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
    # 12-21: X15 s6 bank_sr_t025 died three times with SIGABRT "in a thread with no Python frame" and the failure
    # record held no cause. NCCL prints its own error only with NCCL_DEBUG=WARN, and a C++ exception's stack only
    # with TORCH_SHOW_CPP_STACKTRACES=1; both are log output only (an operator's own setting is kept).
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")
    # 12-21 log: rank 0 waited 6 h in ALLREDUCE SeqNum 35 while ranks 1-3 had completed 34 and enqueued nothing more,
    # i.e. they were stuck outside NCCL, and nothing recorded where. The flight recorder writes each rank's last
    # collectives on a timeout, and the worker asks every live rank for its Python stacks (SIGUSR1, the handler
    # cluster_child registers) the moment the watchdog reports the timeout.
    progress = env.v9_root() / ".state" / "progress" / tid
    progress.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")
    os.environ.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
    os.environ["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] = str(progress / "nccl-trace-rank-")
    child_env = dict(os.environ, V8_EXIT_FILE=str(exit_file), PYTHONUNBUFFERED="1", V8_FAILURE_TOKEN=token,
                     SRGC_PROGRESS_DIR=str(env.v9_root() / ".state" / "progress" / tid),
                     CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    left = operations.ops.remaining_seconds()
    if left is not None:  # a new child must not restart the worker's allocation clock
        child_env["H100_DEADLINE_EPOCH"] = str(time.time() + left)
    say(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {socket.gethostname()} stage={stage} cohort={cohort} task={tid}")
    with TaskLog() as fh:
        if STOP["flag"]:
            return RESUMABLE
        try:
            proc = subprocess.Popen(cmd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as exc:
            if storage.is_fault(exc):
                raise
            raise NoInterpreter(f"{py} does not start: {exc}") from exc
        STOP["child"] = proc
        if STOP["flag"]:  # the worker was stopped while Popen was creating torchrun
            _on_signal(signal.SIGTERM, None)
        crashes, saved, error, native, dumped = [], None, None, [], []
        exits, summary_rank, hardware = [], None, None
        heard = {"at": time.time()}
        threading.Thread(target=watch_silence, args=(proc, heard, tid), daemon=True).start()
        watchdog = threading.Thread(target=watch_end, args=(proc, heard, tid, progress), daemon=True)
        watchdog.start()
        cleaner = threading.Thread(target=end_left, args=(proc, token, heard), daemon=True)
        cleaner.start()
        for line in output_lines(proc.stdout, heard):
            heard["at"] = time.time()
            collective_watch.observe(heard, line)
            operations.observe(line)
            fh.write(line)
            note_progress(line)
            m = ERROR_LINE.match(line.strip())
            if m and not (error and "ChildFailedError" in line):   # torchrun's own error comes after the rank's
                error = m.group(1)[:300]
            if len(native) < 3 and NATIVE_LINE.search(line):
                native.append(line.strip()[:300])
            if hardware is None and (m or NATIVE_LINE.search(line)):
                hardware = gpu_check.hardware_error(line)
            if WATCHDOG_TIMEOUT.search(line) and not dumped:
                dumped = dump_rank_stacks(proc.pid)
                say(f"collective timeout: asked {len(dumped)} rank process(es) for their stacks (SIGUSR1)")
            m = RANK_SIGNAL.search(line)
            if m:
                crashes.append(m.group(2))
            m = SUMMARY_RANK.search(line)
            if m:
                summary_rank = int(m.group(1))
            m = RANK_EXIT.search(line)
            if m:
                exits.append((summary_rank, int(m.group(1))))
            m = SAVED_UPDATE.search(line)
            if m:
                saved = int(m.group(1))
        rc = proc.wait()
        STOP["child"] = None
        cleaner.join(timeout=LEFT_SECONDS + RANK_EXIT_WAIT + 10)
        proc.stdout.close()
        if heard.get("ended"):
            # A rank can close the pipe before it finishes exiting. Keep this task's lease during cleanup.
            watchdog.join(timeout=1.0 + RANK_EXIT_WAIT)
    child_code = exit_marker(exit_file)
    try:
        exit_file.unlink(missing_ok=True)
    except OSError:
        pass                     # removed before the next task starts
    rc, CRASH["why"] = classify_exit(rc, child_code, crashes, STOP["flag"], exits)
    CRASH["error"] = error if rc != 0 else None
    CRASH["hardware"] = hardware if rc != 0 else None
    CRASH["native"] = " / ".join(native) if rc != 0 and native else None
    if CRASH["why"]:
        try:
            where = crash_place(env.v9_root() / ".state" / "progress" / tid, token)
        except OSError:
            where = None
        CRASH["why"] += (f"; on {socket.gethostname()}" + (f", last saved update {saved}" if saved is not None else "")
                         + (f"; {where}" if where else "; no fault dump was written"))
    if heard.get("ended") and rc != 0 and not STOP["flag"]:   # rank 0 may have written 75 for the worker's own SIGTERM
        rc, CRASH["why"] = SILENT_EXIT, heard["ended"]
    return rc


SAVED_UPDATE = re.compile(r"resumes from saved update (\d+)")


def crash_place(directory, token):
    """'rank N <Fatal Python error kind> in f (file:line) <- ...' from this attempt's native fault logs
    (v8_task_entry.install_native_fault_handler files, read with V8 status's parser), else None."""
    import hashlib
    key = hashlib.sha256(token.encode()).hexdigest()[:24]
    try:
        sys.path.insert(0, str(env.REPO / "scripts"))
        from v8_status import fault_text, native_crash_frames
    except Exception:  # noqa: BLE001 - no parser: say nothing rather than guess
        return None
    for path in sorted(Path(directory).glob(f"native-fault-rank-*-{key}.log")):
        dump = fault_text(path)
        if dump and "Fatal Python error" in dump:
            kind = re.search(r"Fatal Python error: ([A-Za-z ]+)", dump)
            frames = native_crash_frames(dump)
            rank = path.name.split("-")[3]
            return (f"rank {rank} {kind.group(1).strip() if kind else 'native fault'} in "
                    + (" <- ".join(frames) if frames else "a thread with no Python frame (CUDA/NCCL/native library)")
                    + f" ({path})")
    return None


# torchrun's failure summary: "traceback : Signal 11 (SIGSEGV) received by PID 620590"
RANK_SIGNAL = re.compile(r"Signal (\d+) \((SIG[A-Z0-9]+)\) received by PID")
# its exit codes: "  rank      : 2 (local_rank: 2)" then "  exitcode  : 1 (pid: 620592)"
SUMMARY_RANK = re.compile(r"^\s*rank\s*:\s*(\d+) \(local_rank")
RANK_EXIT = re.compile(r"^\s*exitcode\s*:\s*(-?\d+) \(pid")
RESUMABLE = 75
STOP_SIGNALS = ("SIGTERM", "SIGINT", "SIGHUP")
CRASH = {"why": None, "error": None, "native": None, "hardware": None, "judged": False, "fault": None}
# 12-21: what a native abort says before it dies (C++ terminate, NCCL or CUDA error, watchdog); the first lines are
# kept with the failure record, so the status says why a rank aborted "in a thread with no Python frame".
NATIVE_LINE = re.compile(r"terminate called|what\(\):|NCCL (?:error|WARN)|ncclInternalError|ncclSystemError|"
                         r"ncclUnhandledCudaError|ncclRemoteError|CUDA error|DistBackendError|Watchdog caught|"
                         r"illegal memory access|device-side assert|CUBLAS_STATUS|cudaError|NCCL watchdog", re.I)
# 12-15: status showed 65 X12 failures as only 'exit code 1'. The last Python error line of the child's output is
# kept with the failure record so the screen says what failed.
ERROR_LINE = re.compile(r"^(?:\[rank\d+\]:?\s*)?([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)\b.*)$")


def classify_exit(rc, child_code, crashes, stopping, exits=()):
    """(rc, reason). A rank that died by its own signal (SIGSEGV, SIGABRT, SIGKILL from the OOM killer, ...)
    is a failure even when rank 0 then wrote 75: torchrun stops the other ranks with SIGTERM after the first
    crash, and rank 0 reports that SIGTERM as a resumable interruption. Without this the task never counts a
    failure and a node can crash on it again and again. A stop this worker asked for, or a SIGTERM/SIGINT/
    SIGHUP from outside (pod shutdown), stays resumable (75). `exits` = (rank, exit code) of torchrun's failure
    summary: a rank that ended with a Python error (exit code 1; 12-25: a CUDA out of memory on rank 2) is a failure
    in the same way; rank 0 then wrote 75 only because torchrun stopped it."""
    own = [c for c in crashes if c not in STOP_SIGNALS]
    if rc == 0 and child_code != RESUMABLE:
        return 0, None
    if own and not stopping:
        sig = own[0]
        num = getattr(signal, sig, None)
        return 128 + int(num) if num is not None else 1, (
            f"a GPU process crashed with {sig}; torchrun then stopped the other ranks (resumes from its last "
            f"saved update on the next attempt)")
    # A pod can stop torchrun or a nonzero rank before rank 0 creates the
    # marker. Do not exhaust the failure budget for a clean shutdown. Actual
    # exceptions and fatal signals on any rank still take precedence.
    stop_codes = {-int(getattr(signal, sig)) for sig in STOP_SIGNALS}
    errors = [(rank, code) for rank, code in exits if code not in (0, RESUMABLE) and code not in stop_codes]
    if child_code == RESUMABLE and errors and not stopping:
        rank, code = errors[0]
        return code, (f"rank {'?' if rank is None else rank} ended with exit code {code} (an error of that rank); "
                      f"torchrun then stopped the other ranks (resumes from its last saved update on the next attempt)")
    if child_code == RESUMABLE:
        return RESUMABLE, None
    if child_code is None and not errors and (
            rc in stop_codes or any(c in STOP_SIGNALS for c in crashes)
            or any(code in stop_codes or code == RESUMABLE for _, code in exits)):
        return RESUMABLE, None
    return rc, None


WATCHDOG_TIMEOUT = re.compile(r"Watchdog caught collective operation timeout", re.I)


def child_pids(pid):
    """Direct children of a process (torchrun's rank processes), from /proc."""
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(errors="replace")
        except OSError:
            continue
        if int(stat.rsplit(")", 1)[1].split()[1]) == pid:
            out.append(int(entry.name))
    return sorted(out)


def catches(pid, signum):
    """True when the process has its own handler for the signal (SigCgt of /proc/<pid>/status)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) >> (int(signum) - 1) & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


def dump_rank_stacks(torchrun_pid, *, only_handled=False):
    """SIGUSR1 to every rank process under torchrun: each writes all its threads' Python stacks to its dump file
    (cluster_child.install_diagnostics registers the handler). Never signals torchrun itself. `only_handled` skips a
    rank that has no SIGUSR1 handler yet (the default action of SIGUSR1 ends the process)."""
    sent = []
    for pid in child_pids(torchrun_pid):
        if only_handled and not catches(pid, signal.SIGUSR1):
            continue
        try:
            os.kill(pid, signal.SIGUSR1)
            sent.append(pid)
        except OSError:
            pass
    return sent


# 12-21: the log of X15 s6.sr.train showed rank 0 waiting 6 h in a collective with no record of where the other
# ranks were, and a node that ends before that limit leaves no record at all. A task whose ranks print nothing for
# this long is asked once for its Python stacks (written to <cohort>/.multi-node/stacks/<task>-rank<r>.txt; `report`
# prints their end). 0 turns it off.
# 2026-12-29: a task that stayed silent after that held its node until the node went away: the worker keeps the lease,
# so no other node can take it. After SILENT_END_SECONDS without output or a write to its progress folder the worker
# ends it and counts a failure; the next try continues from what it saved, on another live node first. Healthy tasks
# print about every minute. 0 turns only this part off.
SILENT_DUMP_SECONDS = float(os.environ.get("V9_SILENT_DUMP_SECONDS", "7200"))
SILENT_END_SECONDS = float(os.environ.get("V9_SILENT_END_SECONDS", "10800"))
SILENT_EXIT = 124


def newest_file(directory):
    newest = 0.0
    try:
        for path in Path(directory).iterdir():
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                continue
    except OSError:
        pass
    return newest


def process_table():
    """{pid: (parent pid, start time)} from /proc. A process name is cut at 15 bytes, so it may not be valid UTF-8."""
    out = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                f = (entry / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if f[0] not in "ZX":
                out[int(entry.name)] = (int(f[1]), f[19])
    return out


def descendants(pid):
    """{pid: start time} of every process below pid. torchrun starts each rank in a session of its own, so a signal to
    torchrun's process group does not reach the ranks, and they keep the GPU memory after torchrun is gone."""
    table, out, level = process_table(), {}, {pid}
    while level:
        level = {p for p, (parent, _) in table.items() if parent in level and p not in out}
        out.update({p: table[p][1] for p in level})
    return out


RANK_EXIT_WAIT = 2.0


def kill_left(found):
    """SIGKILL to the processes of descendants() that still run (same pid and start time); returns them."""
    table = process_table()
    left = [p for p, began in found.items() if p in table and table[p][1] == began]
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    # Delivery is asynchronous. Wait only for these exact processes, never a new owner of the same PID.
    deadline = time.monotonic() + RANK_EXIT_WAIT
    waiting = left
    while waiting and time.monotonic() < deadline:
        table = process_table()
        waiting = [p for p in waiting if p in table and table[p][1] == found[p]]
        if waiting:
            time.sleep(0.05)
    return left


LEFT_SECONDS = 10.0      # after torchrun ended, for what it started to end by itself


def with_environment(match):
    """{pid: start time} of the other processes whose environment (bytes, as they were started) fulfils `match`. Finds
    a rank also after torchrun was killed, when it is no longer below any process of this worker."""
    out = {}
    for pid, (_, began) in process_table().items():
        try:
            if pid != os.getpid() and match(Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")):
                out[pid] = began
        except OSError:
            continue
    return out


def end_left(proc, token, heard):
    """When torchrun has ended, end what is left of its task: it would keep the GPU memory, and the output pipe with it
    the worker. heard["gone"] then lets the worker go on also when a process hangs in the driver and cannot be killed."""
    mark = f"V8_FAILURE_TOKEN={token}".encode()
    try:
        proc.wait()
        end = time.monotonic() + LEFT_SECONDS
        found = with_environment(lambda e: mark in e)
        while found and time.monotonic() < end:
            time.sleep(0.2)
            found = with_environment(lambda e: mark in e)
        if found:
            say(f"ended {len(kill_left(found))} process(es) of the task that torchrun left behind")
    except OSError:
        pass
    finally:
        heard["gone"] = True


def output_lines(pipe, heard):
    """Lines of the task's output until the pipe closes, or until heard["gone"] and nothing more is there."""
    decode = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True).decode
    rest = ""
    while True:
        gone = heard.get("gone")
        if select.select([pipe], [], [], 0.0 if gone else 1.0)[0]:
            data = os.read(pipe.fileno(), 65536)
            *lines, rest = (rest + decode(data, final=not data)).split("\n")
            for line in lines:
                yield line + "\n"
            if data:
                continue
        elif not gone:
            continue
        if rest:
            yield rest
        return


ORPHAN_SECONDS = 60.0     # for the ranks of a killed worker to save and end


def end_orphans():
    """A worker that was killed (SIGKILL) leaves its torchrun and ranks on the GPUs. Its lease is free, so another node may
    already run the task: stop them (SIGTERM saves), else this node would look occupied for ever."""
    folder = re.escape(f"{env.v9_root()}/.state/exit/{socket.gethostname()}-")
    mark = re.compile(rb"V8_EXIT_FILE=" + folder.encode() + rb"(\d+)\.json")

    def orphan(environment):
        pid = next((int(m.group(1)) for m in map(mark.fullmatch, environment) if m), None)
        if pid is None or pid == os.getpid():
            return pid is not None           # the number of the dead worker was given to this one
        try:
            return b"orchestrate" not in Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return True
    try:
        found = with_environment(orphan)
        if not found:
            return
        say(f"stopping {len(found)} process(es) that a killed worker left on this node")
        table = process_table()
        for pid in found:
            if pid in table and table[pid][0] not in found:      # torchrun passes it on to its ranks
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        end = time.monotonic() + ORPHAN_SECONDS
        while found and time.monotonic() < end and not STOP["flag"]:
            time.sleep(0.2)
            found = with_environment(orphan)
        kill_left(found)
    except OSError:
        pass


def end_silent(proc, *, grace=120.0):
    """SIGTERM to torchrun (it ends its ranks, by SIGKILL after its own 30 s), then SIGKILL to whatever is left below it.
    A process left over keeps GPU memory and the output pipe this worker reads."""
    found = descendants(proc.pid)
    try:
        proc.send_signal(signal.SIGTERM)
    except OSError:
        pass
    end = time.time() + grace
    while proc.poll() is None and time.time() < end:
        time.sleep(min(1.0, grace / 10))
    if proc.poll() is None:
        found.update(descendants(proc.pid))
        proc.kill()
    kill_left(found)


def watch_end(proc, heard, tid, directory, *, limit=None, poll=None, grace=120.0):
    """End a task that stays silent; heard["ended"] tells _run_child that this was no ordinary interruption."""
    limit = SILENT_END_SECONDS if limit is None else float(limit)
    if limit <= 0:
        return False
    poll = min(60.0, limit / 4) if poll is None else poll
    while proc.poll() is None:
        time.sleep(poll)
        quiet = time.time() - max(heard["at"], newest_file(directory))
        stuck = collective_watch.stalled(heard, limit)
        if STOP["flag"] or proc.poll() is not None or (not stuck and quiet < limit):
            continue
        heard["ended"] = stuck or (f"no output for {quiet / 60:.0f} min on {socket.gethostname()}: ended by the worker "
                          f"(hung GPU call?); the next try continues from what it saved")
        try:
            say(f"task {tid}: {heard['ended']}")
        except OSError:
            pass
        end_silent(proc, grace=grace)
        return True
    return False


def watch_silence(proc, heard, tid, *, limit=None, poll=None):
    limit = SILENT_DUMP_SECONDS if limit is None else float(limit)
    if limit <= 0:
        return []
    poll = min(60.0, limit / 4) if poll is None else poll
    while proc.poll() is None:
        time.sleep(poll)
        quiet = time.time() - heard["at"]
        if proc.poll() is None and quiet >= limit:
            sent = dump_rank_stacks(proc.pid, only_handled=True)
            try:
                say(f"task {tid}: no output for {quiet / 60:.0f} min; asked {len(sent)} rank process(es) for their "
                    f"stacks (SIGUSR1, written to the cohort's .multi-node/stacks/{tid}-rank*.txt); the task goes on")
            except OSError:
                pass
            return sent
    return []


def failure_text(rc):
    why = CRASH.get("why")
    err = CRASH.get("error")
    native = CRASH.get("native")
    return (f"exit code {rc}" + (f": {why}" if why else "") + (f" · {err}" if err else "")
            + (f" · native: {native}" if native else ""))


def _on_signal(signum, frame):  # noqa: ARG001
    STOP["flag"] = True
    node.mark(stopping=True)
    child = STOP.get("child")
    if child is not None and child.poll() is None:
        try:
            child.send_signal(signal.SIGTERM)
        except OSError:
            pass


# ------------------------------------------------------------------ CPU stages
def run_freeze_tau(quiet=False):
    from . import tau
    try:
        rec, how = tau.freeze()
        if quiet and how == "reused":
            return True
        say(f"freeze-tau: {how} tau={rec['tau']} (basis {rec['basis']}, best mean {100 * rec['best_mean_reward_fraction']:.2f}%) "
            f"-> {env.v9_root() / 'frozen' / 'tau.json'}")
        return True
    except Blocked as exc:
        say(f"freeze-tau: not ready: {exc}")
        return False


def run_v10_report():
    """switch-v10 section of the report (paper/v10_report.txt): written whether or not the V9 files are ready."""
    try:
        from v10lib import report
        path = report.write_report()
        say(f"collect: wrote {path} (switch-v10 section)")
    except Exception as exc:  # noqa: BLE001 - the V9 files do not depend on it
        say(f"collect: switch-v10 section not written: {type(exc).__name__}: {exc}")


def run_v11_report():
    """switch-v11 section of the report (paper/v11_report.txt and the files of paper/v11/)."""
    try:
        from v11lib import report
        say(f"collect: wrote {report.write_report()} (switch-v11 section)")
    except Exception as exc:  # noqa: BLE001 - the other result files do not depend on it
        say(f"collect: switch-v11 section not written: {type(exc).__name__}: {exc}")


def run_code_rescore():
    """Count of saved MBPP answers that change under code verifier v4 (paper/code_rescore.txt)."""
    try:
        from . import rescore_code
        path = rescore_code.run(stop=lambda: STOP["flag"])
        if path is not None:
            say(f"collect: wrote {path} (saved code answers under verifier v4)")
    except Exception as exc:  # noqa: BLE001 - the result files do not depend on it
        say(f"collect: saved code answers not re-scored: {type(exc).__name__}: {exc}")


def run_collect():
    from . import collect, common
    common.EVALS = {}
    try:
        res = collect.collect()
        say(f"collect: wrote {res['written']} (measured cells {res['measured']}, pending cells {res['pending']})")
        return True
    except Blocked as exc:
        say(f"collect: not ready: {exc}")
        return False
    finally:
        common.EVALS = None
        run_v10_report()
        run_v11_report()
        run_code_rescore()


# ------------------------------------------------------------------ worker loop
GPU_STAGES = ("x1", "x2", "x5", "x3", "x4", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x21", "x19", "x20")


def wait_reason(items):
    """Why this worker should wait instead of exiting (None: nothing can open up)."""
    # ready items reach here only when this worker already tried them (busy elsewhere or failed once)
    blocked = [it for it in items if it["state"] in ("blocked", "ready")]
    if not blocked:
        return None
    others = others_working()
    if others:
        busy = "run" if all(o.get("state") == "working" for o in others) else "run or choose"
        return (f"{len(blocked)} task(s) cannot start yet; {len(others)} other node(s) {busy} V9 tasks: "
                + ", ".join(sorted({o['host'] for o in others})[:3]))
    v8 = [it for it in blocked if "V8" in (it.get("reason") or "")]
    live = v8_live()
    if v8 and live:
        return f"{len(v8)} task(s) wait for V8 results; V8 workers are live on {', '.join(live[:4])}"
    return None


def nap(seconds):
    end = time.time() + seconds
    while not STOP["flag"] and time.time() < end:
        time.sleep(min(5.0, max(0.0, end - time.time())))


NOT_ACCEPTED = 70
STORAGE_ENDS = 3         # per task and worker: so often a storage error of a task is not counted


def accepted(stage, tid):
    """After exit code 0: does the planner agree that the task is done? Without this a task whose output is missing or
    rejected was started again without end, with no failure counted (50 starts in a test). A plan that cannot be made
    now says nothing."""
    try:
        return not any(it.get("task") and task_id(it["task"]) == tid and it["state"] in ("ready", "failed")
                       for it in plan(stage))
    except Exception:  # noqa: BLE001 - the next round plans this stage again and records the error
        return True


def reload_needed():
    """True when the files of the checkout are no longer those this worker was started from (v9lib/source.py)."""
    src = CODE.get("source")
    if src is not None and not NODE["reload"] and src.changed():
        NODE["reload"] = True
    return NODE["reload"]


def work(stages):
    def sleep(seconds):
        nap(seconds)
        return not STOP["flag"]
    storage.HOOKS.update(sleep=sleep, say=say)
    try:
        return _work(stages)
    except OSError as exc:       # a storage fault that was being waited out when the worker was asked to stop
        if not (STOP["flag"] and storage.is_fault(exc)):
            raise
        return []
    finally:
        storage.HOOKS.update(sleep=None, say=None)


def _work(stages):
    attempted, failed = set(), []
    again = set()                # attempted, but not at fault: held by another node, or the volume was full
    full = []                    # tasks that the storage ended in this round
    storage_ends = []            # every such end in this worker
    progressed_once = False
    last_wait, passes, rounds, after_wait = None, 0, -1, False
    health = NodeHealth()
    schedule = operations.Schedule()
    if BEAT["beat"] is not None:
        BEAT["beat"].rec["stages"] = list(stages)

    def attempt(stage, it):
        """Run one task; True when it finished."""
        tid = task_id(it["task"])
        if reload_needed() or not schedule.ready([it]):  # estimates can expire while the previous task was running
            return False
        it["_estimate_seconds"] = schedule.estimate(it)
        attempted.add(tid)
        CRASH.update(judged=False, fault=None, seconds=0.0)
        while True:
            try:
                rc = launch(stage, it)
                break
            except NoInterpreter as exc:
                NO_PYTHON[it["cohort"]] = str(exc)
                record_stage_failure(stage, f"{it['cohort']}: {exc}")
                failed.append(f"{stage}:{it['cohort']}")
                say(f"{stage}: no task of {it['cohort']} is started on this node: {exc}")
                return False
            except OSError as exc:           # before the task started, or while its records were written
                if not storage.is_fault(exc):
                    record_stage_failure(stage, f"{tid} could not be started: {type(exc).__name__}: {exc}")
                    failed.append(f"{stage}:{tid}")
                    say(f"{stage}: task {tid} could not be started: {type(exc).__name__}: {exc}")
                    return False
                if not storage.wait(exc):
                    return False
        if rc == 0 and not accepted(stage, tid):
            rc = NOT_ACCEPTED
            CRASH.update(why="the task ended without an error, but its output is missing or not accepted", error=None, native=None)
        if rc == 0:
            record_done_time(stage, it, tid, CRASH["seconds"], CRASH.get("time"))
            say(f"{stage}: time of {tid}: {gpu_time.duration(CRASH['seconds'])}  {gpu_time.text(CRASH.get('time'))}".rstrip())
            schedule.completed(it)
            health.success()
            return True
        if rc == 75 or (STOP["flag"] and not CRASH["judged"]):
            again.add(tid)
            say(f"{stage}: {tid} busy on another node or interrupted (resumable)")
            return False
        if reload_needed():
            say(f"{stage}: task {tid} ended with rc={rc} while the files of the checkout changed; not counted")
            return False
        fault = CRASH["fault"]
        if (not fault and storage.TEXT.search(CRASH.get("error") or "")
                and storage_ends.count(tid) < STORAGE_ENDS):     # more often with a volume that takes data: not the volume
            storage_ends.append(tid)
            say(f"{stage}: task {tid} ended because of the storage ({CRASH['error']}); not counted, it goes on from its last save")
            again.add(tid)
            full.append(tid)
            health.failure(tid, it["cohort"])
            storage.until_writable(env.v9_root() / ".state")
            return False
        record_failure(tid, failure_text(rc), node_fault=fault)
        failed.append(f"{stage}:{tid}")
        if fault:
            health.fault = NODE["fault"] = fault
            say(f"{stage}: task {tid} failed rc={rc} because of this node: {fault}. Not counted against the task; it goes "
                f"on from its last save on another node")
            return False
        health.failure(tid, it["cohort"])
        say(f"{stage}: task {tid} FAILED rc={rc}{(' (' + CRASH['why'] + ')') if CRASH.get('why') else ''} (attempt kept; rerunning resumes)")
        return False

    while not STOP["flag"] and not health.broken() and not reload_needed():
        rounds += 1
        progressed = False
        seen, late, doubtful, others_take = [], [], [], []
        beat(state="choosing", doing="choosing the next task", **({"after_wait": True} if after_wait else {}))
        for stage in stages:
            if STOP["flag"] or health.broken() or NODE["reload"]:
                break
            if stage == "freeze-tau":
                try:
                    storage.patient(run_freeze_tau)(quiet=progressed_once or rounds > 0)
                except Exception as exc:  # noqa: BLE001
                    record_stage_failure(stage, f"{type(exc).__name__}: {exc}")
                    failed.append(stage)
                    say(f"freeze-tau FAILED: {type(exc).__name__}: {exc}")
                continue
            if stage == "collect":
                continue
            try:
                items = plan(stage)
            except Exception as exc:  # noqa: BLE001 - this stage only
                if STOP["flag"] or reload_needed():
                    break
                record_stage_failure(stage, f"{type(exc).__name__}: {exc}")
                failed.append(stage)
                say(f"{stage} planning FAILED (stage skipped): {type(exc).__name__}: {exc}")
                continue
            seen += items
            ready = [it for it in items if it["state"] == "ready" and it.get("task") and
                     task_id(it["task"]) not in attempted and it["cohort"] not in NO_PYTHON]
            ready = schedule.ready(ready)
            late += [(stage, it) for it in ready if it.get("late")]
            ready = [it for it in ready if not it.get("late")]
            for it in ready:
                if STOP["flag"] or health.broken() or NODE["reload"]:
                    break
                if it["cohort"] in NO_PYTHON:
                    continue
                if health.left_to_others(stage, task_id(it["task"])):
                    others_take.append(task_id(it["task"]))
                    continue
                if health.doubtful_cohort(it["cohort"]):
                    doubtful.append((stage, it))
                    continue
                if attempt(stage, it):
                    progressed = progressed_once = True
                    break
            if progressed:
                break
        # late tasks (X1 Random) only when no other stage had a ready task this round; tasks of a cohort that just
        # failed twice in a row after every other one
        rest = [] if progressed else late + doubtful
        while rest and not STOP["flag"] and not health.broken() and not NODE["reload"]:
            n = next((i for i, (_, it) in enumerate(rest) if not health.doubtful_cohort(it["cohort"])), 0)
            stage, it = rest.pop(n)
            if task_id(it["task"]) in attempted or it["cohort"] in NO_PYTHON:
                continue
            if health.left_to_others(stage, task_id(it["task"])):
                others_take.append(task_id(it["task"]))
                continue
            if attempt(stage, it):
                progressed = progressed_once = True
                break
        if health.broken() or NODE["reload"]:
            break
        if progressed or STOP["flag"]:
            last_wait, passes, after_wait = None, 0, False
            attempted -= again       # time has passed: the node that held them may be gone, and they come first
            again.clear()
            continue
        if full:
            nap(storage.SECONDS)
            attempted -= again
            again.clear()
            full.clear()
            continue
        if schedule.deferred:
            say(f"allocation too short for {len(schedule.deferred)} task(s); left available to other nodes")
            break
        why = wait_reason(seen)
        if why is None and others_take:
            why = (f"{len(others_take)} task(s) failed on this node and are left to another live node until this one "
                   f"has finished a task: {', '.join(others_take[:3])}")
        if why is None and passes < MAX_FAILURES and any(it["state"] == "ready" for it in seen):
            passes += 1          # a task that failed once gets its second try now (bounded: no endless loop)
            attempted.clear()
            continue
        if why is None and not others_working() and not any(it["state"] == "ready" for it in seen):
            granted = auto_retry(seen) if health.may_restart_stopped() else []
            if not granted and not health.may_restart_stopped() and healthy_nodes() and restarts_left(seen):
                why = "tasks failed in a row on this node: the restart of stopped tasks is left to another live node"
            if granted:
                say(f"nothing else is left; {len(granted)} stopped task(s) restart from their checkpoints "
                    f"(automatic restart, at most {AUTO_RETRIES} per task): {', '.join(granted[:6])}")
                attempted.clear()
                passes = 0
                continue
        if why is None:
            break
        if why != last_wait:
            say(f"waiting (checks again every {int(WAIT_SECONDS)} s): {why}")
            last_wait = why
        beat(state="waiting", doing=why)
        nap(WAIT_SECONDS)
        after_wait = True
        attempted.clear()   # busy or failed-once tasks may be ready again
    if health.fault:
        record_stage_failure("node", f"{GPU_FAULT}: {health.fault}")
        say(f"NODE STOPPED: {health.fault}. This worker takes no more work; use another node")
    elif health.broken() and not STOP["flag"]:
        text = (f"{len(health.failed)} different tasks failed in a row on {socket.gethostname()}, nothing finished in "
                f"between: this node takes no more work (broken GPU or environment?). Tasks: {', '.join(health.failed)}")
        record_stage_failure("node", text)
        say(f"NODE STOPPED: {text}")
        say("check this node's GPUs, or start on another node; the same command here tries again")
    return failed


# ------------------------------------------------------------------ status
def status():
    from .status_view import render
    return render(plan, task_id)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    word = argv[0] if argv else "all"
    if word in ("-h", "--help", "help"):
        from . import stages  # noqa: F401 - restart() tests with this word whether the new files can be loaded
        print(__doc__)
        return 0
    if word == "status":
        from .status_view import main as status_main
        return status_main(plan, task_id, argv[1:])
    if word == "retry-failed":
        retry_failed()
        return 0
    if word not in ("all", "x23_x24", *env.STAGES):
        print(f"unknown stage {word!r}; use one of: status {' '.join(env.STAGES)} retry-failed", file=sys.stderr)
        return 2
    for name in STOP_SIGNALS:  # SIGTERM, SIGINT, SIGHUP (pod end, closed terminal): resumable stop, exit 75
        signal.signal(getattr(signal, name), _on_signal)
    stages = (list(env.STAGES) if word == "all" else
              [*env.X23_X24_STAGES, "collect"] if word == "x23_x24" else [word])  # x23_x24: X23-X24 stages first, then collect
    if set(stages) - {"freeze-tau", "collect"}:
        if not node.take():
            print(f"[v9] a worker already runs on this node: {node.holder()}; nothing was started", flush=True)
            return node.BUSY
        CODE["source"] = source.Source()
        os.environ[source.ENV] = CODE["source"].sha
    code = 1
    try:
        if os.environ.pop("V9_DETACHED", None) == "1":
            say.path, say.log_only = Path(os.environ.pop("V9_WORKER_LOG", None) or log_path()), True
            node.log_only(say.path)
            node.mark(log=str(say.path), word=word)
        NODE["reload"] = False
        BEAT["beat"] = Beat()
        BEAT["beat"].start()
        try:
            code = _main_work(word, stages)
        finally:
            BEAT["beat"].close()
            BEAT["beat"] = None
        if NODE["reload"] and not STOP["flag"]:
            code = restart(word)
        return code
    finally:
        CODE.pop("source", None)
        node.mark(exit=code)
        node.release()


SETTLE_SECONDS = float(os.environ.get("V9_SETTLE_SECONDS", "20"))


def restart(word):
    """The checkout has other files now: this worker goes on as the same process, with the same log and screen, from the
    new files, once they no longer change and can be loaded. Returns only when it was asked to stop."""
    if not say.log_only:
        say("the files of this checkout changed (git pull): give the same command again")
        return RESUMABLE
    say("the files of this checkout changed (git pull): the worker starts again from the new files before the next task")
    py, told = os.environ.get("V9_PYTHON") or sys.executable, None
    cmd = [py, "-m", "v9lib.orchestrate"]
    while not STOP["flag"]:
        try:
            src = source.Source()
            nap(SETTLE_SECONDS)
            if src.changed() or STOP["flag"]:
                continue
            test = subprocess.run([*cmd, "--help"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, text=True, errors="replace", timeout=900)
            why = None if test.returncode == 0 else (test.stderr.strip().splitlines() or [f"exit code {test.returncode}"])[-1]
        except (OSError, subprocess.SubprocessError) as exc:
            why = f"{type(exc).__name__}: {exc}"
        if why is None:
            os.environ.update(V9_DETACHED="1", V9_WORKER_LOG=str(say.path))
            left = operations.ops.remaining_seconds()
            if left is not None:             # the allocation goes on; the new files must not count it from the start again
                os.environ["H100_DEADLINE_EPOCH"] = str(time.time() + left)
            node.release()
            os.execvp(py, [*cmd, word])
        if why != told:
            told = why
            say(f"the new files cannot be loaded ({why[:300]}); waiting for the next change of the checkout")
        nap(storage.SECONDS)
    return RESUMABLE


def _main_work(word, stages):
    say(f"worker start host={socket.gethostname()} stages={','.join(stages)} v8_root={env.v8_root()} "
        f"v9_root={env.v9_root()} code_root={env.code_root()}")
    if word in ("freeze-tau", "collect"):
        ok = run_freeze_tau() if word == "freeze-tau" else run_collect()
        return RESUMABLE if STOP["flag"] else (0 if ok else 3)
    NODE.update(fault=None, env=None)
    NO_TORCH.clear()
    NO_PYTHON.clear()
    fault = node_unusable(stages)
    if STOP["flag"]:
        say("stopped by signal before a task was started")
        return RESUMABLE
    if fault:
        here = socket.gethostname()
        if not local_workers():
            record_stage_failure("node", f"{GPU_FAULT}: {fault}")
        say(f"NODE BROKEN: {fault}. A task needs all its GPUs together, so no task was started on {here}. Use another node")
        return gpu_check.NODE_FAULT_EXIT
    if NODE["env"]:
        say(f"CANNOT START: no Python on this node can run a task: {NODE['env']}. No task was started and nothing was counted")
        return 2
    for cohort, why in NO_PYTHON.items():
        say(f"no task of {cohort} is started on this node: {why}")
    failed = work(stages)
    if NODE["reload"]:
        return RESUMABLE
    collected = True
    if "collect" in stages and not STOP["flag"]:
        try:
            collected = run_collect()
        except Exception as exc:  # noqa: BLE001
            record_stage_failure("collect", f"{type(exc).__name__}: {exc}")
            failed.append("collect")
            say(f"collect FAILED: {type(exc).__name__}: {exc}")
    if STOP["flag"]:
        say("stopped by signal; running tasks resume from their latest.pt on the next start")
        return 75
    say("nothing more is ready on this node" + (f"; failures this run: {sorted(set(failed))}" if failed else ""))
    say("status:")
    items, errors = status()
    if STOP["flag"]:
        return RESUMABLE
    # No work on this host does not imply that the requested stages finished.
    # A previous results.json can still exist when this collection was blocked.
    left = {i["stage"] for i in items if i["stage"] in stages and i["state"] != "done"}
    unplanned = {stage for stage, _ in errors if stage in stages}
    if not collected:
        left.add("collect")
    if left or unplanned:
        say(f"INCOMPLETE: unfinished stages: {', '.join(sorted(left)) or '-'}; "
            f"planning errors: {', '.join(sorted(unplanned)) or '-'} (see status --full)")
    if NODE["fault"]:
        say(f"NODE STOPPED: {NODE['fault']}. Use another node")
        return gpu_check.NODE_FAULT_EXIT
    if failed or unplanned:
        return 1
    return 3 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
