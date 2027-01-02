"""`sh v9/run.sh status`: one screen that says what V9 is doing, what is stuck and what to do.

Read-only (the V9 locator copy written by the planners on first use aside). Sections:
common top (scripts/status_box.py: title, LEFT/RUNNING/DONE/FAILED/WAITING box, stage table) -> this node -> tau -> totals -> running now -> FAILED (needs you) ->
per stage and cohort done/total with the waiting reasons -> what a free node takes next -> result files.
Nodes and "running" come from the heartbeat each worker rewrites every minute (.state/workers/, what it does
now: working on a task, waiting and why, choosing); workers of older code without a heartbeat are read from their
worker log and the .state/running record, and a log silent for STALE_SECONDS is never counted as running.
Time left comes from the wall time of finished V9 tasks (.state/done-times/), never from a guess.
Every count on the screen is read back by check_screen(); a disagreement prints a red line.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from . import env, eval_resume
from .common import read_record

KST = timezone(timedelta(hours=9))
STALE_SECONDS = 1800
GONE_SECONDS = 3 * 3600   # a running record silent this long is a node that is gone (job killed), not a hung task
BEAT_LIVE_SECONDS = 300
STATES = ("done", "running", "ready", "retrying", "blocked", "failed")   # V8: retrying = restarts by itself, failed = needs you
COLOR = False   # set by main() only when stdout is a terminal (never in logs, pipes or tests)
STYLE = {"done": "34", "ok": "32", "run": "1;32", "bad": "1;31", "warn": "33", "dim": "2", "head": "1", "info": "36"}


def paint(text, style):
    """V8 status colours."""
    return f"\033[{STYLE[style]}m{text}\033[0m" if COLOR and style and str(text).strip() else text


def kst(t):
    return datetime.fromtimestamp(t, KST).strftime("%m-%d %H:%M")


def now_text(at=None):
    return datetime.fromtimestamp(time.time() if at is None else at, KST).strftime("%m-%d %H:%M KST")


def span(seconds):
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def code_commit():
    try:
        out = subprocess.run(["git", "-C", str(env.REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


UNREADABLE = {}      # {path: why} of the records of this screen; listed under needs attention


def record(path):
    """One status record, {} when it is gone, damaged or not a record (then named on the screen)."""
    try:
        return read_record(path)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        UNREADABLE[str(path)] = f"{type(exc).__name__}: {exc}"
        return {}


def number(rec, key, path):
    """A number of a record, None when it is missing or no number."""
    try:
        return float(rec[key])
    except KeyError:
        return None
    except (TypeError, ValueError):
        UNREADABLE[str(path)] = f"{key} is {rec[key]!r}, not a number"
        return None


def running_dir():
    return env.v9_root() / ".state" / "running"


def starts_dir():
    return env.v9_root() / ".state" / "starts"


RESTART_NOTICE = 3   # a task started at least this often without finishing is listed under needs attention


def starts(tid):
    """Start records of a task (orchestrate.record_start), oldest first."""
    rows = []
    try:
        for line in (starts_dir() / f"{tid}.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except ValueError:
                continue
    except OSError:
        pass
    return [r for r in rows if isinstance(r, dict) and isinstance(r.get("at"), (int, float))]


def train_saved(cohort_root, task, since):
    """(last saved update or None, True when an update was saved at or after `since`) of a training run, from the
    per-update records of its attempts (runs/<run id>/attempts/<attempt>/updates.jsonl, one line per update)."""
    # An updates line precedes checkpoint publication. Only a committed
    # checkpoint represents durable progress for protected training.
    if task.get("run_id"):
        index = cohort_root / "runs" / task["run_id"] / "resume-v9" / "checkpoints.json"
        if index.exists():
            try:
                rec = json.loads(index.read_text())
                if rec["run_id"] != task["run_id"] or task.get("config_hash", rec["config_hash"]) != rec["config_hash"]:
                    return None, False
                row = rec["entries"][0]
                path = index.parent / (row["sha256"] + ".pt")
                return (int(row["step"]), path.stat().st_mtime >= since) if path.is_file() else (None, False)
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                return None, False
    last, moved = None, False
    try:
        files = list((cohort_root / "runs" / task["run_id"] / "attempts").glob("*/updates.jsonl"))
    except (OSError, KeyError, TypeError):
        return None, False
    for path in files:
        try:
            ups = [json.loads(line).get("completed_updates") for line in path.read_text().splitlines() if line.strip()]
            when = path.stat().st_mtime
        except (OSError, ValueError, AttributeError):
            continue
        ups = [u for u in ups if isinstance(u, int)]
        if ups:
            last = max(ups) if last is None else max(last, *ups)
            moved = moved or when >= since
    return last, moved


def restarted(tasks):
    """(task, node, kind, text) for unfinished tasks started RESTART_NOTICE times or more."""
    out = []
    for i in tasks:
        if i["state"] in ("done", "failed") or not i.get("tid"):
            continue
        rows = starts(i["tid"])
        if len(rows) < RESTART_NOTICE:
            continue
        last = rows[-1]
        hours = (last["at"] - rows[0]["at"]) / 3600
        task = i.get("task") or {}
        n, total = eval_resume.saved(env.v9_root() / i["cohort"], task) if task.get("kind") in ("evaluate", "bench") \
            else (0, None)
        if n:      # started often because nodes stop, but each start adds questions: not stuck
            share = f" of {total} ({100 * n // total}%)" if total else ""
            out.append((task_name(i), last.get("host"), "continues",
                        f"{n}{share} questions saved; started {len(rows)} times in {hours:.0f} h, every start goes on "
                        f"from the saved questions"))
            continue
        if str(task.get("kind")).startswith("v11_"):
            from v11lib.measure import saved as measured
            n, total = measured(env.v9_root() / i["cohort"], task)
            if n:
                unit = "steps (including final matrices)" if task["kind"] == "v11_grams" else "prompts"
                out.append((task_name(i), last.get("host"), "continues",
                            f"{n} of {total} {unit} saved; started {len(rows)} times in {hours:.0f} h, every start goes on "
                            f"from the saved prompts"))
                continue
        if task.get("kind") == "train":   # a long training is started often because nodes stop: stuck only when
            # the last RESTART_NOTICE starts saved no update
            upd, moved = train_saved(env.v9_root() / i["cohort"], task, rows[-RESTART_NOTICE]["at"])
            of = f" of {task['horizon']}" if task.get("horizon") else ""
            if moved:
                out.append((task_name(i), last.get("host"), "continues",
                            f"update {upd}{of} saved; started {len(rows)} times in {hours:.0f} h, every start goes "
                            f"on from the saved update"))
                continue
            out.append((task_name(i), last.get("host"), "never finishes",
                        f"started {len(rows)} times in {hours:.0f} h and the last {RESTART_NOTICE} starts saved no "
                        f"update (saved update: {'none' if upd is None else str(upd) + of})"))
            continue
        out.append((task_name(i), last.get("host"), "never finishes",
                    f"started {len(rows)} times in {hours:.0f} h without finishing: nodes stop before it ends "
                    f"(a training continues from its last saved update, an evaluation from its saved questions)"))
    return out


LOG_NAME = re.compile(r"worker-(?P<host>.+)-(?P<stamp>\d{8}T\d{6})-(?P<pid>\d+)\.log$")
TASK_LINE = re.compile(r"^\[v9\] (?P<at>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) (?P<host>\S+) stage=(?P<stage>\S+) "
                       r"cohort=(?P<cohort>\S+) task=(?P<task>\S+)\s*$")
# Worker lines that mean its current task is over (V9 workers of every version print these).
TASK_OVER = ("busy on another node", " FAILED rc=", "nothing more is ready", "stopped by signal", "[v9] collect:",
             "[v9] freeze-tau:", "planning FAILED")


def _tail_lines(path, limit=4 << 20):
    """Lines of the last `limit` bytes of a file (worker logs carry the child's whole output)."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - limit))
        return fh.read().decode(errors="replace").splitlines()


def worker_logs():
    """Every worker log under $V9/logs written within STALE_SECONDS: host, pid, current task (or None)."""
    d = env.v9_root() / "logs"
    rows = []
    for p in sorted(d.glob("worker-*.log")) if d.is_dir() else []:
        m = LOG_NAME.match(p.name)
        try:
            quiet = time.time() - p.stat().st_mtime
        except OSError:
            continue
        if not m or quiet >= STALE_SECONDS:
            continue
        current, ended = None, False
        try:
            lines = _tail_lines(p)
        except OSError:
            continue
        for line in lines:
            t = TASK_LINE.match(line.strip())
            if t:
                current, ended = t.groupdict(), False
            elif line.startswith("[v9] worker start"):
                current, ended = None, False
            elif line.startswith("[v9] ") and ("nothing more is ready" in line or "stopped by signal" in line):
                current, ended = None, True   # this worker exited
            elif current is not None and line.startswith("[v9] ") and any(x in line for x in TASK_OVER):
                current = None
        if ended:
            continue
        rec = dict(host=m["host"], pid=int(m["pid"]), log=str(p), quiet=quiet, live=True, task=current)
        if current is not None:
            try:
                rec["started_at"] = time.mktime(time.strptime(current["at"], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                rec["started_at"] = p.stat().st_mtime
            rec.update(task_id=current["task"], stage=current["stage"], cohort=current["cohort"])
        rows.append(rec)
    return rows


def heartbeats(now=None):
    """Live V9 worker heartbeats (.state/workers/<host>-<pid>.json younger than BEAT_LIVE_SECONDS)."""
    now = time.time() if now is None else now
    d = env.v9_root() / ".state" / "workers"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        r = record(p)
        age = now - (number(r, "at", p) or 0)
        if age < BEAT_LIVE_SECONDS:
            for k in ("task_started", "pid"):
                if r.get(k) is not None and number(r, k, p) is None:
                    r.pop(k)
            r["host"] = str(r.get("host") or "?")
            r.update(beat_age=age, live=True)
            out.append(r)
    return out


def workers():
    """One row per live worker: heartbeat if it writes one, else its worker log (older V9 code)."""
    rows = {}
    for b in heartbeats():
        log = b.get("log") or ""
        try:
            quiet = time.time() - Path(log).stat().st_mtime if log else b["beat_age"]
        except OSError:
            quiet = b["beat_age"]
        rec = dict(host=b.get("host"), pid=b.get("pid"), log=log, quiet=quiet, live=True, beat=b["beat_age"],
                   state=b.get("state"), doing=b.get("doing"), task=None)
        if b.get("state") == "working" and b.get("task_id"):
            rec.update(task_id=b["task_id"], stage=b.get("stage"), cohort=b.get("cohort"), key=b.get("key"),
                       started_at=float(b.get("task_started") or b.get("at")), task=True, progress_from=b.get("progress_from"))
        rows[(rec["host"], rec["pid"])] = rec
    for w in worker_logs():
        if (w["host"], w["pid"]) in rows:
            continue
        w.update(beat=None, state="working" if w.get("task_id") else "idle",
                 doing=None if w.get("task_id") else "no heartbeat (older V9 code): choosing the next task or finishing")
        rows[(w["host"], w["pid"])] = w
    return list(rows.values())


def running_records():
    """task id -> record of the worker running it, with 'live'.

    Main source: the worker logs (every V9 version writes a `stage=… cohort=… task=…` line when it starts a task
    and streams the child's output into the same log), so nodes started before the running records existed are
    seen too. The .state/running records (written since 66d20b7) add tasks whose log is not readable here."""
    out = {}
    for rec in workers():
        if rec.get("task_id"):
            out[rec["task_id"]] = rec
    d = running_dir()
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        r = record(p)
        if not r:
            continue
        r["host"] = str(r.get("host") or "?")
        started = number(r, "started_at", p)
        if started is None:
            r.pop("started_at", None)
        tid = r.get("task_id") or p.stem
        if tid in out:
            continue
        log = Path(r.get("log") or "")
        try:
            quiet = time.time() - log.stat().st_mtime
        except OSError:
            quiet = time.time() - (started or 0)
        live = quiet < STALE_SECONDS
        if r.get("host") == socket.gethostname() and r.get("pid"):
            try:
                os.kill(int(r["pid"]), 0)
                live = True
            except PermissionError:
                live = True
            except (OSError, ValueError, TypeError):
                live = False
        r.update(quiet=quiet, live=live)
        out[tid] = r
    return out


def gpu_rows():
    """This node's GPU utilisation in % (V8 status: `GPU 98% 97% 0% 0%`); [] when nvidia-smi is not there."""
    from .gpu_check import _kill
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        try:
            text = p.communicate(timeout=8)[0]
        except subprocess.TimeoutExpired:
            _kill(p)        # bounded: with a lost GPU nvidia-smi can hang in the driver, where SIGKILL does not end it
            return []
        return [int(float(r)) for r in text.split() if r.strip()] if p.returncode == 0 else []
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def gpu_text(gpus=None):
    gpus = gpu_rows() if gpus is None else gpus
    return "GPU " + (" ".join(f"{u}%" for u in gpus) if gpus else "unknown")


def last_output(log, width=110):
    """The last non-empty line of a worker log (progress text from the child), shortened."""
    try:
        with open(log, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 16384))
            lines = [ln.strip() for ln in fh.read().decode(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    text = lines[-1] if lines else ""
    return text if len(text) <= width else text[:width - 1] + "…"


def collect_items(plan, task_id):
    """All planner items, with ready items that a live worker holds marked 'running'. Planning errors kept.

    One task planned by several items of a stage (X27/X24 curves: a staged arm's updates up to tau are the
    same snapshot evaluation as its source arm's) is counted once: the later items get alias=True, are left
    out of every count and are drawn only in the seed x arm grid."""
    running = running_records()
    items, errors = [], []
    for stage in env.STAGES:
        try:
            got = plan(stage)
        except Exception as exc:  # noqa: BLE001 - one stage must not hide the others
            errors.append((stage, f"{type(exc).__name__}: {exc}"))
            continue
        seen = set()
        for it in got:
            tid = task_id(it["task"]) if it.get("task") else None
            rec = running.get(tid) if tid else None
            it = dict(it, tid=tid)
            if tid is not None:
                if tid in seen:
                    it["alias"] = True
                seen.add(tid)
            if rec is not None and it["state"] != "done" and rec["live"]:
                it = dict(it, state="running", run=rec)
            elif rec is not None and it["state"] != "done" and rec.get("quiet", 0) < GONE_SECONDS:
                it = dict(it, stale=rec)   # older records: node gone; a free node takes the task, nothing to show
            items.append(it)
    return items, errors, running


def stage_failures(limit=3):
    p = env.v9_root() / ".state" / "stage-failures.jsonl"
    try:
        rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        UNREADABLE[str(p)] = f"{type(exc).__name__}: {exc}"
        return []
    return [r for r in rows if isinstance(r, dict)][-limit:]


def stopped_nodes(now=None):
    """(what, host, kind, text) for nodes whose worker ended in the last 24 h because its tasks failed in a row
    (orchestrate.NodeHealth) or its GPU check failed; a node with a live worker again is not listed."""
    from datetime import datetime
    now = time.time() if now is None else now
    live = {b.get("host") for b in heartbeats(now)}
    last = {r.get("host"): r for r in stage_failures(limit=0) if r.get("stage") == "node"}
    out = []
    for host, r in last.items():
        try:
            age = now - datetime.fromisoformat(str(r["at"])).timestamp()
        except (KeyError, ValueError):
            continue
        if host not in live and age < 86400:
            error = str(r.get("error"))
            why = (error[:200] if error.startswith("GPU fault") else
                   f"{orchestrate_limit()} tasks failed in a row, check its GPUs")
            out.append(("node", host, "NODE STOPPED", f"{span(age)} ago: {why}"))
    return out


def orchestrate_limit():
    from .orchestrate import BROKEN_AFTER
    return BROKEN_AFTER


STAGE_TITLES = {
    "freeze-tau": "tau",
    "x1": "X1 Staged vs SR vs Alignment at 275",
    "x2": "X2 equal budget",
    "x5": "X5 measurements",
    "x3": "X3 horizon 400",
    "x4": "X4 fresh seeds 10-14",
    "x8": "X8 refresh-frequency control (hold arms)",
    "x9": "X9 online SR baseline",
    "x10": "X10 budget sensitivity of the tau rule",
    "x11": "X11 dynamic-sampling baseline",
    "x19": "X19 held-out reward curves every 25 updates",
    "x20": "X20 update-275 states re-scored with 32 responses",
    "x21": "X21 Random-hold then SR (repeated-batch control)",
    "x13": "X13 Random then SR (warm-up control)",
    "x14": "X14 SR then Alignment (order reversed)",
    "x15": "X15 16 prompts per update",
    "x16": "X16 Staged with the SR cache rebuilt at the switch",
    "x17": "X17 drift measurement, seeds 6-9",
    "x12": "X12 public benchmarks",
    "x23": "X23 fresh seeds 10-14 (OLMo MBPP, Qwen MBPP, Qwen MATH)",
    "x24": "X24 learning-rate intervention (OLMo MATH)",
    "x25": "X25 MATH benchmark outside the training pool",
    "x26": "X26 equal compute: Staged continued to B, cache inside B",
    "x27": "X27 phase controls from the initial model (OLMo MATH)",
    "x28": "X28 DAPO with reused rollouts and MoPPS (OLMo MATH)",
    "e1": "E1 V10 statistic on saved states (scoring only)",
    "e2": "E2 V10 seq, seeds 5-9, eight cohorts",
    "e3": "E3 V10 seq, fresh seeds 10-14",
    "e5": "E5 V10 seq with one cache rebuild",
    "e4": "E4 V10 two-way arm (gated)",
    "f1": "F1 Fixed-50, Two-neg, T3 and N3 on the confirmation sets",
    "f2": "F2 split and resolution of D (scoring only)",
    "f3": "F3 one- and 25-update branches from saved states",
    "f4": "F4 D and success rates after the switch (scoring only)",
    "f5": "F5 return, cache refresh, other cached destination",
    "f6": "F6 budget-aware rule",
    "f7": "F7 equal GPU time, up to 400 updates",
    "f8": "F8 25-update hold and rescoring interval",
    "f9": "F9 start at the initial model, low-cost baselines",
    "f10": "F10 external benchmarks for seq",
    "f11": "F11 MATH-500 as the test set, new pool",
    "f12": "F12 RLOO instead of GRPO",
    "f13": "F13 changed prompt mix",
    "f14": "F14 fresh seeds 15-19",
    "f15": "F15 update 525, checks going on (OLMo)",
    "f16": "F16 main rule at other learning rates (OLMo MATH)",
    "f17": "F17 rates that follow the training rewards (OLMo)",
    "f18": "F18 Alignment with changing prompts (OLMo)",
    "f19": "F19 knights-and-knaves puzzles (OLMo)",
    "collect": "result files",
}
COHORT_NAMES = {"olmo_math": "OLMo MATH", "olmo_mbpp": "OLMo MBPP", "qwen_math": "Qwen MATH",
                "qwen_mbpp": "Qwen MBPP", "llama_math": "Llama MATH", "llama_mbpp": "Llama MBPP", "gemma_math": "Gemma MATH",
                "gemma_mbpp": "Gemma MBPP", "all": "all"}
CELL = {"done": "✓", "running": "▶", "ready": "ready", "retrying": "retry", "blocked": "wait", "failed": "FAIL"}
WIDTH = 118


def wrap(text, first, rest, out):
    """V8 status wrapping: lines up to WIDTH, continuation indented."""
    words, line = str(text).split(" "), first
    for w in words:
        if len(line) + len(w) + 1 > WIDTH and line.strip():
            out(line.rstrip());line = rest
        line += w + " "
    if line.strip():
        out(line.rstrip())


def cname(cohort):
    return COHORT_NAMES.get(cohort, cohort)


def split_key(key):
    """'s5.on.train' -> ('s5', 'on', 'train'); 's5.switch050@B' -> ('s5', 'switch050@B', ''); 'all' -> ('', 'all', '')."""
    parts = str(key).split(".")
    seed = parts[0] if parts and parts[0][:1] == "s" and parts[0][1:].isdigit() else ""
    rest = parts[1:] if seed else parts
    tail = rest[-1] if len(rest) > 1 and rest[-1] in ("train", "eval", "prefix") else ""
    if tail:
        rest = rest[:-1]
    return seed, ".".join(rest) or (tail or "-"), tail


def task_name(i):
    return f"{cname(i['cohort'])} {i['key']}"


PROGRESS = re.compile(r"(question|update|step|prompt|batch)\D{0,4}?(\d+)\s*(?:/|of)\s*(\d+)", re.I)


def progress(rec):
    """'update 120 of 275 · ~3h10m left' from the newest progress line in the worker log (V8 status wording). The time
    left is the pace since this start (`progress_from` of the heartbeat: the first number it printed): a continued task
    starts at its saved number, and counting from 0 said '~0m left' while hours remained. Unknown until it has moved."""
    try:
        lines = _tail_lines(rec.get("log", ""), 262144)
    except OSError:
        return ""
    for line in reversed(lines):
        found = PROGRESS.findall(line)
        if found:
            word, n, m = found[-1][0].lower(), int(found[-1][1]), int(found[-1][2])
            if not 0 < n <= m:
                continue
            text = f"{word} {n} of {m}"
            done, since = progress_start(rec, lines, word, m)
            if done is not None and done < n < m and time.time() - since > 60:
                text += f" · ~{span((time.time() - since) * (m - n) / (n - done))} left"
            return text
    return ""


def progress_start(rec, lines, word, m):
    """(number, when) at which the running task began to count up to m, (None, None) when it is not known."""
    try:
        done, since = rec["progress_from"][f"{word}/{m}"]
        return int(done), float(since)
    except (KeyError, TypeError, ValueError):
        pass
    # a worker of older code: the lines after the start of this task, when the part of the log read here holds it
    at = next((k for k in range(len(lines) - 1, -1, -1) if TASK_LINE.match(lines[k].strip())), None)
    if at is None or not rec.get("started_at"):
        return None, None
    nums = [int(f[1]) for ln in lines[at:] for f in PROGRESS.findall(ln) if f[0].lower() == word and int(f[2]) == m]
    return (nums[0], rec["started_at"]) if nums else (None, None)


def done_times():
    """Finished-task wall times: (stage, cohort) -> [seconds], from .state/done-times/ (written since this version)."""
    d = env.v9_root() / ".state" / "done-times"
    out = {}
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        r = record(p)
        if number(r, "seconds", p) is not None and isinstance(r.get("stage"), str):
            out.setdefault((r["stage"], str(r.get("cohort"))), []).append(float(r["seconds"]))
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def left_seconds(i):
    """Seconds left of a running task from its newest 'update n/m' style line, or None."""
    m = re.search(r"~(\d+)h(\d\d)m left|~(\d+)m left", progress(i["run"]))
    if not m:
        return None
    return (int(m.group(1)) * 60 + int(m.group(2))) * 60 if m.group(1) else int(m.group(3)) * 60


def stage_eta(its, times, nodes):
    """(low, high seconds, reason) for the unfinished tasks of one stage, or (None, None, why unknown).

    Measured: the median wall time of finished V9 tasks of the same stage and cohort (else the same stage).
    low = running tasks' own estimate + the rest spread over `nodes` working nodes; high = the rest on one node."""
    rest = [i for i in its if i["state"] in ("ready", "retrying", "blocked", "failed")]
    run = [i for i in its if i["state"] == "running"]
    if not rest and not run:
        return 0.0, 0.0, "finished"
    if not run and not any(i["state"] == "ready" for i in rest):
        v8 = sum(1 for i in rest if "V8" in (i.get("reason") or ""))
        failed = sum(1 for i in rest if i["state"] == "failed")
        again = sum(1 for i in rest if i["state"] == "retrying")
        parts = ([f"{v8} wait for V8 results"] if v8 else []) + \
                ([f"{len(rest) - v8 - failed - again} wait for an earlier step"] if len(rest) - v8 - failed - again else []) + \
                ([f"{again} restart by themselves"] if again else []) + ([f"{failed} stopped, need you"] if failed else [])
        return None, None, "no task of this stage can start now (" + ", ".join(parts) + ")"
    work, unknown = 0.0, []
    stage_all = [x for (st, _), v in times.items() if st == (its[0]["stage"] if its else "") for x in v]
    for i in rest:
        per = median(times.get((i["stage"], i["cohort"]), [])) or median(stage_all)
        if per is None:
            unknown.append(i)
        else:
            work += per
    run_left = [left_seconds(i) for i in run]
    if unknown or any(x is None for x in run_left) and not times:
        n = len(unknown) or len(run)
        return None, None, f"no finished V9 task of this stage measured yet ({n} task(s) without a time)"
    run_left = [x if x is not None else (median(stage_all) or 0) * 0.5 for x in run_left]
    head = max(run_left) if run_left else 0.0
    k = max(1, nodes)
    return head + work / k, head + work, f"{len(rest)} more task(s) at a measured median"


def quantile(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo = int(k)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo)


def kind_of(i):
    task = i.get("task") or {}
    return str(task.get("kind") or split_key(i.get("key", ""))[2] or "-")


def task_times():
    """[(stage, cohort, kind, seconds, end)] of finished tasks (.state/done-times/). A training run and an evaluation
    of one stage differ by hours, so they are never put into one median."""
    d = env.v9_root() / ".state" / "done-times"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        r = record(p)
        sec = number(r, "seconds", p)
        if sec and sec > 0:
            out.append((r.get("stage"), str(r.get("cohort")), str(r.get("kind") or "-"), sec, number(r, "at", p)))
    return out


def task_seconds(i, times):
    """(median, slowest quarter, borrowed) wall seconds of finished tasks like this one: same stage, cohort and kind,
    then same stage and kind, then (borrowed) same cohort and kind of another stage, then same kind. None: no such task."""
    s, c, k = i["stage"], str(i["cohort"]), kind_of(i)
    for n, same in enumerate((lambda t: t[:3] == (s, c, k), lambda t: (t[0], t[2]) == (s, k),
                              lambda t: t[1:3] == (c, k), lambda t: t[2] == k)):
        got = [t[3] for t in times if same(t)]
        if got:
            return median(got), quantile(got, .75), n >= 2
    return None


def finish_at(tasks, seconds_of, nodes):
    """(low, high seconds, tasks without a measured time) until every task that has a measured time is done on `nodes`
    nodes, one task per node. low: median times; high: the slowest quarter, plus the longest task ending last."""
    lows, highs, unmeasured = [], [], 0
    for i in tasks:
        if i["state"] == "done":
            continue
        per, own = seconds_of(i), left_seconds(i) if i["state"] == "running" else None
        if own is not None:
            lows.append(own); highs.append(own * (per[1] / per[0] if per and per[0] else 1))
        elif per is None:
            unmeasured += 1
        else:
            k = .5 if i["state"] == "running" else 1
            lows.append(per[0] * k); highs.append(per[1])
    if not lows or nodes < 1:
        return (None, None, unmeasured) if unmeasured or nodes < 1 else (0., 0., 0)
    k = min(nodes, len(lows))
    lo = max(sum(lows) / k, max(lows))
    return lo, max(lo, (sum(highs) - max(highs)) / k + max(highs)), unmeasured


def forecast(tasks, top, now, working, idle, silent, planning_error=False):
    """The ANSWER lines of the common screen: progress, nodes, finish, recent speed, and what 1/2/4/8 nodes would do.
    The box line shows the same finish (top is updated)."""
    c = top["box"]
    box, times, cache = _box(), task_times(), {}

    def seconds_of(i):   # many tasks share stage, cohort and kind
        key = (i["stage"], i["cohort"], kind_of(i))
        if key not in cache:
            cache[key] = task_seconds(i, times)
        return cache[key]
    todo = [i for i in tasks if i["state"] != "done"]
    on = len(set(working) | set(idle) - set(silent))
    per_node = int(os.environ.get("V9_NPROC", "4") or 4)
    left = [seconds_of(i) for i in todo]
    whole = bool(todo) and all(left)
    work = sum(x[0] * (.5 if i["state"] == "running" else 1) for i, x in zip(todo, left) if x)
    past = [seconds_of(i) for i in tasks if i["state"] == "done"]
    done = sum(x[0] for x in past if x) if whole and all(past) else None
    lo, hi, unmeasured = finish_at(tasks, seconds_of, on)
    note = "planning error, part of the tasks is unknown" if planning_error else \
        f"{unmeasured} tasks have no measured time yet" if unmeasured else ""
    exact = not note
    borrowed = sum(bool(x and x[2]) for x in left)
    if exact and borrowed:
        note = f"{borrowed} tasks use the time of the same kind of task in another stage"
    if todo and all(i["state"] in ("blocked", "failed") for i in todo) and not any(i.get("stale") for i in todo):
        exact, lo, note = False, None, "nothing can start now (why: status --full)"
    if exact and on and lo is not None and todo:
        top.update(lo=lo, hi=hi)
    return box.answer_lines(
        c, now, work_done=done, work_left=work if whole else None, hours=work * per_node / 3600 if whole else None,
        lo=lo if exact else None, hi=hi if exact else None, least=None if exact else lo,
        working=working, idle=idle, silent=silent, gpus=on * per_node, gpus_per_node=per_node,
        recent=box.pace([(t[4], t[3]) for t in times], work, now) if whole else None,
        plans=[(n, finish_at(tasks, seconds_of, n)[1]) for n in box.PLAN_NODES] if todo and (exact or lo is not None) else (),
        note=note, color=COLOR,
        start="bash scripts/run.sh on every 4xH100 node" if top.get("start", START) == START else top["start"])


def eta_text(lo, hi, now):
    a, b = span(lo), span(hi)
    short = "about " + a + ("" if a == b else "–" + b)
    when = kst(now + lo) if a == b else f"{kst(now + lo)} – {kst(now + hi)[6:] if kst(now + lo)[:5] == kst(now + hi)[:5] else kst(now + hi)}"
    return short, f"{short} left, done around {when} KST"


def check_screen(by_stage, tasks, working_rows, counted):
    """Counts on the screen read back against the items: a disagreement is printed, nothing is changed."""
    broken = []
    for s, (shown_total, shown_by_state) in counted.items():
        its = by_stage.get(s, [])
        if shown_total != len(its):
            broken.append(f"{s}: total {shown_total} on screen, {len(its)} tasks")
        for st, n in shown_by_state.items():
            real = sum(1 for i in its if i["state"] == st)
            if n != real:
                broken.append(f"{s}: {st} {n} on screen, {real} tasks")
    run = {i["run"].get("task_id") or i.get("key") for i in tasks if i["state"] == "running"}
    on_nodes = {w.get("task_id") for w in working_rows if w.get("task_id")}
    if not run <= on_nodes:
        broken.append(f"running tasks without a working node: {', '.join(sorted(map(str, run - on_nodes))[:4])}")
    return broken


def last_done_at():
    """KST epoch of the newest finished V9 task (.state/done-times/), or None."""
    d = env.v9_root() / ".state" / "done-times"
    at = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        when = number(record(p), "at", p)
        if when is not None:
            at.append(when)
    return max(at) if at else None


def n_work_nodes(working_rows):
    return len({(w["host"], w["pid"]) for w in working_rows})


def _box():
    import sys
    path = str(env.REPO / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)
    import status_box
    return status_box


def match_workers(tasks, nodes):
    """12-15 (nodes ran tasks, the box said RUNNING 0): a live worker whose task id is not one of this checkout's
    planned tasks (other code version on that node, other spec hash) is matched to the planned task of the same
    stage, cohort and key, which then counts as running. Workers still unmatched are returned: they count as running
    in a row of their own, never as nothing."""
    known = {i.get("tid") for i in tasks}
    by_key = {}
    for i in tasks:
        if i["state"] not in ("done", "running"):
            by_key.setdefault((i["stage"], i["cohort"], i.get("key")), []).append(i)
            by_key.setdefault((i["stage"], i["cohort"], None), []).append(i)   # worker logs carry no key
    other = []
    for w in nodes:
        tid = w.get("task_id")
        if not tid or tid in known:
            continue
        cand = by_key.get((w.get("stage"), w.get("cohort"), w.get("key")))
        cand = [i for i in cand or () if i["state"] not in ("done", "running")]
        if cand:
            cand[0].update(state="running", run=w, reason=None)
        else:
            other.append(w)
    return other


START = "sh v9/run.sh on every 4xH100 node"


def not_needed(i):
    """A registered gate decided that this item is never run (V10 e4, gate closed): not work that is left."""
    return i.get("gate") == "closed" and i["state"] == "blocked"


def nothing_to_start(items, errors):
    """Number of waiting tasks when a new worker would find nothing: every unfinished task waits for something that is
    missing (Gemma inputs, a saved run, V8 results). 0 when a worker could do something, or when a stage could not be
    planned (what it holds is then unknown). `items` include freeze-tau: a tau that can be frozen is work."""
    left = [i for i in items if i["state"] != "done" and i["stage"] != "collect"]
    if errors or any(i["state"] != "blocked" or i.get("stale") for i in left):
        return 0
    return sum(i["stage"] != "freeze-tau" for i in left)


def summary_top(by_stage, stages, tasks, working, times, n_work, now, full=True, other=(), start=START):
    """Title, SUMMARY BOX and STAGE TABLE (scripts/status_box.py). FAILED = stopped (needs you) + restarts by itself.
    other: live workers on a task this checkout does not plan (match_workers): one row, counted running."""
    box = _box()
    bad = ("failed", "retrying")
    rows, lows, highs, unknown = [], [], [], []
    for s in stages:
        its = by_stage[s]
        if not its:
            continue
        lo, hi, why = stage_eta(its, times, max(n_work, 1))
        name = STAGE_TITLES[s].split(" ")[0]
        label = STAGE_TITLES[s] if len(STAGE_TITLES[s]) <= 32 else STAGE_TITLES[s][:31] + "…"
        rows.append(dict(name=label, total=len(its), done=sum(i["state"] == "done" for i in its),
                         running=sum(i["state"] == "running" for i in its),
                         failed=sum(i["state"] in bad for i in its), lo=lo, hi=hi))
        if why != "finished":
            if lo is None:
                unknown.append(name)
            else:
                lows.append(lo); highs.append(hi)
    if other:
        rows.append(dict(name="other code version (git pull)", total=len(other), done=0, running=len(other), failed=0,
                         lo=None, hi=None))
    # the box is counted from the task list itself, the table from the stages: check_table compares the two
    c = box.counts(len(tasks) + len(other), sum(i["state"] == "done" for i in tasks),
                   sum(i["state"] == "running" for i in tasks) + len(other), sum(i["state"] in bad for i in tasks))
    lo = hi = None
    if not unknown and lows:
        lo, hi = sum(lows), sum(highs)
    return dict(repo="offpolicy-misranking V9", code=code_commit(), now=now, rows=rows, box=c, lo=lo, hi=hi,
                gpus=len(working) * int(os.environ.get("V9_NPROC", "4") or 4), start=start,
                report="sh v9/run.sh collect", last_done=last_done_at(), color=COLOR,
                path=str(env.v9_root()) if full else None,
                unknown_why=("no measured run yet for " + ", ".join(unknown)) if unknown else "no measured run yet",
                unit="one experiment run")


def bottom_parts(tasks, working_rows, nodes, by_stage, errors, gpus, here, counted):
    """Needs attention (failed, stopped, hung), real problems and the nodes line's host sets (status_box.screen)."""
    bad = sorted((i for i in tasks if i["state"] in ("failed", "retrying")), key=lambda i: i["state"] != "failed")
    attention = [(task_name(i), (i.get("stale") or {}).get("host"),
                  "restarts by itself" if i["state"] == "retrying" else "STOPPED", i.get("reason") or "")
                 for i in bad]
    attention += [(task_name(i), i["stale"].get("host"), "hung", "no output > 30 min (a free node takes it again)")
                  for i in tasks if i.get("stale") and i["state"] not in ("failed", "retrying")]
    attention += restarted(tasks)
    attention += stopped_nodes()
    attention += [(task_name(i), None, "older result not used", i["reason"]) for i in tasks
                  if "holds the result of another task" in (i.get("reason") or "")]
    attention += [(Path(p).name, None, "unreadable record", f"{why[:200]} · {p}") for p, why in sorted(UNREADABLE.items())]
    working = working_rows
    if gpus and not any(u >= 10 for u in gpus):
        attention += [(task_name(i), here, "hung", "no output > 30 min and this node's GPUs are idle")
                      for s in by_stage.values() for i in s
                      if i["state"] == "running" and i["run"].get("host") == here and i["run"].get("quiet", 0) > STALE_SECONDS]
    problems = [f"{s}: planning error: {why}" for s, why in errors]
    problems += [f"screen counts disagree: {b}" for b in check_screen(by_stage, tasks, working_rows, counted)]
    busy = {w["host"] for w in working}
    holding = [(i["run"].get("host"), STAGE_TITLES[i["stage"]].split(" ")[0], task_name(i))
               for i in tasks if i["state"] == "running"]
    return dict(attention=attention, problems=problems, working=busy, holding=holding,
                idle={w["host"] for w in nodes if not w.get("task_id")} - busy,
                silent={i["stale"].get("host") for i in tasks if i.get("stale")})


def render(plan, task_id, out=print, gpus=None, full=False):
    """Default: the short screen (title, box, stage table, needs attention, running, red lines). full: everything."""
    now = time.time()
    UNREADABLE.clear()
    items, errors, running = collect_items(plan, task_id)
    for i in items:   # V8 rule: a task the worker restarts by itself is not drawn as a dead end
        if (i["state"] == "failed" and "no more automatic retries" not in (i.get("reason") or "")) or \
                (i["state"] == "ready" and i.get("retry_note")):
            i["state"], i["reason"] = "retrying", i.get("retry_note") or i.get("reason")
    stages = [s for s in env.STAGES if s not in ("freeze-tau", "collect")]
    grid_stage = {s: [i for i in items if i["stage"] == s] for s in env.STAGES}
    items = [i for i in items if not i.get("alias")]   # one count = one task
    closed = [i for i in items if not_needed(i)]       # shown in --full, in no count: LEFT must be able to reach 0
    items = [i for i in items if not not_needed(i)]
    by_stage = {s: [i for i in items if i["stage"] == s] for s in env.STAGES}
    tasks = [i for s in stages for i in by_stage[s]]
    here = socket.gethostname()
    gpus = gpu_rows() if gpus is None else gpus
    nodes = workers()
    have = {w.get("task_id") for w in nodes if w.get("task_id")}
    records = [dict(r, beat=None, state="working") for t, r in running.items()
               if r.get("live") and t not in have and t not in {i.get("tid") for i in tasks}]
    other = match_workers(tasks, nodes + records)
    nodes += [r for r in records if r in other]
    working = [i for i in tasks if i["state"] == "running"]
    have = {w.get("task_id") for w in nodes if w.get("task_id")}
    for i in working:   # a task seen only through its .state/running record (its log is not readable here)
        r = i["run"]
        if r.get("task_id") not in have:
            nodes.append(dict(r, beat=None, state="working"))
    working_rows = [w for w in nodes if w.get("task_id")]
    times = done_times()

    # REVISION 3 (user '하단에 핵심만'): title, (--full) details, needs attention, nodes line, stage table, box last
    final, details = out, []
    out = details.append
    idle_left = nothing_to_start(items, errors)
    start = (f"nothing can start now, {idle_left} task{'s wait' if idle_left != 1 else ' waits'} (why: status --full)"
             if idle_left else START)
    top = summary_top(by_stage, stages, tasks, working, times, n_work_nodes(working_rows), now, full, other, start)
    if errors:
        top.update(lo=None, hi=None, unknown_why="planning error")
        top["box"]["finish"] = "unknown"
    mine = [i for i in working if i["run"].get("host") == here]
    mine_text = ", ".join(f"{task_name(i)} ({STAGE_TITLES[i['stage']].split(' ')[0]})"
                          + (f" · {progress(i['run'])}" if progress(i["run"]) else "") for i in mine)
    out(f"this node ({here}): " + (paint(mine_text, "run") if mine else "no V9 task here") + f" · {gpu_text(gpus)}")

    # 1. time left first (V8: '남은 시간도 모르겠어')
    out("")
    out(paint(" time left", "head"))
    lows, highs, unknown = [], [], []
    n_work = len({(w["host"], w["pid"]) for w in working_rows})
    for s in stages:
        its = by_stage[s]
        if not its:
            continue
        k = sum(1 for i in its if i["state"] == "running")
        lo, hi, why = stage_eta(its, times, max(n_work, 1))
        if why == "finished":
            out(f"   {STAGE_TITLES[s]}: finished")
            continue
        tail = f" ({k} node{'s' if k != 1 else ''} working on it)"
        if lo is None:
            unknown.append(STAGE_TITLES[s].split(" ")[0])
            out(f"   {STAGE_TITLES[s]}: unknown — {why}{tail}")
        else:
            lows.append(lo); highs.append(hi)
            out(f"   {STAGE_TITLES[s]}: {eta_text(lo, hi, now)[1]}{tail}")
            if span(lo) != span(hi):
                out(paint(f"     longer end if only one node works on it · {why}", "dim"))
    if errors:
        out("   All experiments: unknown (planning error)")
    elif unknown:
        wrap(f"All experiments: unknown until {', '.join(unknown)} can start and has a measured task time"
             + (f" (the rest: {eta_text(sum(lows), sum(highs), now)[0]})" if lows else ""), "   ", "     ", out)
    elif lows:
        wrap(f"All experiments: {eta_text(sum(lows), sum(highs), now)[1]}", "   ", "     ", out)
    else:
        out("   All experiments: finished")

    # 2. one block per stage: % done, per-cohort counts
    out("")
    out(paint(" experiments", "head"))
    tau = (by_stage.get("freeze-tau") or [None])[0]
    if tau is None:
        out(paint("   tau · unknown (planning error below)", "bad"))
    elif tau["state"] == "done":
        out(f"   tau · frozen · {tau['reason']}")
    elif tau["state"] == "ready":
        wrap("tau · NOT FROZEN yet · the first `sh v9/run.sh` freezes it (CPU, seconds); X1-X4 and the result files "
             "wait for it", "   ", "       ", lambda t: out(paint(t, "warn")))
    else:
        wrap(f"tau · NOT FROZEN · cannot be frozen yet: {tau['reason']}", "   ", "       ", lambda t: out(paint(t, "warn")))
    counted = {}
    for s in stages:
        its = by_stage[s]
        if not its:
            continue
        done = sum(1 for i in its if i["state"] == "done")
        n = sum(1 for i in its if i["state"] == "running")
        pct = int(100 * done / len(its)) if its else 0
        lo, _, why = stage_eta(its, times, max(n_work, 1))
        when = " · finished" if why == "finished" else (f" · {eta_text(lo, lo, now)[0]} left" if lo is not None else "")
        out(paint(f"   {STAGE_TITLES[s]}", "head") + f" · {pct}% of the work done{when} · "
            f"{n} node{'s' if n != 1 else ''} working on it")
        cohorts, shown = {}, {st: 0 for st in STATES}
        for i in its:
            cohorts.setdefault(i["cohort"], []).append(i)
        total = 0
        for cohort, rows in cohorts.items():
            c = {st: sum(1 for i in rows if i["state"] == st) for st in STATES}
            for st in STATES:
                shown[st] += c[st]
            total += len(rows)
            parts = [f"done {c['done']} of {len(rows)}"] + [paint(f"{c[st]} {w}", sty) for st, w, sty in
                     (("running", "running", "run"), ("ready", "can start", "info"),
                      ("retrying", "restart by themselves", "warn"), ("blocked", "waiting", "dim"),
                      ("failed", "STOPPED", "bad")) if c[st]]
            out(f"     {cname(cohort):<12}" + " · ".join(parts))
        counted[s] = (total, shown)
    col = (by_stage.get("collect") or [None])[0]
    if col is not None:
        try:
            from v10lib.stages import older_rule_lines
            for text in older_rule_lines():
                wrap(f"V10 {text}", "   ", "       ", lambda t: out(paint(t, "warn")))
        except Exception as exc:  # noqa: BLE001 - a display line only
            out(f"   V10 results of older rule files not listed: {type(exc).__name__}: {exc}")
        wrap(f"result files · {col['state']} · {col['reason'] or ''} · {env.v9_root() / 'paper'}", "   ", "       ", out)

    # 3. every task that is not finished, by what happens next
    for s in stages:
        its = [i for i in by_stage[s] if i["state"] != "done"]
        if not its:
            continue
        out("")
        out(paint(f" {STAGE_TITLES[s]}: not finished {len(its)} of {len(by_stage[s])}", "head"))
        stuck = [i for i in its if i["state"] == "failed"]
        auto = [i for i in its if i["state"] == "retrying"]
        if auto:
            out(paint(f"   failed, restart by themselves ({len(auto)}):", "warn"))
            for i in auto[:12]:
                wrap(f"{task_name(i)}: {i['reason']}", "     ", "       ", lambda t: out(paint(t, "warn")))
        if stuck:
            out(paint(f"   STOPPED — needs you ({len(stuck)}):", "bad"))
            for i in stuck[:12]:
                wrap(f"{task_name(i)}: {i['reason']}", "     ", "       ", lambda t: out(paint(t, "bad")))
            if len(stuck) > 12:
                wrap("… %d more: %s" % (len(stuck) - 12, ", ".join(task_name(i) for i in stuck[12:])), "     ", "       ", out)
            out("     → fix the cause, then run `sh v9/run.sh retry-failed` on one node (the next free node restarts them)")
        run = [i for i in its if i["state"] == "running"]
        if run:
            out(paint(f"   running now ({len(run)}):", "run"))
            for i in run:
                r = i["run"]
                prog = progress(r)
                wrap(f"{task_name(i)} · on {r.get('host')} · for {span(now - r.get('started_at', now))}"
                     + (f" · {prog}" if prog else "") + f" · last output {span(r['quiet'])} ago", "     ", "       ", out)
                line = last_output(r.get("log", ""))
                if line:
                    out(paint(f"       {line}", "dim"))
        for i in [i for i in its if i.get("stale")]:
            r = i["stale"]
            wrap(f"possibly stopped: {task_name(i)} on {r.get('host')} (no output for {span(r['quiet'])}); a free node "
                 "takes it again and resumes from latest.pt", "     ", "       ", lambda t: out(paint(t, "warn")))
        ready = [i for i in its if i["state"] == "ready"]
        if ready:
            first = next((i for i in ready if not i.get("late")), None)
            n_late = sum(1 for i in ready if i.get("late"))
            out(paint(f"   can start now ({len(ready)}):", "info") +
                (f" the next free node takes {task_name(first)}" if first else
                 " a free node takes them when no other stage has a ready task") +
                (f" · {n_late} Random task(s) wait until no other stage has a ready task" if first and n_late else ""))
            wrap(", ".join(task_name(i) for i in ready[:10]) + (f" … +{len(ready) - 10}" if len(ready) > 10 else ""),
                 "     ", "       ", out)
        wait = [i for i in its if i["state"] == "blocked"]
        if wait:
            out(f"   waiting for an earlier step ({len(wait)}):")
            why = {}
            for i in wait:
                why.setdefault(i["reason"] or "waiting for an earlier step", []).append(i)
            for reason, rows in sorted(why.items(), key=lambda kv: -len(kv[1])):
                names = ", ".join(task_name(i) for i in rows[:6]) + (f" … +{len(rows) - 6}" if len(rows) > 6 else "")
                wrap(f"{reason} ({len(rows)}): {names}", "     ", "       ", lambda t: out(paint(t, "dim")))

    if closed:
        out("")
        out(paint(f" not needed, in no count ({len(closed)})", "head"))
        for reason in dict.fromkeys(i["reason"] for i in closed):
            rows = [i for i in closed if i["reason"] == reason]
            wrap(", ".join(f"{STAGE_TITLES[i['stage']].split(' ')[0]} {cname(i['cohort'])}" for i in rows) + f": {reason}",
                 "   ", "     ", lambda t: out(paint(t, "dim")))

    fails = stage_failures()
    if errors or fails:
        out("")
        out(paint(f" STOPPED — needs you: problems with a stage itself ({len(errors) + len(fails)})", "bad"))
        for stage, why in errors:
            wrap(f"{stage}: planning error: {why}", "   ", "     ", lambda t: out(paint(t, "bad")))
        for row in fails:
            wrap(f"{row.get('stage', '?')}: {row.get('at', '?')} on {row.get('host', '?')}: {str(row.get('error', ''))[:300]}",
                 "   ", "     ", lambda t: out(paint(t, "bad")))

    # 4. seed x arm grids
    grids = False
    for s in stages:
        its = [i for i in grid_stage[s] if split_key(i["key"])[0]]
        if not its:
            continue
        for cohort in dict.fromkeys(i["cohort"] for i in its):
            rows = [i for i in its if i["cohort"] == cohort]
            seeds = sorted({split_key(i["key"])[0] for i in rows}, key=lambda x: int(x[1:]))
            cols = list(dict.fromkeys(split_key(i["key"])[1] for i in rows))
            cell = {}
            for i in rows:
                sd, c, _ = split_key(i["key"])
                mark = CELL.get(i["state"], i["state"])
                if i["state"] == "running":   # V8: 187▶ = running at update 187
                    m = re.match(r"(?:update|step|question|prompt|batch) (\d+) of (\d+)", progress(i["run"]))
                    if m:
                        mark = (f"{m.group(1)}▶" if m.group(0).startswith(("update", "step")) else
                                f"{100 * int(m.group(1)) // int(m.group(2))}%▶")
                cell.setdefault((sd, c), []).append(mark)
            texts = {k: ",".join(v) for k, v in cell.items()}
            width = {c: max([len(c)] + [len(texts.get((sd, c), "-")) for sd in seeds]) + 2 for c in cols}
            out("")
            out(paint(f" {cname(cohort)} {STAGE_TITLES[s].split(' ')[0]} by seed and arm", "head"))
            out(" " + f"{'':<12}" + "".join(f"{c:<{width[c]}}" for c in cols))
            for sd in seeds:
                out("   " + f"{sd:<10}" + "".join(f"{texts.get((sd, c), '-'):<{width[c]}}" for c in cols))
            grids = True
    if grids:
        wrap("cells: ✓ done · 187▶ running at update 187 (eval 36%▶ = questions answered) · ready = can start now · "
             "wait = needs an earlier step or a V8 result · retry = restarts by itself · FAIL = stopped, needs you · "
             "- = no such task", "   ", "     ", lambda t: out(paint(t, "dim")))

    # 5. nodes: live heartbeats (worker logs for older code)
    out("")
    hosts = sorted({w["host"] for w in nodes})
    work_hosts = {w["host"] for w in working_rows}
    waiting = [w for w in nodes if not w.get("task_id")]
    from collections import Counter
    why_idle = Counter(w.get("doing") or "choosing the next task" for w in waiting)
    head = paint(f" nodes: {len(hosts)} live", "head") + f" — {len(work_hosts)} working"
    if waiting:
        head += f", {len({w['host'] for w in waiting} - work_hosts)} idle — why: " + "; ".join(w for w, _ in why_idle.most_common(3))
    wrap(head, "", "   ", out)
    known = {i["run"].get("task_id") for i in working}
    by_tid = {i["run"].get("task_id"): i for i in working}
    for w in sorted(working_rows, key=lambda w: w["host"]):
        i = by_tid.get(w["task_id"])
        if i is not None:
            prog = progress(i["run"])
            name = task_name(i)
            stage = STAGE_TITLES[i["stage"]].split(" ")[0]
        else:
            prog, name, stage = "", f"{cname(w.get('cohort') or '?')} task {w['task_id']}", w.get("stage") or "?"
        seen = f"seen {span(w['beat'])} ago" if w.get("beat") is not None else f"last log {span(w['quiet'])} ago"
        out(f"   {w['host']:<34} " + paint("working", "run") + f"  {stage:<3} {name:<28} for "
            f"{span(now - w.get('started_at', now))}" + (f"  {prog}" if prog else "") + f"  · {seen}")
    for w in sorted(waiting, key=lambda w: w["host"]):
        seen = f"seen {span(w['beat'])} ago" if w.get("beat") is not None else f"last log {span(w['quiet'])} ago"
        word = "waiting" if w.get("state") == "waiting" else "idle"
        wrap(f"{w['host']:<34} {word:<8} {w.get('doing') or 'choosing the next task'} · {seen}", "   ", "       ",
             lambda t: out(paint(t, "dim")))
    if not hosts:
        n_ready = sum(1 for i in tasks if i["state"] == "ready")
        out("   no V9 worker is live" + (f" · {n_ready} tasks could start now" if n_ready else "")
            + (f" · {start}" if idle_left else " — command on every 4xH100 node: `sh v9/run.sh`"))

    # invariants: read back in --full against the drawn counts, in the default screen against the stages
    parts = bottom_parts(tasks, working_rows, nodes, by_stage, errors, gpus, here, counted if full else {})
    answer = _box().answer_or_reason(forecast, tasks, top, now, parts["working"], parts["idle"], parts["silent"], bool(errors))
    screen = _box().screen(details=details if full else (), answer=answer, **top, **parts)
    if errors:
        # The shared summary can count only planned tasks. A missing stage isn't an empty stage.
        screen[-2] += " · planned tasks only"
        if not top["box"]["left"]:
            screen[-1] = paint("┃ Completion unknown · planning error: " + ", ".join(s for s, _ in errors), "bad")
    from . import operations
    operations.publish(tasks, errors, lambda text: screen.insert(4 if full else 1, text), full=full)
    for line in screen:
        final(line)
    write_progress(by_stage, stages, parts["attention"], now, errors, answer)
    # The worker exits from this same snapshot. Aliases and closed gates were removed above.
    return items, errors


def write_progress(by_stage, stages, attention, now, errors=(), answer=()):
    """Counts of this moment into $WORK/v9/progress/ (LIVE.md for the agent, lines.txt for the report file). An aid
    only: no error here reaches the screen or the queue."""
    try:
        if not env.v9_root().is_dir():
            return False
        _box()   # puts scripts/ on the path
        import progress
        what = dict(progress.adapter().GROUPS)
        missing = {s for s, _ in errors}
        rows = []
        for s in stages:
            if s in missing:
                continue
            states = [i["state"] for i in by_stage[s]]
            rows.append(dict(id=s, label=what.get(s.upper(), s), group=s.upper(), total=len(states),
                             done=states.count("done"), running=states.count("running"),
                             failed=states.count("failed"), exp_total=None, exp_done=None))
        return progress.record_live(env.v9_root() / "progress", code=code_commit(), stages=rows, now=now, answer=answer,
                                    attention=[f"{s}: planning error (excluded from totals): {why}" for s, why in errors]
                                    + [f"{name}: {kind}: {why}" for name, _, kind, why in attention])
    except Exception:  # noqa: BLE001
        return False


def _cache_event_reads():
    """status only reads: parse each events/snapshots JSONL once per process (keyed by path, size and mtime), so the
    budget endpoints of every X10 branch do not re-read the same large files (12-08: status took minutes)."""
    try:
        from switching import runner
    except ImportError:
        return
    if getattr(runner.read_jsonl, "_status_cache", False):
        return
    raw, cache = runner.read_jsonl, {}

    def cached(path, *a, **k):
        try:
            st = os.stat(path)
            key = (str(path), st.st_size, st.st_mtime_ns, a, tuple(sorted(k.items())))
        except (OSError, TypeError):
            return raw(path, *a, **k)
        if key not in cache:
            cache[key] = raw(path, *a, **k)
        return [dict(r) if isinstance(r, dict) else r for r in cache[key]]
    cached._status_cache = True
    runner.read_jsonl = cached


def main(plan, task_id, argv=()):
    """`sh v9/run.sh status [--watch [SECONDS]]`."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="sh v9/run.sh status")
    ap.add_argument("--watch", nargs="?", const=3.0, type=float, default=None, metavar="SECONDS",
                    help="refresh every SECONDS (default 3) until Ctrl-C")
    ap.add_argument("--full", action="store_true", help="every section (time left, experiments, waiting reasons, "
                    "grids, nodes); default: title, box, stage table, needs attention, running")
    ap.add_argument("--unfinished", action="store_true", help=argparse.SUPPRESS)   # the report's own section
    args = ap.parse_args(list(argv))
    _cache_event_reads()
    if args.unfinished:   # written by export_text.sh into the report file; not a screen (v9lib/unfinished.py)
        from .unfinished import render as render_unfinished
        return render_unfinished(plan, task_id)
    global COLOR
    COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
    global WIDTH
    if sys.stdout.isatty():   # V8: the terminal width, kept between 80 and 160
        import shutil
        WIDTH = max(80, min(shutil.get_terminal_size((120, 40)).columns, 160))
    if args.watch is None:
        render(plan, task_id, full=args.full)
        return 0
    try:
        while True:
            lines = []
            render(plan, task_id, out=lines.append, full=args.full)
            sys.stdout.write("\033[H\033[2J\033[3J" + f"(refresh every {int(args.watch)}s · Ctrl-C to stop)\n"
                             + "\n".join(lines) + "\n")   # the box stays the last line
            sys.stdout.flush()
            time.sleep(max(1.0, args.watch))
    except KeyboardInterrupt:
        return 0
