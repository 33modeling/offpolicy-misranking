"""What the report says about every task that is not finished (`bash scripts/run.sh report`, CPU, read-only).

The status screen names a stuck task; this part carries what is needed to see why without another round:
per task its state and reason, how often it was started and where, the update a training saved and the update each
attempt started from (the same number again and again = every start stops inside the same update), the saved
questions of an evaluation, the failure record, the files of its progress folder, the last lines of its worker log
and the end of the rank stack dumps (written when the worker asked the ranks for their stacks).

Size: at most DETAIL_TASKS tasks in full (stopped ones first, then the most restarted), LOG_LINES log lines and
STACK_LINES stack lines per rank, LINE_CHARS per line; the other unfinished tasks get one line each (at most
BRIEF_TASKS), then a count.
"""

from __future__ import annotations

import json
import time

from . import env, eval_resume
from .common import read_record
from .status_view import (LOG_NAME, STAGE_TITLES, TASK_LINE, _tail_lines, collect_items, kst, not_needed, starts, task_name,
                          train_saved)

DETAIL_TASKS = 30
BRIEF_TASKS = 200
LOG_LINES = 50
STACK_LINES = 30
LINE_CHARS = 300
LOG_BYTES = 8 << 20


def _clip(line):
    line = line.rstrip("\n")
    return line if len(line) <= LINE_CHARS else line[:LINE_CHARS] + " ..."


def _when(t):
    try:
        return kst(t)
    except Exception:  # noqa: BLE001 - a time that cannot be shown is not worth a failed report
        return "?"


def task_log(tid, rows):
    """(path, the last LOG_LINES lines this task wrote) from the worker log of its newest start that still exists.
    A worker log holds the output of every task that worker ran, so only the part after the task's own start line
    and before the next task's start line is taken."""
    d = env.v9_root() / "logs"
    for row in reversed(rows):
        try:
            paths = sorted(d.glob(f"worker-{row.get('host')}-*-{row.get('pid')}.log"), key=lambda p: p.stat().st_mtime)
        except OSError:
            continue
        for path in reversed(paths):
            if not LOG_NAME.match(path.name):
                continue
            try:
                lines = _tail_lines(path, LOG_BYTES)
            except OSError:
                continue
            begin = end = None
            for n, line in enumerate(lines):
                m = TASK_LINE.match(line.strip())
                if m and m["task"] == tid:
                    begin, end = n, None
                elif m and begin is not None and end is None:
                    end = n
            if begin is None:
                continue
            part = lines[begin:end]
            return path, [_clip(x) for x in part[-LOG_LINES:]]
    return None, []


def attempts(cohort_root, task):
    """Start update of every recorded attempt of a training run (manifest.json), oldest first; None if unreadable."""
    try:
        m = read_record(cohort_root / "runs" / task["run_id"] / "manifest.json")
        return m.get("status"), [a.get("start_update") for a in m.get("attempts", [])], m.get("interruptions", [])
    except (OSError, ValueError, KeyError, TypeError):
        return None, None, []


def failure_record(tid):
    try:
        return read_record(env.v9_root() / ".state" / "failures" / f"{tid}.json")
    except (OSError, ValueError):
        return None


def _files(directory, limit=12):
    try:
        rows = sorted(((p.stat().st_mtime, p.stat().st_size, p.name) for p in directory.iterdir() if p.is_file()),
                      reverse=True)
    except OSError:
        return []
    return [f"{name} ({size} B, {_when(at)})" for at, size, name in rows[:limit]]


def stack_tails(cohort_root, tid):
    out = []
    d = cohort_root / ".multi-node" / "stacks"
    try:
        paths = sorted(d.glob(f"{tid}-rank*.txt"))
    except OSError:
        return out
    for path in paths[:8]:
        try:
            lines = [x for x in _tail_lines(path, 1 << 20) if x.strip()]
        except OSError:
            continue
        # only when the file holds a dump: a rank that never dumped has just its "== start" lines
        if not any(x.startswith(("Thread ", "Current thread", "Stack ", "Fatal Python error")) for x in lines):
            continue
        out.append((path, [_clip(x) for x in lines[-STACK_LINES:]]))
    return out


def rank_progress(tid, limit=16):
    """The last record each rank wrote (srgc_rebuttal.progress: rank-<r>.json = stage, time, prompt): where every
    rank was when a task stopped. 12-21 X15 SR: rank 0 waited in the gradient all-reduce of an update while the other
    ranks were somewhere before it; this line says where."""
    d = env.v9_root() / ".state" / "progress" / tid
    try:
        paths = sorted(d.glob("rank-*.json"), key=lambda p: int(p.stem.split("-")[1]) if p.stem.split("-")[1].isdigit() else 0)
    except OSError:
        return []
    rows = []
    for path in paths[:limit]:
        try:
            rec = read_record(path)
        except (OSError, ValueError):
            continue
        at = rec.pop("updated", None)
        detail = " ".join(f"{k}={v}" for k, v in sorted(rec.items()) if k != "stage")
        rows.append(_clip(f"{path.stem}: {rec.get('stage', '?')} at {_when(at) if at else '?'}"
                          + (f" ({detail})" if detail else "")))
    # v9lib.bounded_verify: verifier calls that hit the hard limit (worker killed, reward 0)
    for path in sorted(d.glob("verify-timeouts-rank-*.jsonl")):
        try:
            lines = path.read_text().splitlines()
            last = json.loads(lines[-1]) if lines else {}
            if not isinstance(last, dict):
                continue
        except (OSError, ValueError):
            continue
        rows.append(_clip(f"{path.stem}: {len(lines)} verifier call(s) over {last.get('limit_seconds', '?')}s, last "
                          f"prompt {last.get('prompt')} at {_when(last['time']) if last.get('time') else '?'}"))
    return rows


def describe(i, out):
    tid, task = i["tid"], i.get("task") or {}
    root = env.v9_root() / i["cohort"]
    rows = starts(tid)
    title = STAGE_TITLES.get(i["stage"], i["stage"]).split(" ")[0]
    out(f"--- {title} {task_name(i)} · state {i['state']} · task {tid}")
    if i.get("reason") or i.get("retry_note"):
        out(_clip(f"reason: {i.get('reason') or i.get('retry_note')}"))
    if rows:
        hosts = ", ".join(dict.fromkeys(str(r.get("host")) for r in rows[-5:]))
        out(f"starts: {len(rows)} (first {_when(rows[0]['at'])}, last {_when(rows[-1]['at'])}; last nodes: {hosts})")
    else:
        out("starts: 0 recorded")
    kind = task.get("kind", "train")
    if kind == "train" and task.get("run_id"):
        last, _ = train_saved(root, task, 0)
        status, begun, stops = attempts(root, task)
        of = f" of {task['horizon']}" if task.get("horizon") else ""
        out(f"saved update: {'none' if last is None else str(last) + of}"
            + (f" · run status {status}" if status else " · no manifest (never started on a GPU)"))
        if begun:
            shown = ", ".join("?" if b is None else str(b) for b in begun[-20:])
            out(f"attempts: {len(begun)}; each started at update: {shown}"
                + (" (last 20)" if len(begun) > 20 else ""))
        for s in stops[-3:]:
            out(_clip(f"stop: {s.get('at')} {s.get('reason')}"))
    elif kind in ("evaluate", "bench"):
        n, total = eval_resume.saved(root, task)
        out(f"saved questions: {n}" + (f" of {total}" if total else ""))
    elif str(kind).startswith("v11_"):
        from v11lib.measure import saved as measured
        unit = "steps (including final matrices)" if kind == "v11_grams" else "prompts"
        out(f"saved {unit}: {{}} of {{}}".format(*measured(root, task)))
    f = failure_record(tid)
    if f:
        out(f"failures: count {f.get('count', 0)} under code {f.get('code', 'unrecorded')}, earlier "
            f"{f.get('history_count', 0)}, automatic restarts {len(f.get('auto_retries', []))}"
            f"+{len(f.get('earlier_auto_retries', []))}")
        for code, v in sorted((f.get("by_code") or {}).items()):
            if code != f.get("code") and (v.get("count") or v.get("auto_retries")):
                out(f"  under code {code}: count {v.get('count', 0)}, automatic restarts {len(v.get('auto_retries', []))}")
        for e in (f.get("errors") or [])[-3:]:
            out(_clip(f"  {e.get('at')} {e.get('host')}: "
                      + (f"[node fault, not the task: {e['node_fault']}] " if e.get("node_fault") else "") + str(e.get("error"))))
    files = _files(env.v9_root() / ".state" / "progress" / tid)
    if files:
        out("progress folder (newest first): " + "; ".join(files))
    ranks = rank_progress(tid)
    if ranks:
        out("last record of each rank:")
        for line in ranks:
            out("  " + line)
    path, lines = task_log(tid, rows)
    if path is not None:
        out(f"log {path} (last {len(lines)} lines of this task):")
        for line in lines:
            out("  | " + line)
    elif rows:
        out("log: the worker log of its starts is not on this volume any more")
    for spath, slines in stack_tails(root, tid):
        out(f"stacks {spath} (last {len(slines)} lines):")
        for line in slines:
            out("  | " + line)


def render(plan, task_id, out=print):
    items, errors, _ = collect_items(plan, task_id)
    for stage, text in errors:
        out(f"planning failed for {stage}: {text}")
    open_items = [i for i in items if i["state"] != "done" and not i.get("alias") and not not_needed(i)]
    tasks = [i for i in open_items if i.get("tid")]
    counts = {}
    for i in open_items:
        counts[i["state"]] = counts.get(i["state"], 0) + 1
    out(f"unfinished: {len(open_items)} item(s) at {_when(time.time())} KST"
        + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ")" if counts else ""))
    n_starts = {i["tid"]: len(starts(i["tid"])) for i in tasks}
    order = {"failed": 0, "running": 1, "ready": 2, "blocked": 3}
    tasks.sort(key=lambda i: (order.get(i["state"], 9), -n_starts[i["tid"]], i["stage"], str(i["key"])))
    full = [i for i in tasks if n_starts[i["tid"]] or i["state"] == "failed"][:DETAIL_TASKS]
    for i in full:
        try:
            describe(i, out)
        except Exception as exc:  # noqa: BLE001 - one unreadable task must not hide the others
            out(f"--- {task_name(i)} · task {i['tid']}: not readable ({type(exc).__name__}: {exc})")
    shown = {i["tid"] for i in full}
    rest = [i for i in open_items if i.get("tid") not in shown]
    if rest:
        out(f"--- other unfinished items ({len(rest)}; state · starts · reason)")
    for i in rest[:BRIEF_TASKS]:
        title = STAGE_TITLES.get(i["stage"], i["stage"]).split(" ")[0]
        n = n_starts.get(i.get("tid"), 0)
        out(_clip(f"{title} {task_name(i)} · {i['state']} · starts {n}"
                  + (f" · {i.get('reason')}" if i.get("reason") else "")))
    if len(rest) > BRIEF_TASKS:
        out(f"... and {len(rest) - BRIEF_TASKS} more")
    return 0
