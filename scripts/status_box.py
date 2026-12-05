"""Common top of every `status` screen (user 12-05 '몇 개가 남았고 run 몇 개고 그게 제일 보기 쉽게', '양식 좀 맞춰서'):
title line, SUMMARY BOX, STAGE TABLE. Same words, same order in every repo; the detail sections follow below.

    ┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 2   WAITING 286
    ┃ finish 12-06 03:10–05:40 KST (in 18–20 h) · 3 nodes, 24 GPUs working

LEFT = total - done; FAILED = failed/stopped tasks that need a person or a retry; WAITING = LEFT - RUNNING - FAILED
(ready + blocked), so LEFT = RUNNING + FAILED + WAITING exactly. The total row of the stage table equals the box
(check_table prints a red line otherwise). Display only: standard library, reads nothing, writes nothing.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

KST = timezone(timedelta(hours=9))
STYLE = {'left': '1;33', 'running': '1;32', 'done': '32', 'failed': '1;31', 'dim': '2', 'bad': '1;31',
         'ok': '1;32', 'bold': '1'}


def paint(text, style, color):
    return f"\033[{STYLE[style]}m{text}\033[0m" if color and style else str(text)


def num(n):
    return f"{int(n):,}"


def counts(total, done, running, failed):
    """The five box numbers from four counts; WAITING is what is left after running and failed."""
    total, done, running, failed = (int(x) for x in (total, done, running, failed))
    left = total - done
    return dict(total=total, done=done, running=running, failed=failed, left=left, waiting=left - running - failed)


def add(rows):
    """Sum of stage rows (dicts with total/done/running/failed) as box counts."""
    return counts(*(sum(r[k] for r in rows) for k in ('total', 'done', 'running', 'failed')))


def kst(t, fmt='%m-%d %H:%M'):
    return datetime.fromtimestamp(t, KST).strftime(fmt)


def title(repo, code, now):
    return f"{repo} status · code {code} · {kst(now, '%Y-%m-%d %H:%M')} KST"


def when(lo, hi, now):
    """'12-06 03:10–05:40' (second date only when the day differs); one time when both ends round the same."""
    a, b = kst(now + lo), kst(now + hi)
    if a == b:
        return a
    return f"{a}–{b[6:] if a[:5] == b[:5] else b}"


def in_text(lo, hi):
    """'in 18–20 h' / 'in 40 m–2 h' / 'in 25 m'."""
    def one(s):
        return f"{max(1, round(s / 60))} m" if s < 3600 else f"{math.ceil(s / 3600 - 1e-9)} h"
    a, b = one(lo), one(hi)
    if a == b:
        return f"in {a}"
    if a.endswith(' h') and b.endswith(' h'):
        return f"in {a[:-2]}–{b}"
    return f"in {a}–{b}"


def box_lines(c, now, lo=None, hi=None, nodes=0, gpus=None, start='', report='', last_done=None, color=False,
              unknown_why='no measured run yet'):
    """The two box lines. lo/hi: seconds until everything is finished (None = unknown); nodes/gpus working now."""
    bar = paint('┃', 'bold', color)
    failed = paint(f"FAILED {num(c['failed'])}", 'failed' if c['failed'] else 'dim', color)
    first = (f"{bar} " + paint(f"LEFT {num(c['left'])} of {num(c['total'])}", 'left', color) + "   "
             + paint(f"RUNNING {num(c['running'])}", 'running', color) + "   "
             + paint(f"DONE {num(c['done'])}", 'done', color) + f"   {failed}   "
             + paint(f"WAITING {num(c['waiting'])}", 'bold', color))
    if c['total'] and not c['left']:
        last = f"{kst(last_done)} KST" if last_done else 'unknown'
        second = paint(f"ALL DONE {num(c['done'])} of {num(c['total'])} · last task finished {last} · results: {report}",
                       'ok', color)
    elif not c['total']:
        second = paint(f"no task found (queue empty or not readable here) · start: {start}", 'bad', color)
    elif not c['running']:
        second = paint(f"no node is working · start: {start}", 'bad', color)
    else:
        fin = (f"finish {when(lo, hi, now)} KST ({in_text(lo, hi)})" if lo is not None and hi is not None
               else f"finish unknown ({unknown_why})")
        work = f"{nodes} node{'s' if nodes != 1 else ''}" + (f", {gpus} GPUs" if gpus else '') + " working"
        second = paint(f"{fin} · {work}", 'bold', color)
    return [first, f"{bar} {second}"]


HEAD = ('stage', 'done/total', 'running', 'left', 'failed', 'finish (KST)')


def finish_cell(r, now):
    """'12-05 22:10–23:40', 'done', or the row's own word ('unknown', 'not started')."""
    if r.get('finish'):
        return r['finish']
    if r['total'] and r['done'] == r['total']:
        return 'done'
    if r.get('lo') is None or r.get('hi') is None:
        return 'unknown'
    return when(r['lo'], r['hi'], now)


def table_lines(rows, total, now, color=False):
    """One row per stage + a total row. rows: dicts name/total/done/running/failed (+ lo/hi seconds or finish text).
    total: the same keys for the total row (its counts must equal the box)."""
    allr = [dict(r, left=r['total'] - r['done']) for r in rows] + [dict(total, name='total', left=total['total'] - total['done'])]
    w = max([len(HEAD[0])] + [len(r['name']) for r in allr]) + 2
    out = [paint(f" {HEAD[0]:<{w}}{HEAD[1]:>10}{HEAD[2]:>10}{HEAD[3]:>8}{HEAD[4]:>8}   {HEAD[5]}", 'bold', color)]
    for i, r in enumerate(allr):
        line = (f" {r['name']:<{w}}{str(r['done']) + '/' + str(r['total']):>10}{r['running']:>10}{r['left']:>8}"
                f"{r['failed']:>8}   {finish_cell(r, now)}")
        if i == len(allr) - 1:
            line = paint(line, 'bold', color)
        elif r['failed']:
            line = paint(line, 'failed', color)
        elif r['total'] and r['done'] == r['total']:
            line = paint(line, 'dim', color)
        out.append(line)
    return out


def check_table(rows, box):
    """Problems (empty when fine): box arithmetic and the stage rows adding up to the box."""
    out = []
    if box['left'] != box['running'] + box['failed'] + box['waiting']:
        out.append(f"box: LEFT {box['left']} ≠ RUNNING {box['running']} + FAILED {box['failed']} + WAITING {box['waiting']}")
    if box['waiting'] < 0:
        out.append(f"box: WAITING {box['waiting']} is negative")
    summed = add(rows)
    for k in ('total', 'done', 'running', 'failed', 'left'):
        if summed[k] != box[k]:
            out.append(f"stage table total {k} {summed[k]} ≠ box {box[k]}")
    return out


def top(repo, code, now, rows, box, lo=None, hi=None, nodes=0, gpus=None, start='', report='', last_done=None,
        total_finish=None, color=False, path=None, unknown_why='no measured run yet'):
    """Title (+ dim path), box, blank line, stage table, red self-check lines: the common top of the screen."""
    out = [paint(title(repo, code, now), 'bold', color)] + ([paint(path, 'dim', color)] if path else [])
    out += box_lines(box, now, lo, hi, nodes, gpus, start, report, last_done, color, unknown_why)
    out.append('')
    total = dict(box, lo=lo, hi=hi)
    if total_finish:
        total['finish'] = total_finish
    out += table_lines(rows, total, now, color)
    for p in check_table(rows, box):
        out.append(paint(f" ✗ summary does not add up: {p} (report this; the work itself is not changed)", 'bad', color))
    return out
