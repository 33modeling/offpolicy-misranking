#!/usr/bin/env python3
"""Record of how many experiments are done and how many are left. Standard library only.

On the PC, with every push (the pre-push hook refuses a push without it):
  python3 scripts/progress.py import <report.txt>     read the counts of a cluster report (when a new one arrived)
  python3 scripts/progress.py update --note "<text>"  count the plan again, add one line to the push record,
                                                      write PROGRESS.md; commit these files with the change
  python3 scripts/progress.py check                   PROGRESS.md and the plan counts match the code
  python3 scripts/progress.py hook                    use .githooks in this clone
On the cluster `bash scripts/run.sh status` and `report` call record_live(): LIVE.md, latest.json, history.jsonl and
lines.txt in the progress folder of the work directory. Nothing there is sent anywhere.

The same file is used by opd-multilingual, offpolicy-misranking and tailsft-rebuttal (change all three together).
What differs per repository is in scripts/progress_plan.py: TITLE, UNIT, LIVE, GROUPS, PATHS and plan().
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = dt.timezone(dt.timedelta(hours=9))
STAGE = re.compile(r"^progress (\S+) -> tasks (\d+)/(\d+) · experiments (\d+|-)/(\d+|-) · running (\d+) · failed (\d+)$")
META = re.compile(r"^progress-record -> at (\S+) · code (\S+)$")
TROUBLE = re.compile(r"^progress-attention -> (.+)$")
ANSWER = re.compile(r"^progress-answer -> (.+)$")   # the ANSWER lines of the status screen (status_box.answer_lines)
HOSTS = re.compile(r"(?<=allocated) \([^)]*\)|(?<=not counted) \([^)]*\)")   # node names stay on the cluster
COLOR = re.compile(r"\033\[[0-9;]*m")
PATH = re.compile(r"(?<![\w.~-])/(?:[\w.~-]+/)+[\w.~-]*")   # these lines reach the repository through `import`
HISTORY_SHOWN = 15


def kst(t):
    return dt.datetime.fromtimestamp(t, KST).strftime("%Y-%m-%d %H:%M KST")


def num(n):
    return "?" if n is None else f"{n:,}"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_lines(path):
    out = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue   # a line cut by a stopped node
            if isinstance(row, dict):
                out.append(row)
    except OSError:
        pass
    return out


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def adapter(root=REPO):
    spec = importlib.util.spec_from_file_location("progress_plan", Path(root) / "scripts" / "progress_plan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def total_of(rows, key):
    """Sum, or None when one value is not known: a partial sum is never shown as the whole."""
    values = [r.get(key) for r in rows]
    return None if any(v is None for v in values) else sum(values)


def state_word(r):
    if r.get("state"):
        return r["state"]
    if r["done"] is None:
        return "확인 안 됨"
    if r["total"] is not None and r["done"] >= r["total"]:
        return "완료"
    if r.get("failed"):
        return f"실패 {r['failed']}개"
    if r.get("running"):
        return "실행 중"
    if r.get("new"):
        return "보고 뒤 추가"
    return "일부 완료" if r["done"] else "시작 전"


def grouped(rows, groups):
    """One row per group, in the order of GROUPS."""
    out = []
    for gid, what in groups:
        rs = [r for r in rows if r["group"] == gid]
        if not rs:
            continue
        states = {r["state"] for r in rs if r.get("state")}
        g = {"id": gid, "what": what, "state": " / ".join(sorted(states)) or None, "new": all(r.get("new") for r in rs)}
        for k in ("total", "done", "exp_total", "exp_done"):
            g[k] = total_of(rs, k)
        g["running"], g["failed"] = total_of(rs, "running"), total_of(rs, "failed")
        out.append(g)
    return out


# ---------------------------------------------------------------- cluster side
def lines_of(live):
    """The part of the report file that `import` reads. '-> ' keeps every line in the short copy of the report."""
    out = [f"progress-record -> at {int(live['at'])} · code {live['code']}"]
    for r in live["stages"]:
        d, t = r.get("exp_done"), r.get("exp_total")
        out.append(f"progress {r['id']} -> tasks {r['done']}/{r['total']} · experiments {'-' if d is None else d}/"
                   f"{'-' if t is None else t} · running {r['running']} · failed {r['failed']}")
    out += [f"progress-answer -> {a}" for a in live.get("answer") or []]
    out += [f"progress-attention -> {a}" for a in live["attention"]]
    return "\n".join(out) + "\n"


def before(history, at, seconds):
    """The newest record at least `seconds` older than `at`."""
    old = [h for h in history if h.get("at", at) <= at - seconds]
    return old[-1] if old else None


def live_text(live, history, plan):
    rows = live["stages"]
    done, total = total_of(rows, "done"), total_of(rows, "total")
    running, failed = sum(r["running"] for r in rows), sum(r["failed"] for r in rows)
    ed, et = total_of(rows, "exp_done"), total_of(rows, "exp_total")
    out = [f"# {plan.TITLE}: 클러스터 현황", "",
           f"**{kst(live['at'])} 기준 작업 {num(total)}개 중 {num(done)}개 완료, {num(total - done)}개 남음** "
           f"(실행 중 {num(running)}, 실패 {num(failed)}). 코드 `{live['code']}`.", ""]
    if et:
        out += [f"학습·평가 묶음으로 세면 실험 {num(et)}개 중 {num(ed)}개 완료, {num(et - ed)}개 남음.", ""]
    if live.get("answer"):
        out += ["## 진행률, 노드, 끝나는 때", "", "누가 물으면 이 줄들로 답한다. 끝나는 때는 추정이고 노드가 바뀌면 달라진다.", ""]
        out += [f"- {a}" for a in live["answer"]] + [""]
    out += [f"세는 단위: {plan.UNIT}", "",
            "`bash scripts/run.sh status`와 `report`를 실행할 때마다 다시 쓴다. 시각이 30분 넘게 지났으면 status를 먼저 실행한다.",
            "", "## 지난 기록과 비교", ""]
    any_old = False
    for label, seconds in (("1시간 전", 3600), ("6시간 전", 6 * 3600), ("24시간 전", 86400)):
        old = before(history, live["at"], seconds)
        if old:
            any_old = True
            plus = done - old["done"]
            grown = total - old["total"]
            out.append(f"- {label} 이전의 마지막 기록({kst(old['at'])}): 완료 {num(old['done'])}개 → 지금 {num(done)}개 "
                       f"({plus:+,}개)" + (f", 계획 {grown:+,}개" if grown else ""))
    if not any_old:
        out.append("- 비교할 1시간 이상 지난 기록이 아직 없다.")
    out += ["", "## 막힌 작업", ""]
    out += [f"- {a}" for a in live["attention"]] or ["- 없음"]
    order = [g for g, _ in plan.GROUPS]
    extra = [(g, "설명 없음") for g in dict.fromkeys(r["group"] for r in rows) if g not in order]
    out += ["", "## 묶음별", ""] + table(grouped(rows, list(plan.GROUPS) + extra))
    open_ = [r for r in rows if r["done"] < r["total"]]
    if len({r["group"] for r in rows}) == len(rows):   # one stage per group: the table above has them all
        return "\n".join(out) + "\n"
    out += ["", f"## 끝나지 않은 단계 {len(open_)}개", ""]
    if open_:
        out += ["| 단계 | 이름 | 완료/전체 | 남음 | 실행 중 | 실패 |", "|---|---|---:|---:|---:|---:|"]
        out += [f"| `{r['id']}` | {r['label']} | {num(r['done'])}/{num(r['total'])} | {num(r['total'] - r['done'])} | "
                f"{num(r['running'])} | {num(r['failed'])} |" for r in open_]
    else:
        out.append("모두 끝났다.")
    return "\n".join(out) + "\n"


def record_live(folder, *, code, stages, attention=(), now, answer=()):
    """Called by status and report on the cluster. A failure here never changes or stops the status screen."""
    try:
        folder = Path(folder)
        plan = adapter()
        keep = ("id", "label", "group", "done", "total", "running", "failed", "exp_done", "exp_total")
        live = {"at": now, "code": code, "stages": [{k: s.get(k) for k in keep} for s in stages],
                "attention": [PATH.sub("<path>", " ".join(str(a).split()))[:200] for a in list(attention)[:30]],
                "answer": [COLOR.sub("", str(a)).split("ANSWER ", 1)[-1] for a in answer]}
        history = read_lines(folder / "history.jsonl")
        row = {"at": round(now), "code": code, "done": total_of(stages, "done"), "total": total_of(stages, "total"),
               "running": sum(s["running"] for s in stages), "failed": sum(s["failed"] for s in stages),
               "open": {s["id"]: [s["done"], s["total"]] for s in stages if s["done"] < s["total"]}}
        last = history[-1] if history else {}
        same = all(last.get(k) == row[k] for k in ("code", "done", "total", "running", "failed"))
        if not same or row["at"] - last.get("at", 0) >= 3600:
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "history.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        write(folder / "latest.json", json.dumps(live, ensure_ascii=False, indent=1) + "\n")
        write(folder / "lines.txt", lines_of(live))
        write(folder / "LIVE.md", live_text(live, history, plan))
        return True
    except Exception as exc:  # noqa: BLE001 - an aid only; the queue and the screen do not depend on it
        print(f"(progress record not written: {type(exc).__name__}: {exc})", file=sys.stderr)
        return False


# ---------------------------------------------------------------- PC side
def folder(root):
    return Path(root) / "docs" / "progress"


def parse_report(text):
    stages, meta, attention, answer = {}, None, [], []
    for line in text.splitlines():
        line = line.strip()
        if META.match(line):   # a later record in the same file replaces an earlier one
            meta, stages, attention, answer = META.match(line).groups(), {}, [], []
        elif STAGE.match(line):
            sid, d, t, ed, et, run, bad = STAGE.match(line).groups()
            stages[sid] = {"done": int(d), "total": int(t), "running": int(run), "failed": int(bad),
                           "exp_done": None if ed == "-" else int(ed), "exp_total": None if et == "-" else int(et)}
        elif TROUBLE.match(line):
            attention.append(TROUBLE.match(line).group(1))
        elif ANSWER.match(line):
            answer.append(HOSTS.sub("", ANSWER.match(line).group(1)))
    if not meta or not stages:
        raise SystemExit("no progress lines in this file (reports made before 2026-12-29 have none)")
    return {"at": int(meta[0]), "code": meta[1], "source": "클러스터 report", "stages": stages, "attention": attention,
            "answer": answer}


def merged(plan_rows, cluster):
    """Plan counts of this code and done counts of the last cluster report."""
    seen = (cluster or {}).get("stages") or {}
    out = []
    for p in plan_rows:
        r = dict(p, done=None, exp_done=None, running=None, failed=None)
        s = seen.get(p["id"])
        if s:
            r.update({k: s[k] for k in ("done", "exp_done", "running", "failed", "state") if s.get(k) is not None})
            for k in ("total", "exp_total"):
                if r.get(k) is None:
                    r[k] = s.get(k)
        elif cluster and cluster.get("complete_list"):   # the report lists every stage it knew: this one came later
            r.update(done=0, running=0, failed=0, new=True)
            r["exp_done"] = None if r.get("exp_total") is None else 0
        out.append(r)
    return out


def table(groups):
    exp = any(g["exp_total"] is not None for g in groups)
    out = ["| 묶음 | 내용 | 완료/전체 | 남음 | 실행 중 | 실패 |" + (" 실험(학습·평가 묶음) |" if exp else "") + " 상태 |",
           "|---|---|---:|---:|---:|---:|" + ("---:|" if exp else "") + "---|"]
    for g in groups:
        left = None if g["done"] is None or g["total"] is None else g["total"] - g["done"]
        e = f" {num(g['exp_done'])}/{num(g['exp_total'])} |" if exp else ""
        out.append(f"| {g['id']} | {g['what']} | {num(g['done'])}/{num(g['total'])} | {num(left)} | {num(g['running'])} | "
                   f"{num(g['failed'])} |{e} {state_word(g)} |")
    return out


def summary(rows):
    done, total = total_of(rows, "done"), total_of(rows, "total")
    return {"total": total, "done": done, "left": None if None in (done, total) else total - done,
            "failed": total_of(rows, "failed"), "exp_total": total_of(rows, "exp_total"),
            "exp_done": total_of(rows, "exp_done")}


def render(plan, plan_rows, cluster, history):
    rows = merged(plan_rows, cluster)
    s = summary(rows)
    last = history[-1] if history else {}
    out = [f"# {plan.TITLE}: 실험 현황 기록", "",
           "`python3 scripts/progress.py update`가 쓰는 파일이다. 손으로 고치지 않는다.", "", "## 지금까지", ""]
    if s["left"] is not None:
        out.append(f"- **작업 {num(s['total'])}개 중 {num(s['done'])}개 완료, {num(s['left'])}개 남음, 실패 {num(s['failed'])}개**")
        if s["exp_total"]:
            out.append(f"- 학습·평가 묶음으로 세면 실험 {num(s['exp_total'])}개 중 {num(s['exp_done'])}개 완료, "
                       f"{num(s['exp_total'] - s['exp_done'])}개 남음")
    elif s["total"] is not None:
        out.append(f"- **계획된 작업 {num(s['total'])}개. 완료 수는 확인되지 않음**")
    else:
        out.append("- **전체 작업 수와 완료 수는 PC에서 확인되지 않음.** 클러스터의 `status`에서만 셀 수 있다.")
    if cluster:
        out.append(f"- 완료 수의 근거: {kst(cluster['at'])} {cluster['source']}, 코드 `{cluster['code']}`. "
                   "그 뒤에 끝난 작업은 여기에 없다.")
    else:
        out.append("- 완료 수의 근거: 없음. 이 PC에 도착한 클러스터 보고서가 없다. 완료 0개라는 뜻이 아니다.")
    new = [r for r in rows if r.get("new")]
    if new:
        n = total_of(new, "total")
        out.append(f"- 그 보고서 뒤에 추가된 작업: {num(n)}개 ({', '.join(dict.fromkeys(r['group'] for r in new))})")
    if (cluster or {}).get("answer"):
        out.append(f"- 그 보고서({kst(cluster['at'])})의 진행률, 노드, 끝나는 때. 뒤에 추가된 작업은 들어 있지 않다:")
        out += [f"  - {a}" for a in cluster["answer"]]
    out += [f"- 세는 단위: {plan.UNIT}", f"- 마지막 갱신: {last.get('at', '없음')}", ""]
    out += ["## 현황을 답할 때", "",
            f"1. 클러스터 노드에서는 `bash scripts/run.sh status`를 실행하고 `{plan.LIVE}`를 읽는다. 그 숫자가 이 파일보다 우선한다.",
            "2. PC에서는 이 파일을 읽고, 완료 수의 근거 시각을 함께 말한다.",
            "3. `?`와 `확인 안 됨`은 0이 아니다. 모르는 값은 모른다고 말한다.", ""]
    out += ["## 막힌 작업과 할 일", ""]
    trouble = [f"- {a}" for a in (cluster or {}).get("attention", [])] + [f"- {a}" for a in (cluster or {}).get("todo", [])]
    out += trouble or ["- 보고된 것 없음"]
    out += ["", "## 묶음별", ""] + table(grouped(rows, plan.GROUPS))
    open_ = [r for r in rows if r["done"] is not None and r["total"] is not None and r["done"] < r["total"]]
    if open_:
        out += ["", f"## 끝나지 않은 단계 {len(open_)}개", "", "| 단계 | 이름 | 완료/전체 | 남음 | 실패 |", "|---|---|---:|---:|---:|"]
        out += [f"| `{r['id']}` | {r['label']} | {num(r['done'])}/{num(r['total'])} | {num(r['total'] - r['done'])} | "
                f"{num(r['failed'])} |" for r in open_]
    out += ["", f"## push 기록 (최근 {HISTORY_SHOWN}개, 전체는 `docs/progress/history.jsonl`)", "",
            "| 시각 | 계획 | 완료 | 남음 | 실패 | 계획 변화 | 바꾼 내용 |", "|---|---:|---:|---:|---:|---|---|"]
    for h in reversed(history[-HISTORY_SHOWN:]):
        delta = ", ".join(f"{g} {n:+,}" for g, n in (h.get("delta") or {}).items()) or "없음"
        out.append(f"| {h['at']} | {num(h['total'])} | {num(h['done'])} | {num(h['left'])} | {num(h['failed'])} | {delta} | "
                   f"{h['note'].replace('|', '/')} |")
    return "\n".join(out) + "\n"


def compute(root):
    plan = adapter(root)
    rows = plan.plan()
    known = {g for g, _ in plan.GROUPS}
    missing = sorted({r["group"] for r in rows} - known)
    if missing:
        raise SystemExit(f"scripts/progress_plan.py: add a line to GROUPS for {', '.join(missing)}")
    return plan, rows


def sums(rows):
    out = {}
    for r in rows:
        if r.get("total") is not None:
            out[r["group"]] = out.get(r["group"], 0) + r["total"]
    return out


def update(root, note, now=None):
    d = folder(root)
    plan, rows = compute(root)
    old = read_json(d / "plan.json", [])
    a, b = sums(old), sums(rows)
    delta = {g: b.get(g, 0) - a.get(g, 0) for g in dict.fromkeys([*a, *b]) if b.get(g, 0) != a.get(g, 0)} if old else {}
    s = summary(merged(rows, read_json(d / "cluster.json")))
    now = dt.datetime.now(KST).timestamp() if now is None else now
    line = {"at": kst(now), "total": s["total"], "done": s["done"], "left": s["left"], "failed": s["failed"],
            "delta": delta, "note": " ".join(note.split())}
    write(d / "plan.json", json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    d.joinpath("history.jsonl").open("a", encoding="utf-8").write(json.dumps(line, ensure_ascii=False) + "\n")
    write(Path(root) / "PROGRESS.md", render(plan, rows, read_json(d / "cluster.json"), read_lines(d / "history.jsonl")))
    return line


def check(root):
    """Problems as text; empty = the record matches this tree."""
    d = folder(root)
    plan, rows = compute(root)
    out = []
    if read_json(d / "plan.json") != rows:
        out.append("the planned task counts changed since the last update")
    text = render(plan, read_json(d / "plan.json", []), read_json(d / "cluster.json"), read_lines(d / "history.jsonl"))
    try:
        same = (Path(root) / "PROGRESS.md").read_text(encoding="utf-8") == text
    except OSError:
        same = False
    if not same:
        out.append("PROGRESS.md differs from docs/progress/")
    return out


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def pre_push(stdin, remote="origin"):
    """git's pre-push input: <local ref> <local sha> <remote ref> <remote sha>. Checks the pushed commit itself, not the
    working tree, so another session's uncommitted files do not matter."""
    zero, problems = re.compile(r"^0+$"), []
    for line in stdin:
        part = line.split()
        if len(part) != 4 or zero.match(part[1]) or not part[2].startswith("refs/heads/"):
            continue
        sha, base = part[1], part[3]
        if zero.match(base) or git("cat-file", "-e", base).returncode:
            found = git("merge-base", sha, f"{remote}/HEAD")
            base = found.stdout.strip() if found.returncode == 0 else ""
        if base == sha:
            continue
        if base:
            added = git("diff", "--numstat", base, sha, "--", "docs/progress/history.jsonl").stdout.split()
            if not added or added[0] == "0":
                problems.append("this push has no new line in docs/progress/history.jsonl")
        with tempfile.TemporaryDirectory(prefix="progress-") as tmp:
            pack = subprocess.run(["git", "archive", sha, "--", "PROGRESS.md", "docs/progress", "scripts", *adapter().PATHS],
                                  cwd=REPO, capture_output=True)
            if pack.returncode:
                problems.append("PROGRESS.md, docs/progress or a path of progress_plan.PATHS is not in the pushed commit")
                continue
            subprocess.run(["tar", "-x", "-C", tmp], input=pack.stdout, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            run = subprocess.run([sys.executable, str(Path(tmp) / "scripts" / "progress.py"), "check"], cwd=tmp, env=env,
                                 capture_output=True, text=True)
            if run.returncode:
                problems.append((run.stdout + run.stderr).strip()[-600:])
    return problems


FIX = 'run: python3 scripts/progress.py update --note "<what this push changes>"  then commit PROGRESS.md and docs/progress/'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update").add_argument("--note", required=True)
    sub.add_parser("import").add_argument("report")
    sub.add_parser("check")
    sub.add_parser("hook")
    sub.add_parser("pre-push").add_argument("remote", nargs="?", default="origin")
    a = ap.parse_args(argv)
    if a.cmd == "import":
        new = parse_report(Path(a.report).read_text(encoding="utf-8", errors="replace"))
        old = read_json(folder(REPO) / "cluster.json")
        if old and new["at"] < old["at"]:
            raise SystemExit(f"this report ({kst(new['at'])}) is older than the recorded one ({kst(old['at'])})")
        write(folder(REPO) / "cluster.json", json.dumps(dict(new, complete_list=True), ensure_ascii=False, indent=1) + "\n")
        print(f"read {len(new['stages'])} stages of {kst(new['at'])}; next: progress.py update --note ...")
    elif a.cmd == "update":
        line = update(REPO, a.note)
        print(f"PROGRESS.md: planned {num(line['total'])}, done {num(line['done'])}, left {num(line['left'])}, "
              f"failed {num(line['failed'])}")
    elif a.cmd == "hook":
        old = git("config", "core.hooksPath").stdout.strip()
        if old not in ("", ".githooks"):
            raise SystemExit(f"core.hooksPath is already {old}; not changed")
        git("config", "core.hooksPath", ".githooks")
        print("pre-push check is on in this clone")
    else:
        problems = check(REPO) if a.cmd == "check" else pre_push(sys.stdin, a.remote)
        if problems:
            print("progress record: " + "; ".join(problems) + "\n" + FIX, file=sys.stderr)
            return 1
        print("progress record: ok")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.exit(main())
