"""`sh v9/run.sh status`: running tasks from worker records, failures first, waiting reasons per cohort."""
import json
import os
import socket
import time

from v9lib import status_view
from v9lib.common import item


def fake_plan(running_tid):
    def plan(stage):
        if stage == "freeze-tau":
            return [item("freeze-tau", "olmo_math", "tau", "done", "tau=75 basis=budget")]
        if stage == "collect":
            return [item("collect", "all", "files", "ready", "not written yet")]
        if stage == "x1":
            return [item("x1", "olmo_math", "s5.staged", "done"),
                    item("x1", "qwen_mbpp", "s5.staged", "blocked", "waiting for V8 eval-final"),
                    item("x1", "qwen_mbpp", "s6.staged", "blocked", "waiting for V8 eval-final"),
                    item("x1", "llama_math", "s5.on.train", "ready", task={"run_id": running_tid}),
                    item("x1", "llama_math", "s6.on.train", "ready", task={"run_id": "llama-s6"}),
                    item("x1", "llama_mbpp", "s5.on.train", "failed", "failed 2 times, no more automatic retries · last error: "
                         "exit code 1", task={"run_id": "llama-mbpp-s5"})]
        return []
    return plan


def render(plan, full=True):
    """--full screen (detail sections); full=False is the default `status` screen."""
    lines = []
    status_view.render(plan, lambda t: t["run_id"], out=lines.append, full=full)
    return "\n".join(lines)


def test_status_follows_the_v8_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    log = tmp_path / "worker.log"
    log.write_text("[v9] start\nupdate 120/275 reward 0.41\n")
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "llama-s5.json").write_text(json.dumps(dict(task_id="llama-s5", host=socket.gethostname(), pid=os.getpid(),
                                                     started_at=time.time() - 3700, log=str(log))))
    text = render(fake_plan("llama-s5"))
    order = ["V9 status · ", "this node (", " time left", " experiments", "X1 Staged vs SR vs Alignment at 275: not finished",
             "by seed and arm", " nodes: 1 live — 1 working"]
    at = [text.index(x) for x in order]
    assert at == sorted(at), at
    assert "tau · frozen · tau=75" in text
    assert "X1 Staged vs SR vs Alignment at 275 · 16% of the work done · 1 node working on it" in text
    assert "Llama MATH  done 0 of 2 · 1 running · 1 can start" in text
    assert "STOPPED — needs you (1):" in text and "Llama MBPP s5.on.train: failed 2 times" in text
    assert "→ fix the cause, then run `sh v9/run.sh retry-failed` on one node" in text
    assert "running now (1):" in text and "Llama MATH s5.on.train · on " in text and "for 1h01m" in text
    assert "update 120/275 reward 0.41" in text
    assert "can start now (1): the next free node takes Llama MATH s6.on.train" in text
    assert "waiting for V8 eval-final (2): Qwen MBPP s5.staged, Qwen MBPP s6.staged" in text
    assert "Llama MATH X1 by seed and arm" in text and "▶" in text and "FAIL" in text


def test_dead_worker_record_is_not_counted_as_running(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "llama-s5.json").write_text(json.dumps(dict(task_id="llama-s5", host=socket.gethostname(), pid=2**22 + 12345,
                                                     started_at=time.time() - 9000, log=str(tmp_path / "gone.log"))))
    text = render(fake_plan("llama-s5"))
    assert "this node (" in text and "no V9 task here" in text
    assert "possibly stopped: Llama MATH s5.on.train" in text and "can start now (2)" in text
    assert "nodes: 0 live" in text


def test_tau_not_frozen_says_what_happens(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    def plan(stage):
        if stage == "freeze-tau":
            return [item("freeze-tau", "olmo_math", "tau", "ready", "olmo_math bank complete; run freeze-tau")]
        return [item(stage, "olmo_math", "all", "blocked", "tau is not frozen yet (stage freeze-tau runs first)")]
    text = render(plan)
    assert "tau · NOT FROZEN yet · the first `sh v9/run.sh` freezes it" in text


def test_split_key():
    assert status_view.split_key("s5.on.train") == ("s5", "on", "train")
    assert status_view.split_key("s5.switch050@B") == ("s5", "switch050@B", "")
    assert status_view.split_key("all") == ("", "all", "")
    assert status_view.split_key("s10.prefix") == ("s10", "prefix", "")


def _worker_log(root, host, pid, lines):
    d = root / "logs";d.mkdir(parents=True, exist_ok=True)
    p = d / f"worker-{host}-20261123T210000-{pid}.log"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_working_node_is_found_from_its_worker_log_without_a_record(tmp_path, monkeypatch):
    root = tmp_path / "v9";monkeypatch.setenv("V9_ROOT", str(root))
    started = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 3700))
    _worker_log(root, "run371000-v9-s01-1123-21-00-00", 812, [
        "[v9] worker start host=run371000-v9-s01-1123-21-00-00 stages=freeze-tau,x1",
        f"[v9] {started} run371000-v9-s01-1123-21-00-00 stage=x1 cohort=llama_math task=llama-s5",
        "[13:01:00] Llama / MATH | update 100/275 | reward 0.40",
        "[14:02:11] Llama / MATH | update 120/275 | reward 0.41"])
    _worker_log(root, "run371001-v9-s02", 90, [
        "[v9] worker start host=run371001-v9-s02 stages=freeze-tau,x1",
        f"[v9] {started} run371001-v9-s02 stage=x1 cohort=llama_math task=llama-s6",
        "[v9] x1: task llama-s6 FAILED rc=1 (attempt kept; rerunning resumes)"])
    _worker_log(root, "run371002-v9-s03", 91, [
        "[v9] worker start host=run371002-v9-s03 stages=freeze-tau,x1", "[v9] nothing more is ready on this node"])
    text = render(fake_plan("llama-s5"))
    assert "Llama MATH s5.on.train · on run371000-v9-s01-1123-21-00-00 · for 1h01m · update 120 of 275" in text
    assert "nodes: 2 live — 1 working, 1 idle" in text
    assert "run371000-v9-s01-1123-21-00-00     working  X1  Llama MATH s5.on.train" in text
    assert "run371001-v9-s02" in text and "run371002-v9-s03" not in text


def test_old_silent_log_is_not_a_live_node(tmp_path, monkeypatch):
    root = tmp_path / "v9";monkeypatch.setenv("V9_ROOT", str(root))
    p = _worker_log(root, "run1", 5, ["[v9] 2026-11-23T01:00:00 run1 stage=x1 cohort=llama_math task=llama-s5"])
    old = time.time() - status_view.STALE_SECONDS - 60;os.utime(p, (old, old))
    text = render(fake_plan("llama-s5"))
    assert "running now (1)" not in text and "nodes: 0 live" in text


def _beat(root, host, pid, **fields):
    d = root / ".state" / "workers";d.mkdir(parents=True, exist_ok=True)
    (d / f"{host}-{pid}.json").write_text(json.dumps(dict(host=host, pid=pid, at=time.time(), **fields)))


def test_nodes_come_from_heartbeats_with_why_idle(tmp_path, monkeypatch):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    log = tmp_path / "w.log";log.write_text("update 50/275\n")
    _beat(root, "node-a", 11, state="working", task_id="llama-s5", stage="x1", cohort="llama_math",
          task_started=time.time() - 600, log=str(log))
    _beat(root, "node-b", 12, state="waiting", doing="2 task(s) wait for V8 results; V8 workers are live on qwen_mbpp")
    old = root / ".state" / "workers" / "node-c-13.json"
    old.write_text(json.dumps(dict(host="node-c", pid=13, at=time.time() - 3600, state="working", task_id="x")))
    text = render(fake_plan("llama-s5"))
    assert " nodes: 2 live — 1 working, 1 idle — why: 2 task(s) wait for V8 results" in text
    assert "node-a" in text and "working" in text and "Llama MATH s5.on.train" in text
    assert "node-b" in text and "waiting  2 task(s) wait for V8 results" in text
    assert "node-c" not in text                      # heartbeat older than 5 min: not live
    assert "screen counts disagree" not in text


def test_time_left_from_finished_task_times(tmp_path, monkeypatch):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    d = root / ".state" / "done-times";d.mkdir(parents=True)
    for n, sec in enumerate((3600, 7200, 5400)):
        (d / f"t{n}.json").write_text(json.dumps(dict(stage="x1", cohort="llama_math", seconds=sec)))
    text = render(fake_plan("nothing-running"))
    # x1 not done: llama s5, s6 ready (2 x median 1.5 h) + qwen 2 blocked + 1 failed at the stage median
    assert "X1 Staged vs SR vs Alignment at 275: about 7h30m left, done around" in text
    assert "All experiments: about 7h30m left" in text


def test_time_left_unknown_without_measured_tasks(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    text = render(fake_plan("nothing-running"))
    assert "unknown — no finished V9 task of this stage measured yet" in text
    assert "All experiments: unknown until X1 can start and has a measured task time" in text


def test_screen_counts_check_reports_disagreement():
    items = [dict(stage="x1", state="done"), dict(stage="x1", state="ready")]
    assert status_view.check_screen({"x1": items}, items, [], {"x1": (2, {"done": 1, "ready": 1})}) == []
    bad = status_view.check_screen({"x1": items}, items, [], {"x1": (3, {"done": 2})})
    assert any("total 3 on screen, 2 tasks" in b for b in bad) and any("done 2 on screen, 1 tasks" in b for b in bad)


def test_stage_that_only_waits_has_no_time(tmp_path, monkeypatch):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    d = root / ".state" / "done-times";d.mkdir(parents=True)
    (d / "t.json").write_text(json.dumps(dict(stage="x1", cohort="qwen_mbpp", seconds=600)))
    plan = lambda stage: [item("x1", "qwen_mbpp", "s5.staged", "blocked", "waiting for V8 eval-final")] if stage == "x1" else []
    text = render(plan)
    assert "X1 Staged vs SR vs Alignment at 275: unknown — no task of this stage can start now (1 wait for V8 results)" in text
    assert "0m left" not in text


def test_ready_task_that_crashed_before_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    note = ("failed 1 time(s); the next free node retries it from its checkpoint (attempt 2 of 2) · last error: exit code "
            "139: a GPU process crashed with SIGSEGV; torchrun then stopped the other ranks")

    def plan(stage):
        if stage == "x3":
            return [item("x3", "olmo_math", "s9.alignment.train", "ready", task={"run_id": "h-s9"}, retry_note=note)]
        return fake_plan("none")(stage)
    text = render(plan)
    assert "failed, restart by themselves (1):" in text
    assert "OLMo MATH s9.alignment.train: failed 1 time(s)" in text and "SIGSEGV" in text
    assert "1 restart by themselves" in text and "retry" in text


def test_default_screen_ends_with_table_and_box_and_adds_up(tmp_path, monkeypatch):
    """Default screen (REVISIONS 1-3): title, needs attention, nodes line, stage table, box as the last 2 lines."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    log = tmp_path / "worker.log"
    log.write_text("[v9] start\nupdate 120/275 reward 0.41\n")
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "llama-s5.json").write_text(json.dumps(dict(task_id="llama-s5", host="n01", pid=os.getpid(),
                                                     started_at=time.time() - 3700, log=str(log))))
    lines = render(fake_plan("llama-s5"), full=False).splitlines()
    assert lines[0].startswith("offpolicy-misranking V9 status · code ") and lines[0].endswith(" KST")
    assert lines[-2] == "┃ LEFT 5 of 6   RUNNING 1   DONE 1   FAILED 1   WAITING 3", lines[-2]
    assert lines[-1].startswith("┃ finish unknown (") and lines[-1].endswith("· 1 node, 4 GPUs working"), lines[-1]
    answer = [x for x in lines if x.startswith("┃ ANSWER ")]   # what an agent repeats: right above the box
    assert lines[-2 - len(answer):-2] == answer and answer[0].startswith("┃ ANSWER progress 1 of 6 experiments done (16%)")
    assert answer[1] == "┃ ANSWER nodes 1 allocated (n01) · 1 working, 0 idle · 4 GPUs"
    lines = [x for x in lines if x not in answer]
    assert lines[-3] == ""
    total = lines[-4]
    assert total.split()[:5] == ["total", "1/6", "1", "5", "1"], total
    head = next(i for i, ln in enumerate(lines) if ln.startswith(" experiments "))
    assert lines[head + 1].startswith(" X1 Staged vs SR vs Alignment at…") and "1/6" in lines[head + 1]
    assert lines[head - 3] == " nodes 1 working"
    assert lines[head - 2] == "   n01   1 task running: X1 (Llama MATH s5.on.train)"   # what each node holds
    att = lines.index(" needs attention (1 task)")
    assert lines[att + 1].startswith("   Llama MBPP s5.on.train · - · STOPPED · exit code 1"), lines[att + 1]
    text = "\n".join(lines)
    for gone in ("this node (", " time left", "running now", "by seed and arm", "nodes: ", "does not add up"):
        assert gone not in text, gone
    full = render(fake_plan("llama-s5")).splitlines()
    assert full[-2:-1] == lines[-2:-1] and "running now (1):" in "\n".join(full) and full[2].startswith("counts: one = ") and full[3].startswith("this node (")


def test_worker_on_a_task_id_this_checkout_does_not_plan_counts_as_running(tmp_path, monkeypatch):
    """12-15: nodes ran V9 tasks under task ids of another code version and the box said RUNNING 0. Same stage,
    cohort and key: that planned task runs. Nothing planned like it: a row of its own, still RUNNING."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    log = tmp_path / "worker.log"
    log.write_text("[v9] start\n")
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "llama-s5-oldhash.json").write_text(json.dumps(dict(
        task_id="llama-s5-oldhash", stage="x1", cohort="llama_math", key="s5.on.train", host="n01", pid=os.getpid(),
        started_at=time.time() - 3700, log=str(log))))
    lines = render(fake_plan("llama-s5"), full=False).splitlines()
    assert lines[-2] == "┃ LEFT 5 of 6   RUNNING 1   DONE 1   FAILED 1   WAITING 3", lines[-2]
    (d / "llama-s5-oldhash.json").unlink()
    (d / "x9-task.json").write_text(json.dumps(dict(
        task_id="x9-task", stage="x9", cohort="llama_math", key="s5", host="n02", pid=os.getpid(),
        started_at=time.time() - 3700, log=str(log))))
    lines = render(fake_plan("llama-s5"), full=False).splitlines()
    assert lines[-2] == "┃ LEFT 6 of 7   RUNNING 1   DONE 1   FAILED 1   WAITING 4", lines[-2]
    assert any(ln.startswith(" other code version (git pull)") for ln in lines)
    assert "does not add up" not in "\n".join(lines)


def test_default_screen_says_how_to_start_when_nothing_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    lines = render(fake_plan("nobody"), full=False).splitlines()
    assert lines[-2] == "┃ LEFT 5 of 6   RUNNING 0   DONE 1   FAILED 1   WAITING 4"
    assert lines[-1] == "┃ no node is working · start: sh v9/run.sh on every 4xH100 node"


def test_default_screen_stays_short_with_50_nodes_and_400_tasks(tmp_path, monkeypatch):
    """REVISION 2: 50 nodes x 8 running tasks, 30 failures with 3 errors -> one nodes line, grouped errors, <= 30 lines."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    beats = tmp_path / "v9" / ".state" / "workers";beats.mkdir(parents=True)
    log = tmp_path / "w.log";log.write_text("update 10/275\n")
    now = time.time()
    for n in range(1, 54):
        for k in range(8 if n <= 50 else 1):
            tid = f"t{n:02d}-{k}"
            rec = dict(host=f"n{n:02d}", pid=1000 + k, at=now, state="working" if n <= 50 else "waiting", log=str(log),
                       doing="waiting for V8 results")
            if n <= 50:
                rec.update(task_id=tid, stage="x1", cohort="olmo_math", task_started=now - 600)
            (beats / f"n{n:02d}-{k}.json").write_text(json.dumps(rec))
    errors = ["exit code 1", "CUDA out of memory", "SIGSEGV in nccl"]

    def plan(stage):
        if stage == "freeze-tau":
            return [item("freeze-tau", "olmo_math", "tau", "done", "tau=75")]
        if stage not in ("x1", "x2", "x3"):
            return []
        out = []
        if stage == "x1":
            out += [item("x1", "olmo_math", f"s{n}.k{k}", "ready", task={"run_id": f"t{n:02d}-{k}"})
                    for n in range(1, 51) for k in range(8)]
            out += [item("x1", "qwen_math", f"s{j}.staged", "failed", f"failed 2 times, no more automatic retries · "
                         f"last error: {errors[j % 3]}") for j in range(30)]
        out += [item(stage, "llama_math", f"s{j}.on", "done") for j in range(20)]
        out += [item(stage, "llama_mbpp", f"s{j}.on", "blocked", "waiting for V8 eval-final") for j in range(10)]
        return out
    lines = render(plan, full=False).splitlines()
    assert len(lines) <= 30 + 21, "\n".join(lines)   # + one line per working node (at most 20) and "+N more"
    assert lines[-2] == "┃ LEFT 460 of 520   RUNNING 400   DONE 60   FAILED 30   WAITING 30", lines[-2]
    assert lines[-1].endswith("· 50 nodes, 1,600 GPUs working"), lines[-1]
    assert " nodes 50 working · 3 idle (n51, n52, n53)" in lines
    assert "   10 tasks STOPPED · exit code 1" in lines and "   10 tasks STOPPED · CUDA out of memory" in lines
    assert not any("s5.k3" in ln for ln in lines)   # no per-task running list


def test_record_of_a_gone_node_is_not_shown_as_hung(tmp_path, monkeypatch):
    """12-15: 37 nodes killed a day earlier stayed on the screen as 'hung' and 'silent'. A running record whose log
    is silent for more than GONE_SECONDS is a node that is gone: not hung, not silent; the task can start."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    log = tmp_path / "worker.log"
    log.write_text("[v9] start\n")
    old = time.time() - status_view.GONE_SECONDS - 60
    os.utime(log, (old, old))
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "llama-s5.json").write_text(json.dumps(dict(task_id="llama-s5", host="gone1", pid=1, started_at=old,
                                                     log=str(log))))
    text = render(fake_plan("llama-s5"), full=False)
    assert "hung" not in text and "silent" not in text and "gone1" not in text


def test_failure_text_keeps_the_last_python_error_line():
    from v9lib import orchestrate as o
    for line, want in (("Traceback (most recent call last):", None),
                       ("[rank0]: FileNotFoundError: [Errno 2] No such file: 'bench_data/x.parquet'",
                        "FileNotFoundError: [Errno 2] No such file: 'bench_data/x.parquet'"),
                       ("ValueError: bad gold answer", "ValueError: bad gold answer")):
        m = o.ERROR_LINE.match(line)
        assert (m.group(1) if m else None) == want
    o.CRASH.update(why=None, error="ValueError: bad gold answer")
    assert o.failure_text(1) == "exit code 1 · ValueError: bad gold answer"
    o.CRASH.update(error=None)


def test_one_task_planned_twice_is_counted_once(tmp_path, monkeypatch):
    """X27/X24 curves: a staged arm's updates up to tau evaluate the source arm's snapshot (same task id)."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    log = tmp_path / "worker.log"
    log.write_text("[v9] start\n")
    d = status_view.running_dir();d.mkdir(parents=True)
    (d / "ev-u025.json").write_text(json.dumps(dict(task_id="ev-u025", host=socket.gethostname(), pid=os.getpid(),
                                                    started_at=time.time() - 60, log=str(log))))

    def plan(stage):
        if stage != "x27":
            return []
        return [item("x27", "olmo_math", "s5.sr0.u025.eval", "ready", task={"run_id": "ev-u025"}),
                item("x27", "olmo_math", "s5.sr0_then_alignment.u025.eval", "ready", task={"run_id": "ev-u025"}),
                item("x27", "olmo_math", "s5.sr0.u050.eval", "ready", task={"run_id": "ev-u050"})]
    text = render(plan)
    assert "running now (1):" in text and "running now (2)" not in text
    assert "not finished 2 of 2" in text
    assert "sr0_then_alignment.u025" in text  # still drawn in the seed x arm grid
    items, _, _ = status_view.collect_items(plan, lambda t: t["run_id"])
    assert [bool(i.get("alias")) for i in items] == [False, True, False]


def v10_plan(**stages):
    """X1 and E2 finished; the other stages as given ({stage: [items]})."""
    base = {"freeze-tau": [item("freeze-tau", "olmo_math", "tau", "done", "tau=75")],
            "x1": [item("x1", "olmo_math", "s5.staged", "done")],
            "e2": [item("e2", "olmo_math", "s5.seq.train", "done")]}
    base.update({k.replace("_", "-"): v for k, v in stages.items()})
    return lambda stage: base.get(stage, [])


def closed(cohort):
    return item("e4", cohort, "all", "blocked", "not needed: the statistic never passed the mirrored rule", gate="closed")


def test_closed_gate_is_not_work_that_is_left(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    plan = v10_plan(e4=[closed("olmo_math"), closed("qwen_math")])
    short, full = render(plan, full=False), render(plan)
    for text in (short, full):
        assert "LEFT 0 of 2" in text and "ALL DONE 2 of 2" in text and "no node is working" not in text
        assert "✗" not in text
    assert "not needed, in no count (2)" in full
    assert "E4 OLMo MATH, E4 Qwen MATH: not needed: the statistic never passed" in full
    from v9lib import unfinished
    lines = []
    unfinished.render(plan, lambda t: t["run_id"], out=lines.append)
    assert "not needed" not in "\n".join(lines)      # the unfinished-task part of the report leaves them out too
    # a gate that is still open or undecided, and the runs of an open one, are counted as before
    waiting = item("e4", "olmo_math", "all", "blocked", "waiting for the e1 reverse probe", gate="wait")
    text = render(v10_plan(e4=[waiting, closed("qwen_math")]), full=False)
    assert "LEFT 1 of 3" in text and "ALL DONE" not in text


def test_box_does_not_ask_for_a_start_when_nothing_can_start(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    gemma = item("e2", "gemma_math", "all", "blocked", "Gemma plan not found: /x")
    say = "no node is working · start: nothing can start now, 1 task waits (why: status --full)"
    ask = "no node is working · start: sh v9/run.sh on every 4xH100 node"
    for full in (False, True):
        text = render(v10_plan(e2=[gemma]), full=full)
        assert say in text and ask not in text and "LEFT 1 of 2" in text
    assert "command on every 4xH100 node" not in render(v10_plan(e2=[gemma]))
    # anything a worker could do keeps the start command: a ready or failed task, a tau to freeze, an unplanned stage
    ready = item("e2", "olmo_math", "s6.seq.train", "ready", task={"run_id": "r6"})
    failed = item("e2", "olmo_math", "s6.seq.train", "failed", "failed 2 times", task={"run_id": "r6"})
    tau = [item("freeze-tau", "olmo_math", "tau", "ready", "not frozen")]
    for plan in (v10_plan(e2=[gemma, ready]), v10_plan(e2=[gemma, failed]), v10_plan(e2=[gemma], freeze_tau=tau)):
        assert ask in render(plan, full=False)

    def broken(stage):
        if stage == "e3":
            raise RuntimeError("x")
        return v10_plan(e2=[gemma])(stage)
    assert ask in render(broken, full=False)
