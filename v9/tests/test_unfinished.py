"""`bash scripts/run.sh report`: the part on unfinished tasks (v9lib/unfinished.py) and the cause notes of the X6 ledger."""
import json
import time

from v9lib import costs, status_view, unfinished
from v9lib.common import item

TID = "olmo_math.v9_x15.s6.bank_sr_t025.abc"


def plan_one(extra=()):
    task = {"kind": "train", "run_id": TID, "horizon": 275}

    def plan(stage):
        if stage == "x15":
            return [item("x15", "olmo_math", "s5.sr.train", "done", task={"kind": "train", "run_id": "finished-run"}),
                    item("x15", "olmo_math", "s6.sr.train", "failed", "failed 2 times, no more automatic retries · last "
                         "error: exit code 134", task=task),
                    item("x15", "olmo_math", "s6.sr.eval", "blocked", "waiting for the X15 sr run"), *extra]
        return []
    return plan


def write_state(root):
    """A training that was started 4 times, saved update 113 and then began every attempt at 113."""
    now = time.time()
    s = root / ".state" / "starts"
    s.mkdir(parents=True)
    (s / f"{TID}.jsonl").write_text("".join(json.dumps({"at": now - 3600 * (40 - 10 * n), "host": f"node{n}", "pid": 100 + n})
                                            + "\n" for n in range(4)))
    run = root / "olmo_math" / "runs" / TID
    for n, (begin, ups) in enumerate([(25, range(26, 101)), (100, range(101, 114)), (113, ()), (113, ())]):
        a = run / "attempts" / f"a{n}"
        a.mkdir(parents=True)
        (a / "updates.jsonl").write_text("".join(json.dumps({"completed_updates": u}) + "\n" for u in ups))
    (run / "manifest.json").write_text(json.dumps({
        "status": "active", "attempts": [{"attempt_id": f"a{n}", "start_update": b} for n, b in enumerate((25, 100, 113, 113))],
        "interruptions": [{"at": "2026-12-20T10:00:00Z", "reason": "stop signal SIGTERM", "resume_from_update": 113}]}))
    f = root / ".state" / "failures"
    f.mkdir(parents=True)
    (f / f"{TID}.json").write_text(json.dumps({"count": 2, "history_count": 6, "auto_retries": [{}, {}, {}], "errors": [
        {"at": "2026-12-20T16:00:00Z", "host": "node3", "error": "exit code 134: a GPU process crashed with SIGABRT · "
         "native: Watchdog caught collective operation timeout: WorkNCCL(SeqNum=35, OpType=ALLREDUCE)"}]}))
    p = root / ".state" / "progress" / TID
    p.mkdir(parents=True)
    (p / "nccl-trace-rank-0").write_text("x")
    logs = root / "logs"
    logs.mkdir()
    other = "[v9] 2026-12-20T01:00:00 node3 stage=x20 cohort=qwen_mbpp task=another-task\n" + "OTHER TASK LINE\n" * 5
    mine = f"[v9] 2026-12-20T02:00:00 node3 stage=x15 cohort=olmo_math task={TID}\n" + "".join(
        f"PROGRESS line {n}\n" for n in range(1, 121)) + "x" * 2000 + "\n"
    (logs / "worker-node3-20261220T010000-103.log").write_text(other + mine + "[v9] x15: task FAILED rc=134\n"
                                                              "[v9] 2026-12-20T09:00:00 node3 stage=x20 cohort=qwen_mbpp "
                                                              "task=later-task\nLATER TASK LINE\n")
    st = root / "olmo_math" / ".multi-node" / "stacks"
    st.mkdir(parents=True)
    (st / f"{TID}-rank0.txt").write_text("== 02:00:01 pid=1 rank=0\n")          # never dumped: not shown
    (st / f"{TID}-rank2.txt").write_text("== 02:00:01 pid=3 rank=2\nCurrent thread 0x1 (most recent call first):\n"
                                         '  File "grader.py", line 840 in compare_single_extraction\n'
                                         '  File "torch_backend.py", line 111 in _rollout\n')


def lines_of(plan):
    out = []
    assert unfinished.render(plan, lambda t: t["run_id"], out=out.append) == 0
    return out


def test_report_names_starts_saved_update_attempts_failure_log_and_stacks(tmp_path, monkeypatch):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    write_state(root)
    out = lines_of(plan_one())
    text = "\n".join(out)
    assert out[0].startswith("unfinished: 2 item(s)") and "blocked 1" in out[0] and "failed 1" in out[0]
    assert f"--- X15 OLMo MATH s6.sr.train · state failed · task {TID}" in text
    assert "starts: 4 (first " in text and "last nodes: node0, node1, node2, node3)" in text
    assert "saved update: 113 of 275 · run status active" in text
    assert "attempts: 4; each started at update: 25, 100, 113, 113" in text
    assert "stop: 2026-12-20T10:00:00Z stop signal SIGTERM" in text
    assert "failures: count 2 under code unrecorded, earlier 6, automatic restarts 3+0" in text
    assert "OpType=ALLREDUCE" in text
    assert "progress folder (newest first): nccl-trace-rank-0 (1 B" in text
    log = [x for x in out if x.startswith("  | ")]
    assert "(last 50 lines of this task):" in text
    assert "  | PROGRESS line 120" in log and "  | PROGRESS line 74" in log and "  | PROGRESS line 72" not in log
    assert "  | [v9] x15: task FAILED rc=134" in log
    assert not any("OTHER TASK" in x or "LATER TASK" in x for x in out)          # only this task's part of the log
    assert max(len(x) for x in out) <= unfinished.LINE_CHARS + 20                # long lines are cut
    assert f"{TID}-rank2.txt (last 4 lines):" in text and "compare_single_extraction" in text
    assert "rank0.txt" not in text
    assert "--- other unfinished items (1; state · starts · reason)" in text
    assert "X15 OLMo MATH s6.sr.eval · blocked · starts 0 · waiting for the X15 sr run" in text
    assert "finished-run" not in text


def test_report_stays_small_with_many_unfinished_tasks(tmp_path, monkeypatch):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    write_state(root)
    s = root / ".state" / "starts"
    extra = []
    for n in range(400):
        tid = f"t{n}"
        extra.append(item("x15", "olmo_math", f"s7.x{n}.train", "ready", task={"kind": "train", "run_id": tid}))
        if n < 100:
            (s / f"{tid}.jsonl").write_text(json.dumps({"at": time.time(), "host": "n", "pid": 1}) + "\n")
    out = lines_of(plan_one(extra))
    assert sum(1 for x in out if x.startswith("--- ") and "· task " in x) == unfinished.DETAIL_TASKS
    assert out[1].startswith("--- X15 OLMo MATH s6.sr.train · state failed")   # a stopped task comes first
    assert any(x == "... and 172 more" for x in out)                            # 402 - 30 in full - 200 in one line
    assert len(out) < 700 and sum(len(x) for x in out) < 120_000


def test_status_word_keeps_its_screen_and_the_report_part_is_separate(tmp_path, monkeypatch, capsys):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    write_state(root)
    assert status_view.main(plan_one(), lambda t: t["run_id"], ["--unfinished"]) == 0
    assert "attempts: 4; each started at update: 25, 100, 113, 113" in capsys.readouterr().out
    assert status_view.main(plan_one(), lambda t: t["run_id"], []) == 0
    assert "each started at update" not in capsys.readouterr().out


def test_ledger_notes_say_why_a_prefix_or_cache_cost_is_unknown(tmp_path):
    from switching.common import atomic_write_json
    folder, bundle = tmp_path / "seed-5", tmp_path / "inputs" / "mbpp-seed-5.json"
    atomic_write_json(tmp_path / "locator.json", {"seeds": {"5": {"folder": str(folder), "input_bundle": str(bundle)},
                                                            "6": {"folder": str(tmp_path / "seed-6")}}})
    assert costs.prefix_why(tmp_path, 6) == "no cost-receipts/shared-prefix folder in the seed run folder"
    assert costs.prefix_why(tmp_path, 7).startswith("no run folder in locator.json")
    d = folder / "cost-receipts" / "shared-prefix"
    d.mkdir(parents=True)
    assert costs.prefix_why(tmp_path, 5) == "cost-receipts/shared-prefix is empty"
    atomic_write_json(d / "a.json", {"id": "a", "phase": "training", "checkpoint": 3, "gpu_count": 4, "state": "finished",
                                     "gpu_seconds": 7200.0, "wall_seconds": 1800.0})
    atomic_write_json(d / "b.json", {"id": "b", "phase": "training", "checkpoint": 4, "gpu_count": 4, "state": "started"})
    why = costs.prefix_why(tmp_path, 5)
    assert why.startswith("1 of 2 recorded phases never finished (an interrupted attempt; its time is unknown; at "
                          "update(s) [4])") and why.endswith("finished phases sum to 2.00 GPU-h, a lower bound")
    from switching.cluster import prefix_cost_from_receipts
    assert prefix_cost_from_receipts(tmp_path, 5) is None      # the rule is unchanged: an interrupted timer is unknown

    assert costs.cache_why({"status": "no cost-summary.json (cache built without receipts)"}) == \
        "no cost-summary.json (cache built without receipts)"
    summary = bundle.with_suffix(".cache") / "cost-summary.json"
    summary.parent.mkdir(parents=True)
    atomic_write_json(summary, {"complete": False, "candidate_count": 400, "measured_prompts": 380,
                                "unfinished_phases": [{"id": "p"}],
                                "counts": {f"cache_generation.candidate:c{n}": 1 for n in range(380)},
                                "invocations": {"complete": False, "recorded_phases": 3, "total_gpu_seconds": None,
                                                "unfinished_phases": [{"id": "s"}],
                                                "known_gpu_seconds": {"session_gpu_seconds": 36000.0}}})
    from switching.cluster import cache_cost_from_receipts
    detail = {}
    assert cache_cost_from_receipts(tmp_path, 5, detail) is None and detail["status"] == "incomplete receipts"
    assert costs.cache_why(detail) == (
        "incomplete receipts: 1 generation phase(s) never finished; 1 of 3 invocation(s) never finished (interrupted; "
        "their time is unknown); finished phases cover 380 of 400 candidates (380 prompts metered); finished "
        "invocations sum to 10.00 GPU-h, a lower bound")


def test_report_file_has_the_unfinished_part_between_status_and_tables(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    v9 = Path(__file__).resolve().parents[1]
    here = tmp_path / "code" / "v9"
    here.mkdir(parents=True)
    shutil.copy(v9 / "export_text.sh", here / "export_text.sh")
    (here / "run.sh").write_text('case "$*" in\n  collect) echo collected;;\n  "status --unfinished") echo "--- X15 task t1"; '
                                 'echo "===== not a table header";;\n  status) echo STATUS-SCREEN;;\n  *) exit 9;;\nesac\n')
    root = tmp_path / "v9root"
    (root / "paper").mkdir(parents=True)
    (root / "paper" / "x15_scale.txt").write_text("# note\n" + "-" * 40 + "\nArm | Mean\n" + "-" * 40 + "\nsr | pending\n")
    out = tmp_path / "out"
    env = dict(os.environ, V9_ROOT=str(root), V9_EXPORT_OUT=str(out), OM_WORK=str(tmp_path / "work"))
    r = subprocess.run(["sh", str(here / "export_text.sh")], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    (path,) = out.glob("*.txt")
    text = path.read_text()
    at = [text.index(x) for x in ("===== STATUS =====\nSTATUS-SCREEN", "===== UNFINISHED TASKS (starts, saved update",
                                  "--- X15 task t1", "===== FILE paper/x15_scale.txt ", "===== END =====")]
    assert at == sorted(at)
    sys.path.insert(0, str(v9))
    import make_tex
    tables = make_tex.tables_from(path)       # the PC side still reads the tables of this file, and only them
    assert list(tables) == ["x15_scale"] and "sr | pending" in tables["x15_scale"] and "t1" not in tables["x15_scale"]


def test_report_says_where_each_rank_was(tmp_path, monkeypatch):
    """12-21 X15 SR: rank 0 in the gradient all-reduce, the others before it; the report shows each rank's last record."""
    import json as _json
    from v9lib import unfinished as u
    monkeypatch.setattr(u.env, "v9_root", lambda: tmp_path)
    d = tmp_path / ".state" / "progress" / "t1"
    d.mkdir(parents=True)
    (d / "rank-0.json").write_text(_json.dumps({"stage": "policy_update", "updated": 1766300000.0}))
    (d / "rank-1.json").write_text(_json.dumps({"stage": "rollout", "updated": 1766290000.0, "prompt": "math-123",
                                                "responses": 8}))
    (d / "rank-10.json").write_text("not json")
    rows = u.rank_progress("t1")
    assert rows[0].startswith("rank-0: policy_update at ")
    assert rows[1].startswith("rank-1: rollout at ") and "prompt=math-123" in rows[1]
    assert len(rows) == 2
