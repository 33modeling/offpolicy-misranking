"""V9 worker: waits while work can still open up, restarts stopped tasks by itself when nothing else is left."""
import os
import json
import time

from v9lib import orchestrate
from v9lib.common import item


def test_waits_while_another_node_works(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"));monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    d = tmp_path / "v9" / ".state" / "workers";d.mkdir(parents=True)
    (d / "other-1.json").write_text(json.dumps(dict(host="other", pid=1, at=time.time(), state="working", task_id="t")))
    blocked = [item("x2", "olmo_math", "s5.sr@B", "blocked", "waiting for x1")]
    assert "other node(s) run V9 tasks: other" in orchestrate.wait_reason(blocked)
    (d / "other-1.json").write_text(json.dumps(dict(host="other", pid=1, at=time.time() - 900, state="working")))
    assert orchestrate.wait_reason(blocked) is None            # stale heartbeat: nothing can open up
    assert orchestrate.wait_reason([item("x1", "olmo_math", "s5", "done")]) is None


def test_waits_for_live_v8_results(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"));monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    blocked = [item("x1", "qwen_mbpp", "s5.staged", "blocked", "waiting for V8 eval-final")]
    assert orchestrate.wait_reason(blocked) is None
    w = tmp_path / "v8" / "qwen_mbpp" / ".multi-node" / "workers";w.mkdir(parents=True)
    (w / "n.json").write_text("{}")
    assert "V8 workers are live on qwen_mbpp" in orchestrate.wait_reason(blocked)


def test_auto_retry_at_most_three_times(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setattr(orchestrate, "AUTO_RETRIES", 3)
    for _ in range(2):
        orchestrate.record_failure("t1", "exit code 1")
    it = item("x1", "llama_math", "s5.on.train", "failed", "x", task={"run_id": "t1"})
    for n in range(3):
        assert orchestrate.auto_retry([it]) == ["t1"]
        assert orchestrate.failures("t1")["count"] == 0
        for _ in range(2):
            orchestrate.record_failure("t1", "exit code 1")
    assert orchestrate.auto_retry([it]) == []
    f = orchestrate.failures("t1")
    assert len(f["auto_retries"]) == 3 and f["count"] == 2 and len(f["errors"]) == 8


def test_heartbeat_file_written_and_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    b = orchestrate.Beat();b.start()
    b.set(state="working", task_id="t9", stage="x3", cohort="olmo_math", task_started=time.time())
    rec = json.loads(b.path.read_text())
    assert rec["state"] == "working" and rec["task_id"] == "t9" and rec["at"] > time.time() - 5
    b.set(state="waiting", doing="why")
    assert "task_id" not in json.loads(b.path.read_text())
    b.close()
    assert not b.path.exists()


def test_random_tasks_run_after_every_other_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"));monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    done, order = set(), []
    plans = {"x1": [("x1.rand", True), ("x1.staged", False)], "x2": [("x2.a", False)]}

    def plan(stage):
        return [item(stage, "olmo_math", tid, "done" if tid in done else "ready", task={"run_id": tid},
                     **({"late": True} if late else {})) for tid, late in plans.get(stage, [])]

    def launch(stage, it):
        order.append(it["task"]["run_id"]);done.add(it["task"]["run_id"])
        return 0
    monkeypatch.setattr(orchestrate, "plan", plan);monkeypatch.setattr(orchestrate, "launch", launch)
    orchestrate.work(["x1", "x2"])
    assert order == ["x1.staged", "x2.a", "x1.rand"]


def test_rank_crash_is_a_failure_even_when_rank0_wrote_75():
    from v9lib import orchestrate as o
    line = "  traceback : Signal 11 (SIGSEGV) received by PID 620590"
    crashes = [o.RANK_SIGNAL.search(line).group(2)]
    assert crashes == ["SIGSEGV"]
    rc, why = o.classify_exit(1, 75, crashes, stopping=False)
    assert rc == 139 and "SIGSEGV" in why
    # the worker itself was asked to stop: stays resumable
    assert o.classify_exit(1, 75, crashes, stopping=True) == (75, None)
    # pod shutdown (SIGTERM from outside) stays resumable
    assert o.classify_exit(1, 75, ["SIGTERM"], stopping=False) == (75, None)
    # OOM killer is a failure
    assert o.classify_exit(1, None, ["SIGKILL"], stopping=False)[0] == 137
    assert o.classify_exit(0, None, [], stopping=False) == (0, None)
    assert o.classify_exit(1, None, [], stopping=False) == (1, None)
    o.CRASH["why"] = why
    assert o.failure_text(139).startswith("exit code 139: a GPU process crashed with SIGSEGV")
    o.CRASH["why"] = None


def test_crash_place_reads_this_attempts_fault_dump(tmp_path):
    import hashlib
    from v9lib import orchestrate as o
    key = hashlib.sha256(b"tokA").hexdigest()[:24]
    other = hashlib.sha256(b"tokB").hexdigest()[:24]
    (tmp_path / f"native-fault-rank-1-{other}.log").write_text("Fatal Python error: Aborted\n")
    assert o.crash_place(tmp_path, "tokA") is None          # another attempt's dump is not this crash
    (tmp_path / f"native-fault-rank-1-{key}.log").write_text(
        "V8 native fault context {}\nFatal Python error: Segmentation fault\n\nCurrent thread 0x1 (most recent call first):\n"
        '  File "/v/site-packages/torch/nn/functional.py", line 10 in linear\n')
    assert o.crash_place(tmp_path, "tokA").startswith("rank 1 Segmentation fault in linear (torch/nn/functional.py:10)")


def test_child_applies_the_v8_entry_fixes(tmp_path, monkeypatch):
    import os
    import child
    monkeypatch.setenv("V8_FAILURE_TOKEN", "t")
    monkeypatch.delenv("SRGC_PROGRESS_DIR", raising=False)
    monkeypatch.delenv("V8_PERIODIC_STACK_DUMP", raising=False)
    done = child.v8_entry_fixes(tmp_path, "task1", repairs=False)
    assert "periodic-stack-dump-off" in done and os.environ["V8_STACK_DUMP_SECONDS"] == "0"
    assert list((tmp_path / ".state" / "progress" / "task1").glob("native-fault-rank-0-*.log"))
    import cluster_child
    assert cluster_child.install_diagnostics._v9_fixed


def test_every_stop_signal_is_a_resumable_stop(monkeypatch):
    """SIGTERM, SIGINT and SIGHUP all go to the handler that stops the child and exits 75 (none kills the worker)."""
    import signal
    from v9lib import orchestrate as o

    class NoBeat:
        def start(self):
            pass

        def close(self):
            pass
    seen = {}
    monkeypatch.setattr(o, "Beat", NoBeat)
    monkeypatch.setattr(o, "_main_work", lambda word, stages: seen.update(
        {n: signal.getsignal(getattr(signal, n)) for n in o.STOP_SIGNALS}) or 0)
    saved = {n: signal.getsignal(getattr(signal, n)) for n in o.STOP_SIGNALS}
    try:
        assert o.main(["collect"]) == 0
    finally:
        for n, h in saved.items():
            signal.signal(getattr(signal, n), h)
    assert set(seen) == {"SIGTERM", "SIGINT", "SIGHUP"}
    assert all(h is o._on_signal for h in seen.values()), seen


def test_native_abort_cause_is_kept_in_the_failure_text():
    """12-21: a SIGABRT in a thread with no Python frame left no cause in the failure record."""
    from v9lib import orchestrate as o
    lines = ["[rank0]: step 112\n",
             "terminate called after throwing an instance of 'c10::DistBackendError'\n",
             "  what():  [PG ID 0 PG GUID 0 Rank 0] NCCL error: unhandled system error, NCCL version 2.21.5\n",
             "[rank0]:[W] ProcessGroupNCCL.cpp: something\n",
             "traceback : Signal 6 (SIGABRT) received by PID 1234\n"]
    native = [x.strip() for x in lines if o.NATIVE_LINE.search(x)][:3]
    assert native[0].startswith("terminate called") and "NCCL error: unhandled system error" in native[1]
    crashes = [o.RANK_SIGNAL.search(lines[-1]).group(2)]
    rc, why = o.classify_exit(1, None, crashes, stopping=False)
    o.CRASH.update(why=why, error=None, native=" / ".join(native))
    text = o.failure_text(rc)
    assert text.startswith("exit code 134: a GPU process crashed with SIGABRT") and "native: terminate called" in text
    o.CRASH.update(why=None, error=None, native=None)
    assert not o.NATIVE_LINE.search("[rank0]: update 12 reward 0.31\n")


def test_watchdog_timeout_asks_every_rank_for_its_stacks(tmp_path):
    """12-21: ranks 1-3 were stuck outside NCCL for 6 h and nothing said where; on the watchdog line the worker
    sends SIGUSR1 to the rank processes (never to torchrun)."""
    import subprocess
    import sys
    import time
    from v9lib import orchestrate as o
    assert o.WATCHDOG_TIMEOUT.search("[rank0]:[E] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=35)")
    child = ("import faulthandler,signal,sys,time;f=open(sys.argv[1],'w');"
             "faulthandler.register(signal.SIGUSR1,file=f,all_threads=True);time.sleep(30)")
    parent = ("import subprocess,sys,time;ps=[subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]+str(k)])"
              " for k in range(2)];time.sleep(30)")
    p = subprocess.Popen([sys.executable, "-c", parent, child, str(tmp_path / "rank")])
    try:
        for _ in range(100):
            if len(o.child_pids(p.pid)) == 2:
                break
            time.sleep(0.05)
        time.sleep(0.5)
        sent = o.dump_rank_stacks(p.pid)
        assert len(sent) == 2 and p.pid not in sent and p.poll() is None
        for _ in range(100):
            if all((tmp_path / f"rank{k}").is_file() and "most recent call first" in (tmp_path / f"rank{k}").read_text() for k in range(2)):
                break
            time.sleep(0.05)
        assert all("most recent call first" in (tmp_path / f"rank{k}").read_text() for k in range(2))
    finally:
        for pid in o.child_pids(p.pid):
            os.kill(pid, 9)
        p.kill()


def test_failure_limit_is_per_code_version(tmp_path, monkeypatch):
    """A task stopped under older code gets a fresh failure and restart budget when the code changes (no
    `retry-failed` needed after a pulled fix); its history stays in the record."""
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setattr(orchestrate, "AUTO_RETRIES", 3)
    monkeypatch.setitem(orchestrate.CODE, "commit", "aaa1111")
    it = item("x15", "olmo_math", "s6.sr.train", "failed", "x", task={"run_id": "t1"})
    for _ in range(4):                     # used up: 2 failures, then 3 automatic restarts with 2 failures each
        for _ in range(2):
            orchestrate.record_failure("t1", "exit code 134")
        orchestrate.auto_retry([it])
    f = orchestrate.failures("t1")
    assert f["count"] == 2 and len(f["auto_retries"]) == 3 and f["code"] == "aaa1111"
    planned = lambda: [item("x15", "olmo_math", "s6.sr.train", "ready", task={"run_id": "t1"})]  # noqa: E731
    from v9lib import stages
    monkeypatch.setitem(stages.PLANNERS, "x15", planned)
    assert orchestrate.plan("x15")[0]["state"] == "failed"
    assert "no more automatic retries" in orchestrate.plan("x15")[0]["reason"]

    monkeypatch.setitem(orchestrate.CODE, "commit", "bbb2222")     # a worker started from a newer commit
    f = orchestrate.failures("t1")
    assert f["count"] == 0 and f["auto_retries"] == [] and f["history_count"] == 8 and len(f["errors"]) == 8
    assert len(f["earlier_auto_retries"]) == 3
    assert orchestrate.plan("x15")[0]["state"] == "ready"
    orchestrate.record_failure("t1", "exit code 134")
    f = orchestrate.failures("t1")
    assert f["count"] == 1 and f["code"] == "bbb2222" and f["history_count"] == 8 and len(f["errors"]) == 9
    assert orchestrate.plan("x15")[0]["state"] == "ready" and "failed 1 time(s)" in orchestrate.plan("x15")[0]["retry_note"]
    orchestrate.record_failure("t1", "exit code 134")
    assert orchestrate.plan("x15")[0]["state"] == "failed"
    assert orchestrate.auto_retry([it]) == ["t1"]                  # and the automatic restarts count anew
    assert len(orchestrate.failures("t1")["auto_retries"]) == 1

    monkeypatch.setitem(orchestrate.CODE, "commit", "?")           # no git here: counted as before, nothing reset
    for _ in range(2):
        orchestrate.record_failure("t1", "exit code 134")
    assert orchestrate.failures("t1")["count"] == 2


def test_task_that_stays_silent_is_ended_and_one_that_writes_is_not(monkeypatch, tmp_path):
    import subprocess
    import sys
    said = []
    monkeypatch.setattr(orchestrate, "say", said.append)
    monkeypatch.setitem(orchestrate.STOP, "flag", False)
    ignore = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    for code in ("import time; print('up', flush=True); time.sleep(60)", ignore):
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        proc.stdout.readline()
        heard = {"at": time.time()}
        assert orchestrate.watch_end(proc, heard, "t", tmp_path / "none", limit=0.3, poll=0.05, grace=0.5)
        assert proc.wait(5) != 0 and "no output for" in heard["ended"]
    assert len(said) == 2
    writer = ("import sys,time\nfor i in range(10):\n    open(sys.argv[1] + '/rank-0.json','w').write(str(i))\n"
              "    time.sleep(0.2)\n")
    proc = subprocess.Popen([sys.executable, "-c", writer, str(tmp_path)])
    heard = {"at": time.time()}
    assert not orchestrate.watch_end(proc, heard, "t", tmp_path, limit=1.2, poll=0.05) and proc.wait(5) == 0
    assert "ended" not in heard
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    assert not orchestrate.watch_end(proc, {"at": 0}, "t", tmp_path / "none", limit=0)   # 0 turns it off
    monkeypatch.setitem(orchestrate.STOP, "flag", True)                    # a stop of the worker is not a hang
    assert not orchestrate.watch_end(proc, {"at": 0}, "t", tmp_path / "none", limit=0.1, poll=0.05)
    assert proc.wait(5) == 0


def test_ending_a_silent_task_leaves_no_rank_behind():
    import subprocess
    import sys
    rank = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    for obey in (True, False):       # torchrun ends on SIGTERM without its ranks, or not at all
        code = ("import signal, subprocess, sys, time\n"
                + ("" if obey else "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n")
                + f"p = subprocess.Popen([sys.executable, '-c', {rank!r}], start_new_session=True)\n"
                "print(p.pid, flush=True); time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        pid = int(proc.stdout.readline())
        orchestrate.end_silent(proc, grace=0.5)
        assert proc.stdout.read() == "" and proc.wait(5) != 0       # the pipe closes only when the rank is gone too
        assert pid not in orchestrate.process_table()


def test_silent_task_is_a_failure_even_when_rank_0_reports_an_interruption(monkeypatch, tmp_path):
    """The real _run_child with a stand-in for torchrun that hangs and answers SIGTERM with the resumable code 75."""
    import sys
    fake = tmp_path / "python"
    fake.write_text(f"#!{sys.executable}\nimport json,os,signal,sys,time\n"
                    "def stop(*a):\n    open(os.environ['V8_EXIT_FILE'],'w').write(json.dumps({'exit_code': 75}))\n"
                    "    sys.exit(1)\nsignal.signal(signal.SIGTERM, stop)\nprint('step 1', flush=True)\ntime.sleep(60)\n")
    fake.chmod(0o755)
    monkeypatch.setattr(orchestrate.env, "cohort_python", lambda cohort, default: str(fake))
    monkeypatch.setattr(orchestrate.env, "v9_root", lambda: tmp_path / "v9")
    monkeypatch.setattr(orchestrate, "SILENT_END_SECONDS", 1.0)
    monkeypatch.setitem(orchestrate.STOP, "flag", False)
    monkeypatch.setattr(orchestrate.say, "path", tmp_path / "worker.log", raising=False)
    for name in ("NCCL_DEBUG", "TORCH_SHOW_CPP_STACKTRACES", "TORCH_NCCL_TRACE_BUFFER_SIZE", "TORCH_NCCL_DUMP_ON_TIMEOUT",
                 "TORCH_NCCL_DEBUG_INFO_TEMP_FILE"):
        monkeypatch.setenv(name, "1")
    assert orchestrate._run_child("x1", "qwen_math", "t", tmp_path / "t.json") == orchestrate.SILENT_EXIT
    assert "no output for" in orchestrate.failure_text(orchestrate.SILENT_EXIT)


def test_silent_task_is_asked_once_for_its_stacks_and_only_ranks_with_a_handler(monkeypatch):
    import signal
    import subprocess
    import sys
    code = ("import signal,sys,time\n"
            "if sys.argv[1]=='h': signal.signal(signal.SIGUSR1, lambda *a: open(sys.argv[2],'w').write('dumped'))\n"
            "print('up', flush=True)\ntime.sleep(60)\n")
    import tempfile
    mark = tempfile.mktemp()
    with_handler = subprocess.Popen([sys.executable, "-c", code, "h", mark], stdout=subprocess.PIPE)
    without = subprocess.Popen([sys.executable, "-c", code, "n", mark], stdout=subprocess.PIPE)
    try:
        with_handler.stdout.readline(); without.stdout.readline()
        assert orchestrate.catches(with_handler.pid, signal.SIGUSR1) and not orchestrate.catches(without.pid, signal.SIGUSR1)
        monkeypatch.setattr(orchestrate, "child_pids", lambda pid: [with_handler.pid, without.pid])
        said = []
        monkeypatch.setattr(orchestrate, "say", said.append)

        class Proc:
            pid = 1

            def poll(self):
                return None
        heard = {"at": time.time()}
        sent = orchestrate.watch_silence(Proc(), heard, "task-1", limit=0.3, poll=0.05)
        assert sent == [with_handler.pid]                      # the rank without a handler is not signalled
        deadline = time.time() + 5
        while not os.path.exists(mark) and time.time() < deadline:
            time.sleep(0.05)
        assert os.path.exists(mark) and without.poll() is None and with_handler.poll() is None   # both still run
        assert len(said) == 1 and "no output for" in said[0] and "the task goes on" in said[0]
        assert orchestrate.watch_silence(Proc(), heard, "task-1", limit=0) == []                 # 0 turns it off

        class Done:
            pid = 1

            def poll(self):
                return 0
        assert orchestrate.watch_silence(Done(), {"at": 0}, "task-1", limit=0.1, poll=0.01) == []
    finally:
        with_handler.kill(); without.kill()
        if os.path.exists(mark):
            os.unlink(mark)
