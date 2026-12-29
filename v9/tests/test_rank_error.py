"""V8-093: the Python place of a rank's error reaches the failure record and the report (CPU torchrun, no model)."""
import json
import os
import subprocess
import sys

import pytest

from v9lib import env, orchestrate, unfinished

V9 = env.V9_DIR
SCRIPT = """
import os, sys, time
sys.path.insert(0, os.environ["V9_DIR_UNDER_TEST"])
sys.path.insert(0, os.environ["V9_DIR_UNDER_TEST"] + "/../scripts")
import torch
import v8_task_entry
from v9lib import rank_error
rank_error.install()

def score_block():
    torch.zeros(3).view(-2**63 + 5)      # a garbage size, as in "SymIntArrayRef expected to contain only concrete integers"

if os.environ["RANK"] == "1":
    if sys.argv[1] == "stop":
        raise SystemExit(75)
    score_block()
time.sleep(60 if sys.argv[1] == "error" else 0)
"""


def last_error(text):
    """What orchestrate._run_child keeps of a task's output."""
    error = None
    for line in text.splitlines():
        m = orchestrate.ERROR_LINE.match(line.strip())
        if m and not (error and "ChildFailedError" in line):
            error = m.group(1)[:300]
    return error


def torchrun(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    progress = tmp_path / ".state" / "progress" / "t"
    script = tmp_path / "rank.py"
    script.write_text(SCRIPT)
    run = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                          "--max_restarts=0", str(script), mode], capture_output=True, text=True, timeout=300,
                         env=dict(os.environ, SRGC_PROGRESS_DIR=str(progress), V9_DIR_UNDER_TEST=str(V9),
                                  TORCH_SHOW_CPP_STACKTRACES="1", V8_FAILURE_TOKEN="tok"))
    return run, progress


def test_failed_operator_is_named_in_the_record_and_the_report(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    run, progress = torchrun(tmp_path, monkeypatch, "error")
    assert run.returncode == 1
    error = last_error(run.stderr)
    assert "SymIntArrayRef expected to contain only concrete integers at score_block (" in error, error
    assert (1, 1) in [(int(r), int(c)) for r, c in zip(orchestrate.re.findall(r"rank +: (\d+) ", run.stderr),
                                                      orchestrate.re.findall(r"exitcode +: (-?\d+) ", run.stderr))]
    rec = json.loads((progress / "rank-1-error.json").read_text())
    assert rec["attempt"] == "tok" and "in score_block" in rec["traceback"] and rec["torch"]
    assert json.loads((progress / "cuda-failure-rank-1.json").read_text())["type"] == "RuntimeError"
    assert any("score_block" in row for row in unfinished.rank_progress("t"))


def test_resumable_stop_leaves_no_error_record(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    run, progress = torchrun(tmp_path, monkeypatch, "stop")
    assert "exitcode  : 75" in run.stderr
    assert not list(progress.glob("*error*")) if progress.exists() else True


def test_child_installs_it_for_every_cohort(tmp_path):
    """An error before any model code (here: no locator.json) already leaves the record."""
    task = tmp_path / "task.json"
    task.write_text(json.dumps({"tasks": [{"task_id": "t", "training_seed": 5}]}))
    progress = tmp_path / "progress"
    run = subprocess.run([sys.executable, str(V9 / "child.py"), "--cohort", "olmo_math", "--task-file", str(task),
                          "--root", str(tmp_path)], capture_output=True, text=True, timeout=120,
                         env=dict(os.environ, SRGC_PROGRESS_DIR=str(progress), RANK="0"))
    assert run.returncode == 1
    assert " at open (" in last_error(run.stderr) and "main (v9/child.py:" in last_error(run.stderr), run.stderr
    assert "FileNotFoundError" in json.loads((progress / "rank-0-error.json").read_text())["stage"]


def test_a_record_that_cannot_be_written_hides_nothing(tmp_path, monkeypatch, capsys):
    from v9lib import rank_error
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setenv("SRGC_PROGRESS_DIR", str(blocked / "x"))
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    rank_error.install()
    try:
        raise ValueError("first line\nsecond line")
    except ValueError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)
    lines = capsys.readouterr().err.splitlines()
    assert any(x.startswith("cannot keep the error record") for x in lines)
    assert lines[-1].startswith("ValueError: first line at test_a_record_that_cannot_be_written_hides_nothing (")


def test_out_of_memory_keeps_its_figures():
    from v9lib import rank_error

    class OutOfMemoryError(RuntimeError):
        pass
    text = ("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 79.11 GiB of which 1.10 GiB is free. "
            "Process 12345 has 40.10 GiB memory in use. Including non-PyTorch memory, this process has 36.00 GiB memory in "
            "use. Of the allocated memory 30.02 GiB is allocated by PyTorch")
    try:
        raise OutOfMemoryError(text)
    except OutOfMemoryError as exc:
        kept = last_error(rank_error.summary(exc))
    assert "Process 12345 has 40.10 GiB" in kept and "this process has 36.00 GiB" in kept


def test_a_long_message_leaves_room_for_the_place():
    from v9lib import rank_error
    try:
        raise RuntimeError("x" * 2000)
    except RuntimeError as exc:
        assert "test_a_long_message_leaves_room_for_the_place (" in last_error(rank_error.summary(exc))
