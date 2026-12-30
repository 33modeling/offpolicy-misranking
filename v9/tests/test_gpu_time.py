"""The time of a finished task: total, parts from the cost ledger of the ranks, and the table of the report."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from v9lib import completion, gpu_time, operations, orchestrate as o
from v9lib.common import v9c

V9 = Path(__file__).resolve().parents[1]


def test_parts_come_from_the_intervals_of_this_start(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    folder = v9c("olmo_math") / "runs" / "r1" / "attempts" / "a1"
    folder.mkdir(parents=True)
    now = time.time()
    row = lambda phase, wall, at, how="interval": json.dumps(   # noqa: E731
        {"phase": phase, "wall_seconds": wall, "start_epoch_ns": int(at * 1e9), "attribution": how})
    (folder / "events.jsonl").write_text("\n".join([
        row("training", 50., now - 900), row("training", 30., now + 1), row("training", 10., now + 40),
        row("selection", 20., now + 2), row("candidate_rollout", 15., now + 2, "exclusive_stage"), row("other", None, now + 3)]))
    task = {"kind": "train", "run_id": "r1"}
    assert operations.parts("olmo_math", task, now) == {"training": 40., "selection": 20.}
    assert operations.parts("olmo_math", {"kind": "evaluate"}, now) == {}
    it = {"cohort": "olmo_math", "key": None, "task": task}
    o.record_done_time("x1", it, "r1", 100., {"parts": {"training": 40.}, "gpu_busy": 55, "seconds": 100.})
    o.record_done_time("x1", it, "old", 200.)
    text = "\n".join(gpu_time.table(operations.time_rows()))
    assert "2 tasks" in text and "training 100%" in text and "GPU busy 55%" in text
    out = subprocess.run(["sh", str(V9 / "run.sh"), "times"], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "V9_PYTHON": sys.executable, "OM_ALLOW_ANY_WORK": "1", "OM_WORK": str(tmp_path)})
    assert "x1 olmo_math" in out.stdout, out.stderr


def test_checked_matrices_are_not_read_again(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    path = tmp_path / "grams.npz"
    nc, nv, rc, rv = 2, 2, 3, 2
    data = dict(cand_rewards=np.zeros((nc, rc)), val_rewards=np.zeros((nv, rv)), cand_lengths=np.zeros((nc, rc)),
                val_lengths=np.zeros((nv, rv)), cc8=np.zeros((nc, rc, rc)), cv8=np.zeros((nc, rc, nv, rv)),
                vv8=np.zeros((nv * rv, nv * rv)))
    np.savez(path, **data)
    opened, real = [], completion.zipfile.ZipFile
    monkeypatch.setattr(completion.zipfile, "ZipFile", lambda p, *a: opened.append(p) or real(p, *a))

    def check():
        s = path.stat()
        completion._matrices.cache_clear()          # another process
        completion._matrices(path, (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns), nc, nv, rc, rv, (8,))
    check()
    check()
    assert len(opened) == 1
    path.write_bytes(path.read_bytes()[:-400])      # changed: read again, and a broken file is never remembered
    for _ in range(2):
        with pytest.raises(ValueError):
            check()
    assert len(opened) == 3
