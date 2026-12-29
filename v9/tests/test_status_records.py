"""Status screen: time left of a continued task, damaged records; results that lie in the folder of another task."""
import json
import os
import time

import pytest

from test_status_view import _beat, fake_plan, render
from v9lib import common, orchestrate as o, status_view
from v9lib.common import item


def progress(tmp_path, text, **rec):
    log = tmp_path / "w.log"
    log.write_text(text)
    return status_view.progress(dict(rec, log=str(log)))


def test_time_left_of_a_continued_task(tmp_path):
    now = time.time()
    rec = dict(started_at=now - 180, progress_from={"update/275": [250, now - 180]})
    assert progress(tmp_path, "update 251/275 reward 0.4\n", **rec) == "update 251 of 275 · ~1h12m left"
    assert progress(tmp_path, "update 250/275 reward 0.4\n", **rec) == "update 250 of 275"          # not moved yet
    # a worker of older code: no first number, unknown unless the log shows the start of the task
    assert progress(tmp_path, "update 251/275 reward 0.4\n", started_at=now - 180) == "update 251 of 275"
    start = "[v9] 2026-12-30T01:00:00 n1 stage=x1 cohort=olmo_math task=t\n"
    assert progress(tmp_path, start + "update 250/275\nupdate 251/275\n", started_at=now - 180).endswith("~1h12m left")


def test_the_worker_notes_where_a_task_began(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    monkeypatch.setitem(o.BEAT, "beat", o.Beat())
    for line in ("update 250/275", "update 251/275", "prompt 10 of 40", "prompt 12 of 40", "prompt 2 of 40", "text"):
        o.note_progress(line)
    first = o.BEAT["beat"].rec["progress_from"]
    assert {k: v[0] for k, v in first.items()} == {"update/275": 250, "prompt/40": 2}     # 2: the next block
    o.beat(state="working", task_id="t")
    assert "progress_from" not in o.BEAT["beat"].rec                                      # another task counts anew


@pytest.mark.parametrize("text", ["null", "[1]", '{"at": "yesterday"}', '{"at": [1], "host": 3}', "{", None])
@pytest.mark.parametrize("where", ["workers", "running", "done-times", "failures"])
def test_a_damaged_record_is_named_and_the_screen_drawn(tmp_path, monkeypatch, where, text):
    root = tmp_path / "v9"
    monkeypatch.setenv("V9_ROOT", str(root))
    log = tmp_path / "w.log"
    log.write_text("update 50/275\n")
    _beat(root, "node-a", 11, state="working", task_id="llama-s5", stage="x1", cohort="llama_math",
          task_started=time.time() - 600, log=str(log))
    bad = root / ".state" / where / "llama-s6.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{}" if text is None else text)
    if text is None:
        if os.getuid() == 0:
            pytest.skip("root reads every file")
        bad.chmod(0)

    def plan(stage):
        got = fake_plan("llama-s5")(stage)
        for it in got:
            if it["state"] == "ready" and it.get("task"):
                o.failures(it["task"]["run_id"])
        return got
    for full in (False, True):
        lines = []
        status_view.render(plan, lambda t: t["run_id"], out=lines.append, full=full)
        screen = "\n".join(lines)
        assert "Llama MATH s5.on.train" in screen
        if not (where == "failures" and text and '"at"' in text):       # `at` is not read there
            if not (where == "running" and text and '"at"' in text):
                assert "unreadable record" in screen and "llama-s6.json" in screen, screen


# ---------------------------------------------------------------- a result in the folder of another task
def test_a_result_of_another_task_is_kept_and_not_used(tmp_path):
    task = {"task_id": "m.new", "snapshot_sha256": "b" * 64, "out_dir": "v11/math500/s5/S3"}
    plain = tmp_path / task["out_dir"]
    assert common.measurement(tmp_path, task) == (task, None, None)
    plain.mkdir(parents=True)
    old = json.dumps({"rate": {"p": 1.0}})
    (plain / "summary.json").write_text(old)                            # older record without the fields: valid
    assert common.measurement(tmp_path, task) == (task, plain / "summary.json", None)
    (plain / "summary.json").write_text(json.dumps({"task_id": "m.new", "snapshot_sha256": "b" * 64}))
    assert common.measurement(tmp_path, task)[1] == plain / "summary.json"
    for other in ({"task_id": "m.old", "snapshot_sha256": "b" * 64}, {"task_id": "m.new", "snapshot_sha256": "a" * 64}):
        (plain / "summary.json").write_text(json.dumps(other))
        mine, path, note = common.measurement(tmp_path, task)
        assert path is None and mine["out_dir"].startswith("v11/math500/s5/S3-") and "another task" in note
        assert json.loads((plain / "summary.json").read_text()) == other
    new = tmp_path / mine["out_dir"]
    new.mkdir()
    (new / "summary.json").write_text(json.dumps({"task_id": "m.new", "snapshot_sha256": "b" * 64}))
    assert common.measurement(tmp_path, task)[1] == new / "summary.json"


def test_started_rows_of_another_task_are_not_continued(tmp_path):
    task = {"task_id": "m.new", "snapshot_sha256": "b" * 64, "out_dir": "x5/s5/u025"}
    folder = tmp_path / "x5/s5/u025"
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text(json.dumps({"run_id": "m.new"}) + "\n")
    assert common.measurement(tmp_path, task)[0] == task
    (folder / "events.jsonl").write_text(json.dumps({"run_id": "m.old"}) + "\n")
    assert common.measurement(tmp_path, task)[0]["out_dir"].startswith("x5/s5/u025-")


def test_status_names_a_result_that_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    note = "x5/s5/u025 holds the result of another task (m.old): kept, not used"
    plan = lambda s: [item("x5", "olmo_math", "s5.u025", "ready", note, task={"run_id": "m"})] if s == "x5" else []  # noqa: E731
    text = render(plan, full=False)
    assert "older result not used" in text and "m.old" in text


def test_x5_tables_read_the_file_the_planner_accepted(tmp_path, monkeypatch):
    from v9lib import collect
    monkeypatch.setenv("V9_ROOT", str(tmp_path))
    own, foreign = tmp_path / "olmo_math/x5/s5/u025-1234", tmp_path / "olmo_math/x5/s5/u025"
    for folder, value in ((own, 0.25), (foreign, 0.99)):
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps({"mean_p_t": value}))
    rows, *_ = collect.x5_tables([item("x5", "olmo_math", "s5.u025", "done", seed=5, update=25,
                                       summary=str(own / "summary.json"))])
    assert rows[0]["mean_p_t"] == 0.25
