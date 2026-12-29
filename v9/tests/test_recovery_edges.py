"""Switch CPU crash and guard-rail tests. Child processes own their temporary files."""
import errno
import os
import random
import signal
import time
from types import SimpleNamespace

import numpy as np
import pytest

import child
from switching import runner, snapshots
from switching.common import atomic_write_json, read_json
from v9lib import checkpoints, collective_watch as watch, common, completion, operations, orchestrate, rank_runtime
from test_h100_switch import TASK, _ctx, child_process, init, payload, toy_inputs, toy_task, workspace  # noqa: F401


def stop_writer(root, when):
    current = checkpoints.Resume(root, TASK)
    current.recover()

    def die(*_):
        os.kill(os.getpid(), signal.SIGKILL)

    def partial(path, data):
        path.with_name(f".{path.name}.{'1' * 32}.tmp").write_bytes(data if when == "flushed" else data[:len(data) // 2])
        die()

    if when in ("partial", "flushed"):
        checkpoints.atomic_write_bytes = partial
    else:
        current._publish = die
    current.save(payload(2))


@pytest.mark.parametrize("when,step", [("partial", 1), ("flushed", 2), ("complete", 2), ("old-damaged", 2)])
def test_killed_blob_write_and_index_publication(tmp_path, when, step):
    init(tmp_path).save(payload(1))
    child_process(stop_writer, (tmp_path, when), -signal.SIGKILL)
    if when == "old-damaged":
        (tmp_path / "latest.pt").write_bytes(b"truncated previous blob")
    for _ in range(2):
        current = checkpoints.Resume(tmp_path, TASK)
        current.recover()
        assert snapshots.load(current.latest) == payload(step)
        assert not current.intent.exists() and not list(current.folder.glob("*.tmp"))
    current.save(payload(3))
    assert [e["step"] for e in current.entries] == [3, step]
    assert len(list(current.folder.glob("*.pt"))) == (3 if when == "old-damaged" else 2)


def test_corrupt_journal_does_not_replace_good_bytes(tmp_path):
    cur = init(tmp_path)
    cur.save(payload(1))
    child_process(stop_writer, (tmp_path, "complete"), -signal.SIGKILL)
    intent = read_json(cur.intent)
    intent["next"]["step"] = 3
    atomic_write_json(cur.intent, intent)
    with pytest.raises(ValueError, match="invalid checkpoint intent"):
        cur.recover()
    assert cur.intent.exists() and snapshots.load(cur.latest) == payload(1)


def test_transient_storage_recovers_and_permanent_failure_preserves_previous(tmp_path, monkeypatch):
    current = init(tmp_path)
    write = checkpoints.atomic_write_bytes
    calls = []

    def transient(*args):
        calls.append(args[0])
        if len(calls) == 1:
            raise OSError(errno.ESTALE, "shared mount")
        return write(*args)

    monkeypatch.setattr(checkpoints, "atomic_write_bytes", transient)
    current.save(payload(1))
    assert len(calls) == 2
    monkeypatch.setattr(checkpoints, "atomic_write_bytes", lambda *_: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(PermissionError):
        current.save(payload(2))
    current.recover()
    assert snapshots.load(current.latest) == payload(1)
    data = read_json(current.index)
    data["entries"][0]["step"] = 2
    atomic_write_json(current.index, data)
    with pytest.raises(ValueError, match="damaged checkpoint index"):
        current.recover()


def test_rank_specific_rng_survives_save_and_reassignment():
    local = SimpleNamespace(get_rng_state=lambda: b"rank", cuda=SimpleNamespace(is_available=lambda: False),
                            set_rng_state=lambda value: setattr(local, "restored", value))
    remote = rank_runtime.capture(local)
    expected = random.random(), np.random.random()
    dist = SimpleNamespace(get_rank=lambda: 0, is_initialized=lambda: True, is_available=lambda: True,
                           get_world_size=lambda: 2)
    local.distributed = dist

    def gather(part, parts, dst):
        assert dst == 0
        parts[:] = [part, (1, remote)]

    dist.gather_object = gather
    obj = dict(payload(2), rank_rng=rank_runtime.gather_rng(local))
    obj = snapshots.loads(snapshots.dumps(obj))
    dist.get_rank = lambda: 1
    rank_runtime.restore(local, rank_runtime.local_rng(obj, local)["rng"]["rank_local"])
    assert (random.random(), np.random.random()) == expected
    assert local.restored == b"rank"
    dist.get_rank = lambda: 2
    assert rank_runtime.local_rng(obj, local) is obj
    dist.get_rank = lambda: 0
    dist.gather_object = lambda part, parts, dst: parts.__setitem__(slice(None), [part, part])
    with pytest.raises(ValueError, match="incomplete RNG"):
        rank_runtime.gather_rng(local)


def test_watch_needs_all_ranks_and_expires_despite_other_messages(tmp_path, monkeypatch):
    heard = {"at": time.time() + 1000}
    for line in ("V9_COLLECTIVE bad", "V9_COLLECTIVE 0 2 4 reduce waiting",
                 "V9_COLLECTIVE 0 2 3 all_reduce waiting"):
        watch.observe(heard, line)
    assert not watch.stalled(heard, 0)
    watch.observe(heard, "V9_COLLECTIVE 1 2 4 gather_object waiting")
    watch.observe(heard, "V9_COLLECTIVE 1 2 3 gather_object returned")
    assert not watch.stalled(heard, 3600)
    ended = []
    monkeypatch.setattr(orchestrate, "end_silent", lambda p, grace: ended.append(p))
    monkeypatch.setattr(orchestrate, "say", lambda *_: None)
    monkeypatch.setitem(orchestrate.STOP, "flag", False)
    polls = iter([None, None, 0])
    proc = SimpleNamespace(poll=lambda: next(polls))
    assert orchestrate.watch_end(proc, heard, "task", tmp_path, limit=.001, poll=.003)
    assert ended == [proc] and "collective stalled" in heard["ended"]
    watch.observe(heard, "V9_COLLECTIVE 1 2 4 gather_object returned")
    assert not watch.stalled(heard, 0)


def test_collective_reports_once_and_reports_return_on_exception(capsys):
    monitor = watch.Watch(0, 2)

    def blocked():
        monitor.sample(0)
        monitor.sample(0)
        raise RuntimeError()

    with pytest.raises(RuntimeError):
        monitor.wrap("all_reduce", blocked)()
    assert capsys.readouterr().out.splitlines() == ["V9_COLLECTIVE 0 2 1 all_reduce waiting",
                                                  "V9_COLLECTIVE 0 2 1 all_reduce returned"]


def test_measured_speed_and_warm_files_preserve_deadline_and_retry_cap(tmp_path, monkeypatch):
    schedule = operations.Schedule()
    warm = common.item("x1", "olmo_math", "eval", "ready", task=dict(TASK, task_id="a"))
    cold = common.item("x1", "llama_math", "eval", "ready", task=dict(TASK, task_id="b"))
    assert schedule.ready([cold, warm]) == [cold, warm]
    schedule.completed(warm)
    assert schedule.ready([cold, warm]) == [warm, cold]
    monkeypatch.setattr(operations.ops, "remaining_seconds", lambda: 130)
    monkeypatch.setattr(schedule, "estimate", lambda it: 60 if it is warm else 30)
    operations.rec.observe_speed(tmp_path, dict(state="done", gpus=2, elapsed=60, estimated_seconds=30))
    assert schedule.ready([cold, warm]) == [cold] and schedule.deferred == {"a"}
    monkeypatch.setattr(orchestrate, "AUTO_RETRIES", 3)
    monkeypatch.setattr(orchestrate, "code_version", lambda: "mine")
    failures = {"errors": [{"error": "CUDA out of memory", "code": "mine"},
                           {"error": "plan mismatch", "code": "other"}]}
    assert orchestrate.restart_limit(failures) == 2
    failures["errors"][-1]["code"] = "mine"
    assert orchestrate.restart_limit(failures) == 1
    monkeypatch.setattr(orchestrate, "AUTO_RETRIES", 0)
    assert orchestrate.restart_limit(failures) == 0


def test_status_audits_training_samples_snapshots_and_eval_separately(tmp_path, monkeypatch):
    task = toy_task()
    out = common.v9c("olmo_math")
    costs = []
    active = operations._ACTIVE.set(SimpleNamespace(checkpoint_cost=lambda *row: costs.append(row)))
    try:
        operations.observe("V9_SAVE_COST nan 56")
        operations.observe("V9_SAVE_COST 0.52 56")
        assert costs == [(0.52, 56)]
    finally:
        operations._ACTIVE.reset(active)
    seen = []
    save = checkpoints.Resume.save

    def count(self, obj):
        seen.append(obj["engine"]["step"])
        return save(self, obj)

    monkeypatch.setattr(checkpoints.Resume, "save", count)
    child.dispatch_factory(runner.execute_train)(task, _ctx(out, 6, toy_inputs()))
    assert seen == list(range(1, 7))
    rid = task["run_id"]
    folder = out / "runs" / rid
    rows = [common.item("x15", "olmo_math", "train", "done", run_id=rid),
            common.item("x15", "olmo_math", "evaluation", "done", eval_file="e", value=.5,
                        snapshot=dict(update=6, run_id=rid))]
    operations.publish(rows, [], lambda _: None)
    report = tmp_path / ".h100-ops" / "reproduction.json"
    doc = read_json(report)
    assert doc["issues"] == []
    record = doc["tasks"][f"runs/olmo_math/{rid}"]
    assert record["budget"] == record["used"] == 6 and len(record["train"]) == 6
    assert "heldout" not in record
    assert doc["tasks"]["x15/olmo_math/evaluation"]["heldout"] == {"6": .5}
    rows[-1]["value"] = .25
    operations.publish(rows, [], lambda _: None)
    assert any("prior result conflict" in s for s in read_json(report)["issues"])
    stats = folder / "training_stats.jsonl"
    parts = stats.read_bytes().splitlines(keepends=True)
    parts[1] = parts[0]
    stats.write_bytes(b"".join(parts))
    issues = list(completion.audit_curves(rows))
    assert any("duplicate" in s for s in issues) and any("missing training" in s for s in issues)
    snaps = folder / "snapshots.jsonl"
    snaps.write_bytes(snaps.read_bytes() * 2)
    with pytest.raises(ValueError, match="duplicate snapshot"):
        completion.check_train(folder, task)
