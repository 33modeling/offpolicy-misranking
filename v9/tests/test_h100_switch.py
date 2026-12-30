"""Independent CPU processes only. No launcher or scheduler in these tests uses a real GPU."""
from __future__ import annotations

import multiprocessing
import os
import signal
import time

import pytest

import child
from switching import backends, coderepo, runner, snapshots
from switching.common import atomic_write_json, read_json, read_jsonl, sha256_json
from switching.engine import make_engine_class
from v9lib import checkpoints, common, completion, eval_resume, operations, orchestrate, stages, status_view
from test_x15_resume import _ctx

TASK = dict(kind="train", run_id="r", parent={"completed_update": 0}, config_hash="cfg", horizon=6)


@pytest.fixture(autouse=True)
def workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("OM_WORK", str(tmp_path))
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    monkeypatch.setenv("V9_NPROC", "4")
    for name in ("H100_DEADLINE_EPOCH", "SLURM_JOB_END_TIME", "H100_EXPECTED_LIFETIME_SECONDS"):
        monkeypatch.delenv(name, raising=False)


def payload(step):
    return dict(engine={"step": step, "backend": {"x": step}}, rng={"seed": 4})


def init(root):
    atomic_write_json(root / "manifest.json", dict(TASK, task=TASK, status="active"))
    return checkpoints.Resume(root, TASK)


def killed_between_index_and_link(root, n):
    current = checkpoints.Resume(root, TASK)
    current.recover()
    checkpoints._link = lambda *args: os.kill(os.getpid(), signal.SIGKILL)
    current.save(payload(n))


def child_process(target, args, expected):
    process = multiprocessing.get_context("fork").Process(target=target, args=args)
    process.start()
    process.join(25)
    if process.is_alive():
        process.kill()
        process.join(5)
        pytest.fail("child failed to exit by itself")
    assert process.exitcode == expected


def test_repeated_sigkill_and_rotation(tmp_path):
    init(tmp_path)
    for n in (1, 2, 3):
        child_process(killed_between_index_and_link, (tmp_path, n), -signal.SIGKILL)
        cur = checkpoints.Resume(tmp_path, TASK)
        cur.recover()
        assert snapshots.load(cur.latest) == payload(n)
    cur.save(payload(3))
    assert [r["step"] for r in cur.entries] == [3, 2]
    assert len(list(cur.folder.glob("*.pt"))) == 2
    cur.latest.write_bytes(b"broken")
    cur.recover()
    assert snapshots.load(cur.latest) == payload(2)
    cur.latest.write_bytes(b"broken")
    with pytest.raises(ValueError, match="no verified"):
        cur.recover()
    assert cur.latest.read_bytes() == b"broken"


def test_old_run_upgrade_and_wrong_config(tmp_path, monkeypatch):
    cur = init(tmp_path)
    snapshots.save(cur.latest, payload(1), immutable=False)
    monkeypatch.setattr(os, "link", lambda *_: (_ for _ in ()).throw(OSError("hardlinks disabled")))
    cur.recover()
    for step in range(2, 5):
        cur.save(payload(step))
    assert len(list(cur.folder.glob("*.pt"))) == 2
    assert snapshots.load(cur.latest) == payload(4)
    with pytest.raises(runner.ConfigChanged):
        checkpoints.Resume(tmp_path, dict(TASK, config_hash="foreign")).recover()
    with pytest.raises(runner.ConfigChanged):
        checkpoints.Resume(tmp_path, dict(TASK, method={"v10": {"rule_sha256": "another"}})).recover()
    with pytest.raises(ValueError, match="later"):
        cur.save(payload(2))


def test_storage_failure_does_not_publish(tmp_path, monkeypatch):
    cur = init(tmp_path)
    cur.save(payload(1))
    monkeypatch.setattr(checkpoints, "atomic_write_bytes", lambda p, _: p.write_bytes(b"torn"))
    with pytest.raises(OSError, match="readback"):
        cur.save(payload(2))
    cur.recover()
    assert snapshots.load(cur.latest) == payload(1)


def toy_inputs():
    lib = coderepo.srgc()
    return (lib, make_engine_class(lib), *backends.toy_problem(0))


def toy_task():
    return stages.x15_task(stages.x15_cfg("olmo_math"), seed=6, method_id="on_continued",
                           parent=stages.X15_INITIAL, horizon=6, interval=25)


def terminate_in_save(root):
    save = checkpoints.Resume.save

    def stopping(self, obj):
        if obj["engine"]["step"] == 4:
            os.kill(os.getpid(), signal.SIGTERM)
        return save(self, obj)

    checkpoints.Resume.save = stopping
    with pytest.raises(runner.Interrupted):
        child.dispatch_factory(runner.execute_train)(toy_task(), _ctx(root, 6, toy_inputs()))


def test_real_sigterm_inside_save_and_corrupt_last_replays_identically(tmp_path):
    task = toy_task()
    out = common.v9c("olmo_math")
    child_process(terminate_in_save, (out,), 0)
    folder = out / "runs" / task["run_id"]
    manifest = read_json(folder / "manifest.json")
    assert manifest["status"] == "interrupted"
    assert snapshots.load(folder / "latest.pt")["engine"]["step"] == 4
    (folder / "latest.pt").write_bytes(b"damaged")
    ref = tmp_path / "reference"
    runner.execute_train(task, _ctx(ref, 6, toy_inputs()))
    child.dispatch_factory(runner.execute_train)(task, _ctx(out, 6, toy_inputs()))
    assert read_json(folder / "manifest.json")["attempts"][-1]["start_update"] == 3
    baseline = ref / "runs" / task["run_id"]
    assert read_jsonl(folder / "training_stats.jsonl") == read_jsonl(baseline / "training_stats.jsonl")
    assert read_jsonl(folder / "snapshots.jsonl")[-1]["identity"] == read_jsonl(baseline / "snapshots.jsonl")[-1]["identity"]
    completion.verify_child("olmo_math", task)
    assert status_view.train_saved(out, task, 0) == (6, True)
    rows = [dict(state="done", cohort="olmo_math", run_id=task["run_id"], stage="x15")]
    assert list(completion.audit_curves(rows)) == [f"{task['run_id']} (from 0): heldout: missing final 6"]
    (folder / "snapshots" / "step-000006.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="hash mismatch"):
        completion.verify_child("olmo_math", task)
    with pytest.raises(ValueError, match="hash mismatch"):
        common.is_complete(out, task["run_id"])
    atomic_write_json(folder / "manifest.json", dict(read_json(folder / "manifest.json"), completed_updates=4))
    with pytest.raises(ValueError, match="outside planned"):
        common.is_complete(out, task["run_id"])


def evaluation():
    task = dict(kind="evaluate", task_id="q", run_id="r", split="final", completed_update=25,
                snapshot_sha256="b"*64, evaluation_spec_hash="a"*64, responses=2, question_ids_hash=sha256_json(["a","b"]))
    path = common.v9c("olmo_math") / "evaluations" / ("b"*16 + "__" + "a"*12 + ".json")
    record = dict(checkpoint_hash=task["snapshot_sha256"], evaluation_spec_hash=task["evaluation_spec_hash"],
                  completed_update=25, split="final", responses_per_question=2, n_questions=2,
                  per_question_correct={"a": 2, "b": 1}, reward_fraction=.75)
    return task, record, path


@pytest.mark.parametrize("bad", [dict(n_questions=1), dict(reward_fraction=.5), dict(per_question_correct={"a": 2, "b": True}),
                                 dict(checkpoint_hash="bad"), dict(per_question_correct={"a": 2, "z": 1})])
def test_evaluation_validation_on_both_child_and_planner(bad):
    task, record, path = evaluation()
    atomic_write_json(path, dict(record, **bad))
    for check in (common.eval_file_for, completion.verify_child):
        with pytest.raises(ValueError):
            check("olmo_math", task)


def test_worker_monitors_rank_progress_and_rejects_false_success(tmp_path, monkeypatch):
    task, record, path = evaluation()
    it = common.item("x1", "olmo_math", "eval", "ready", task=task)
    monkeypatch.setattr(orchestrate.say, "path", tmp_path / "worker.log")
    monkeypatch.setattr(orchestrate, "gpu_fault", lambda **_: None, raising=False)

    def mock(*_):
        operations.observe('V9_PROGRESS ["evaluation-rank0",1,2,true]')
        return 0

    monkeypatch.setattr(orchestrate, "_run_child", mock)
    assert orchestrate.launch("x1", it) == 3
    assert not (orchestrate.done_times_dir() / "q.json").exists()
    atomic_write_json(path, record)
    assert orchestrate.launch("x1", it) == 0
    rows = [read_json(p) for p in (tmp_path / ".h100-ops/attempts").rglob("*.json")]
    assert sorted(r["state"] for r in rows) == ["done", "failed"]
    assert all(r["saved_step"] == 1 and r["saved_stage"] == "evaluation-rank0" for r in rows)


def test_deadline_fits_short_work_and_saves_more_frequently(monkeypatch):
    monkeypatch.setenv("V9_SAVE_SECONDS", "3600")
    assert eval_resume.save_seconds() == 3600
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 150))
    assert 0 <= eval_resume.save_seconds() <= 75
    monkeypatch.setenv("V9_SAVE_SECONDS", "0")
    assert eval_resume.save_seconds() == 0
    train = common.item("x1", "olmo_math", "train", "ready", task=TASK)
    ev = common.item("x1", "olmo_math", "eval", "ready", task=evaluation()[0])
    for it, seconds in ((train, 500), (ev, 30)):
        orchestrate.record_done_time("x1", it, str(seconds), seconds)
    schedule = operations.Schedule()
    assert schedule.ready([train, ev]) == [ev, train]  # long resumable work still advances across short allocations
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 100))
    assert schedule.ready([train, ev]) == [ev] and schedule.deferred == {"r"}
    monkeypatch.setenv("H100_DEADLINE_EPOCH", str(time.time() + 50))
    assert not schedule.ready([ev])


def test_queue_defers_on_expiry_without_failure(monkeypatch):
    row = common.item("x1", "olmo_math", "train", "ready", task=TASK)
    monkeypatch.setenv("H100_DEADLINE_EPOCH", str(time.time() - 1))
    monkeypatch.setattr(orchestrate, "plan", lambda _: [row])
    monkeypatch.setattr(orchestrate, "launch", lambda *_: pytest.fail("expired"))
    monkeypatch.setattr(orchestrate, "say", lambda *_: None)
    assert orchestrate.work(["x1"]) == [] and not orchestrate.failure_file("r").exists()


def test_restarted_worker_yields_to_another_host(monkeypatch):
    orchestrate.record_failure("r", "process failed")
    monkeypatch.setattr(orchestrate, "other_nodes", lambda _: [{"host": "another"}])
    assert orchestrate.NodeHealth().left_to_others("x1", "r")
    monkeypatch.setattr(orchestrate, "other_nodes", lambda _: [])
    assert not orchestrate.NodeHealth().left_to_others("x1", "r")


@pytest.mark.parametrize("kind", ["v11_rates", "v11_grams"])
def test_v11_worker_records_progress_and_checks_output(tmp_path, monkeypatch, kind):
    import numpy as np
    task = dict(kind=kind, task_id="v11-m", cohort_id="olmo_math", out_dir="v11/m",
                training_seed=5, completed_update=0, snapshot_sha256=None)
    out = common.v9c("olmo_math") / task["out_dir"]
    out.mkdir(parents=True)
    if kind == "v11_rates":
        task.update(prompt_ids=["p"], responses=8)
        summary = dict(task, rate={"p": 0.5})
    else:
        task.update(candidates=1, dims=[2], exact_prompts=0, candidate_responses=2, validation_responses=3)
        summary = dict(task, candidate_ids=["a"], validation_ids=["b"], statistics={"D": 0.3}, exact=None)
    atomic_write_json(out / "summary.json", summary)
    it = common.item("f2", "olmo_math", kind, "ready", task=task)
    def mock(*_):
        operations.observe(f'V9_PROGRESS ["{kind}",1,2,true]')
        return 0
    def run():
        return operations.monitored(mock, "f2", it, task["task_id"], None, "v11", {})
    assert run() == 3
    if kind == "v11_rates":
        (out / "rows.jsonl").write_text('{"prompt_id":"p","responses":8,"rate":0.5}\n')
    else:
        np.savez(out/"grams.npz", cand_rewards=np.ones((1, 2)), val_rewards=np.ones((1, 3)),
                 cand_lengths=np.ones((1, 2)), val_lengths=np.ones((1, 3)),
                 cc2=np.ones((1, 2, 2)), cv2=np.ones((1, 2, 1, 3)), vv2=np.ones((3, 3)))
    assert run() == 0
    rows = [read_json(p) for p in (tmp_path / ".h100-ops/attempts").rglob("*.json")]
    assert sorted(r["state"] for r in rows) == ["done", "failed"]
    assert all(r["saved_step"] == 1 and r["saved_stage"] == kind for r in rows)
