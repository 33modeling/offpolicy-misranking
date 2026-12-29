"""CPU checks. The real generator uses stream_seed(seed, rank, prompt), not a rank-independent seed."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest

from srgc_rebuttal.srgc import stream_seed
from v9lib import eval_resume, step_resume

IDS = list(map(str, range(24)))
TASK = dict(kind="evaluate", snapshot_sha256="a" * 64, evaluation_spec_hash="b" * 64)


class Backend:
    train_parameters = ()
    projection_dim, projection_seed = 2, 17
    max_new_tokens = 24

    def __init__(self, rank, world, kill=False):
        self.rank, self.world, self.kill = rank, world, kill
        self.generated = []
        self.cost_meter = type("Meter", (), {"clock": staticmethod(lambda: 0), "active": True,
                                            "stage": lambda self, name: nullcontext()})()

    def _rollout(self, prompt, responses, seed):
        self.generated.append(prompt)
        draw = stream_seed(seed, self.rank, prompt)
        return None, np.array([(draw >> j) & 1 for j in range(responses)]), None

    def _gather(self, local):
        if self.kill:
            os.kill(os.getpid(), signal.SIGKILL)
        return local

    def evaluate(self, ids, *, seed, responses):
        return self._gather({p: self._rollout(p, responses, seed)[1].mean() for p in ids[self.rank::self.world]})

    def _project(self, name, gradient):
        return gradient

    def score_gradients(self, ids, *, responses, group_size, seed):
        local = {}
        for p in ids[self.rank::self.world]:
            rewards = self._rollout(p, responses, seed)[1]
            name, gradient = "p", np.array([sum(rewards), rewards[0]], dtype=np.float64)
            projected = np.zeros(2)
            projected += self._project(name, gradient)
            local[p] = projected
        return self._gather(local)


def wrapped(directory, mode, rank, world, kill=False):
    module = eval_resume if mode == "eval" else step_resume
    return module.resumable_class(Backend, directory)(rank, world, kill)


def run(backend, mode, ids=IDS, seed=7):
    if mode == "score":
        return backend.score_gradients(ids, seed=seed, responses=8, group_size=4)
    return backend.evaluate(ids, seed=seed, responses=8)


@pytest.mark.parametrize("mode", ["cache", "score"])
def test_sigkill_inside_training_gather(tmp_path, mode):
    tests = Path(__file__).resolve().parent
    code = """import conftest,sys
from test_cache_layout import run,wrapped
run(wrapped(sys.argv[1], sys.argv[2], 0, 2, True), sys.argv[2])
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path), mode], cwd=tests,
                          env=dict(os.environ, V9_SAVE_SECONDS="3600"), timeout=20)
    assert proc.returncode == -signal.SIGKILL
    fresh = wrapped(tmp_path, mode, 0, 2)
    got = run(fresh, mode)
    expected = run(Backend(0, 2), mode)
    assert all(np.array_equal(got[p], value) for p, value in expected.items())
    assert len(fresh.generated) == 0


@pytest.mark.parametrize("mode", ["eval", "cache", "score"])
@pytest.mark.parametrize("before,after", [(4, 2), (2, 4)])
def test_changed_world_reuses_exactly_the_same_draws(tmp_path, mode, before, after, monkeypatch):
    monkeypatch.setenv("V9_SAVE_SECONDS", "0")
    directory = eval_resume.partial_dir(tmp_path, TASK) if mode == "eval" else tmp_path
    for rank in range(before):
        run(wrapped(directory, mode, rank, before), mode)
    if mode == "eval":
        monkeypatch.setenv("V9_NPROC", str(after))
        assert eval_resume.saved(tmp_path, TASK) == (12, 24)
    generated = []
    for rank in range(after):
        backend = wrapped(directory, mode, rank, after)
        got = run(backend, mode)
        expected = run(Backend(rank, after), mode)
        assert got.keys() == expected.keys()
        assert all(np.array_equal(got[p], v) for p, v in expected.items())
        generated.extend(backend.generated)
        again = wrapped(directory, mode, rank, after)
        run(again, mode)
        assert not again.generated
    assert len(generated) == 12
    assert set(generated) == {p for i, p in enumerate(IDS) if i % before != i % after}
    if mode == "eval":
        assert eval_resume.saved(tmp_path, TASK) == (24, 24)


@pytest.mark.parametrize("mode", ["eval", "cache", "score"])
def test_foreign_torn_corrupt_and_duplicate_rows(tmp_path, mode):
    directory = eval_resume.partial_dir(tmp_path, TASK)
    run(wrapped(directory, mode, 0, 4), mode)
    source = directory / "rank0of4.jsonl"
    rows = source.read_bytes().splitlines(keepends=True)
    corrupted = json.loads(rows[1])
    values = corrupted["rewards" if mode == "eval" else "value"]
    values[0] = 1 - values[0]
    # A single corrupted payload, a repeated line, a torn UTF-8 line, and a malformed key.
    source.write_bytes(rows[0] * 2 + json.dumps(corrupted).encode() + b'\n{"question":"\xec\n'
                       + b'{"key":1,"prompt":[],"question":{}}\n' + b''.join(rows[2:]))
    original = source.read_bytes()
    if mode == "eval":
        assert eval_resume.saved(tmp_path, TASK) == (5, 24)
    backend = wrapped(directory, mode, 0, 2)
    got = run(backend, mode)
    reference = run(Backend(0, 2), mode)
    assert all(np.array_equal(got[p], value) for p, value in reference.items())
    assert set(backend.generated) == {"4", *IDS[2::4]}
    assert source.read_bytes() == original
    if mode != "eval":
        seconds = sum(json.loads(row)["seconds"] for row in rows if row != rows[1])
        assert backend.cost_meter._v9_credit == pytest.approx(seconds)
    other = tmp_path / "another-experiment"
    other.mkdir()
    (other / source.name).write_bytes(original)
    foreign = wrapped(other, mode, 0, 2)
    run(foreign, mode)
    assert foreign.generated == IDS[::2]


@pytest.mark.parametrize("mode", ["eval", "cache", "score"])
@pytest.mark.parametrize("changed", ["seed", "records", "settings", "packages"])
def test_changed_context_forces_new_draws(tmp_path, monkeypatch, mode, changed):
    run(wrapped(tmp_path, mode, 0, 4), mode)
    fresh = wrapped(tmp_path, mode, 0, 2)
    if changed == "records":
        fresh.records = {"0": {"prompt": "not the previous input"}}
    elif changed == "settings":
        fresh.max_new_tokens += 1
    elif changed == "packages":
        module = eval_resume if mode == "eval" else step_resume
        monkeypatch.setattr(module, "verifier_packages", lambda: {"sympy": "other"})
    run(fresh, mode, seed=11 if changed == "seed" else 7)
    assert fresh.generated == IDS[::2]


def test_different_snapshot_with_same_short_prefix_is_not_reused(tmp_path):
    directory = eval_resume.partial_dir(tmp_path, TASK)
    old = eval_resume.resumable_class(Backend, directory, TASK)(0, 4)
    run(old, "eval")
    changed = dict(TASK, snapshot_sha256="a" * 63 + "b")
    assert eval_resume.partial_dir(tmp_path, changed) == directory
    assert eval_resume.saved(tmp_path, changed) == (0, None)
    fresh = eval_resume.resumable_class(Backend, directory, changed)(0, 2)
    run(fresh, "eval")
    assert fresh.generated == IDS[::2]


@pytest.mark.parametrize("mode", ["cache", "score"])
def test_another_policy_or_invalid_numbers_cannot_contribute(tmp_path, monkeypatch, mode):
    from v9lib.resume_rows import seal

    run(wrapped(tmp_path, mode, 0, 4), mode)
    path = tmp_path / "rank0of4.jsonl"
    rows = eval_resume.read_lines(path)
    for index, change in enumerate((dict(seconds=-1), dict(value=[]), dict(seconds=True))):
        row = rows[index]
        row.update(change)
        context = row.pop("context")
        del row["checksum"]
        rows[index] = seal(row, context, 0, 4)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    fresh = wrapped(tmp_path, mode, 0, 2)
    run(fresh, mode)
    assert set(fresh.generated) == {"0", "4", "8", *IDS[2::4]}
    monkeypatch.setattr(step_resume, "policy_digest", lambda _: "different")
    fresh = wrapped(tmp_path, mode, 0, 2)
    run(fresh, mode)
    assert fresh.generated == IDS[::2]


@pytest.mark.parametrize("mode", ["eval", "cache", "score"])
def test_legacy_files_still_work_only_in_the_original_layout(tmp_path, mode):
    from v9lib.resume_rows import read_lines

    run(wrapped(tmp_path, mode, 0, 4), mode)
    path = tmp_path / "rank0of4.jsonl"
    rows = read_lines(path)
    for row in rows:
        del row["context"], row["checksum"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    same = wrapped(tmp_path, mode, 0, 4)
    run(same, mode)
    assert not same.generated
    changed = wrapped(tmp_path, mode, 0, 2)
    run(changed, mode)
    assert changed.generated == IDS[::2]


def test_conflicting_verified_rows_are_not_counted_or_reused(tmp_path):
    from v9lib.resume_rows import seal

    folder = eval_resume.partial_dir(tmp_path, TASK)
    run(wrapped(folder, "eval", 0, 4), "eval")
    path = folder / "rank0of4.jsonl"
    row = eval_resume.read_lines(path)[0]
    context = row.pop("context")
    del row["checksum"]
    row["rewards"][0] = 1 - row["rewards"][0]
    with path.open("a") as f:
        f.write(json.dumps(seal(row, context, 0, 4)) + "\n")
    assert eval_resume.saved(tmp_path, TASK) == (5, 24)
    current = wrapped(folder, "eval", 0, 2)
    run(current, "eval")
    assert set(current.generated) == {"0", *IDS[2::4]}
