"""A finished measurement whose folder is wanted by another task (other snapshot or setting) is not taken for it, and the
report names it instead of printing its number (V10-001)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from v9lib.common import read_json
from v11lib import analysis, spec, stages


@pytest.fixture
def g(tmp_path):
    analysis.forget()
    yield SimpleNamespace(root=tmp_path, cohort="olmo_math", name="DEV", key="DEV:olmo_math", seeds=(5,),
                          s=SimpleNamespace(loc={"seeds": {"5": {}}}))
    analysis.forget()


def put(g, folder, **doc):
    p = Path(g.root) / folder / "summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if doc.get("task_id") == "t.new":
        doc.update(training_seed=5, cohort_id=g.cohort, completed_update=0, responses=8)
        (p.parent / "rows.jsonl").write_text(json.dumps(dict(prompt_id="p", rate=0.1, responses=8)) + "\n")
    p.write_text(json.dumps(doc))
    return p


TASK = {"kind": "v11_rates", "training_seed": 5, "completed_update": 0, "cohort_id": "olmo_math",
        "prompt_ids": ["p"], "responses": 8, "task_id": "t.new", "snapshot_sha256": "b" * 64, "out_dir": "v11/math500/s5/S3"}


def test_a_summary_of_another_snapshot_does_not_finish_the_measurement(g):
    old = put(g, TASK["out_dir"], task_id="t.old", snapshot_sha256="a" * 64, rate={"p": 0.9})
    i = stages._measure("f11", g, TASK, "s5.S3.math500", seed=5, arm="S3")
    assert i["state"] == "ready" and i["task"]["out_dir"] != TASK["out_dir"] and "t.old" in i["reason"]
    new = put(g, i["task"]["out_dir"], task_id="t.new", snapshot_sha256="b" * 64, rate={"p": 0.1})
    i = stages._measure("f11", g, TASK, "s5.S3.math500", seed=5, arm="S3")
    assert i["state"] == "done" and i["summary"] == str(new) and old.is_file()


def test_where_the_readers_know_one_folder_the_measurement_is_named_not_repeated(g):
    put(g, TASK["out_dir"], task_id="t.old", snapshot_sha256="a" * 64)
    i = stages._measure("f4", g, TASK, "k", one_folder=True)
    assert i["state"] == "blocked" and i["task"] is None and "t.old" in i["reason"]


def test_e13_leaves_the_foreign_result_out_and_names_it(g, monkeypatch):
    put(g, TASK["out_dir"], task_id="t.old", snapshot_sha256="a" * 64, rate={"p": 0.9})
    monkeypatch.setattr(analysis, "_group", lambda key, stress=None: g)
    monkeypatch.setattr(analysis, "_done_v9", lambda stage: [])
    monkeypatch.setitem(stages.PLANNERS, "f10", lambda: [])
    monkeypatch.setitem(stages.PLANNERS, "f11", lambda: [stages._measure("f11", g, TASK, "s5.S3.math500", seed=5, arm="S3")])
    res = {}
    analysis.e13(res)
    assert res["E13"]["math500"] == {}
    assert any("t.old" in line for line in analysis.not_used(res))
    analysis._PLANS.clear()
    analysis.NOT_USED.clear()
    put(g, TASK["out_dir"], task_id="t.new", snapshot_sha256="b" * 64, rate={"p": 0.1})
    analysis.e13(res)
    assert res["E13"]["math500"] == {"S3": {5: 10.0}} and analysis.not_used(res) == []


def test_gram_of_another_state_is_left_out(g, monkeypatch):
    monkeypatch.setattr(stages, "_dev_state", lambda g, seed, u: {"path": "x", "sha256": "b" * 64, "run_id": "r"})
    task = stages._gram_task(g, 5, 25, {"path": "x", "sha256": "b" * 64}, False)
    put(g, task["out_dir"], task_id="t.old", snapshot_sha256="a" * 64)
    assert analysis.gram(g, 5, 25) is None and analysis.NOT_USED
    put(g, task["out_dir"], task_id=task["task_id"], snapshot_sha256="b" * 64, statistics=1)
    assert analysis.gram(g, 5, 25) is None  # matching ID alone is not a published matrix


def test_the_second_initial_cache_is_read_without_its_input_too(g, monkeypatch):
    monkeypatch.setattr(analysis, "groups", lambda: [g])
    assert analysis._initial_cache_file(g) is None                      # g knows no V8 bundle: no error, no file
    p = put(g, "v11/initial-cache", rate={})
    assert analysis._initial_cache_file(g) == p


def test_another_split_or_cache_makes_another_bundle(g, monkeypatch):
    from v9lib import bench
    rows = {"mathrest": [(k, f"rest question {k}", "1", None) for k in range(500)],
            "math500": [(k, f"test question {k}", "1", None) for k in range(300)]}
    monkeypatch.setattr(bench, "suite_rows", lambda suite: (rows[suite], None))
    monkeypatch.setattr(stages, "seed_bundle", lambda *a: {"schema": 1, "ranking_validation_ids": list(range(50))})
    first = stages.standard_bundle(g, 5)
    body = first.read_text()
    assert stages.standard_bundle(g, 5) == first                        # unchanged settings: the file of before
    ids = read_json(first)["candidate_ids"]
    rates = {i: 0.5 for i in ids}
    cached = stages.standard_bundle(g, 5, rates)
    assert stages.standard_bundle(g, 5, rates) == cached != first
    other = stages.standard_bundle(g, 5, {i: 0.25 for i in ids})
    assert other not in (first, cached) and set(read_json(other)["cached_rewards"][ids[0]]) == {0, 1}
    changed = json.loads(json.dumps(spec.load()))
    changed["standard_math"]["split_seed"] += 1
    monkeypatch.setattr(spec, "load", lambda: changed)
    second = stages.standard_bundle(g, 5)
    assert second != first and read_json(second)["candidate_ids"] != ids and first.read_text() == body
    assert stages.standard_bundle(g, 5) == second


def test_e10_adjusts_for_the_settings_that_are_not_measured():
    names = list("abc")
    assert analysis.whole_family({"a": {"p": 0.02}}, names) == {"a": pytest.approx(0.06)}
    full = {k: {"p": p} for k, p in zip(names, (0.01, 0.03, 0.02))}
    assert analysis.whole_family(full, names) == analysis.decision.holm({k: v["p"] for k, v in full.items()})
