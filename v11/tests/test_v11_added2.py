import json
from types import SimpleNamespace as NS

import pytest

from v9lib.common import read_json
from v11lib import added2, analysis, knights, runs, stages


def test_registered_puzzles_have_one_answer():
    records, cand, val, test = added2.puzzles()
    assert (len(cand), len(val), len(test)) == (400, 100, 300) and len({*cand, *val, *test}) == 800 == len(records)
    assert len({r["question"] for r in records.values()}) == 800
    k = added2.load()["knights"]
    import random
    rng = random.Random(1)
    for n in k["people"]:
        said, row = knights.puzzle(rng, n)
        world = [d == "1" for d in row["digits"]]
        assert knights.solutions(said) == [tuple(world)] and all(knights.holds(s, world) == world[i] for i, s in enumerate(said))
        assert len(row["digits"]) == n and f"one {n}-digit number" in row["question"]


def test_other_puzzles_than_the_registered_ones_start_nothing(monkeypatch):
    other = json.loads(json.dumps(added2.load()))
    other["knights"]["puzzle_seed"] += 1
    monkeypatch.setattr(added2, "load", lambda: other)
    with pytest.raises(added2.Blocked, match="records_sha256"):
        added2.puzzles()


@pytest.fixture
def g(tmp_path, monkeypatch):
    analysis.forget()
    monkeypatch.setattr(added2, "seed_bundle", lambda *a: {"schema": 1, "ranking_validation_ids": list(range(50))})
    s = NS(loc={"seeds": {str(i): {} for i in range(5, 10)}}, P=25, H=275, every=25, c={"cohort_id": "olmo_math"}, cl=NS(interval=25))
    g = NS(root=tmp_path, cohort="olmo_math", name="DEV", key="DEV:olmo_math", seeds=(5, 6, 7, 8, 9), s=s, stress=None)
    monkeypatch.setattr(runs, "group", lambda name, cohort: g)
    yield g
    analysis.forget()


def finish_cache(g, rate):
    task = added2.knights_cache(g, added2.knights_bundle(g, 5))
    folder = g.root / task["out_dir"]
    folder.mkdir(parents=True)
    rates = {i: rate(k) for k, i in enumerate(task["prompt_ids"])}
    (folder / "rows.jsonl").write_text("".join(json.dumps({"prompt_id": i, "rate": r, "responses": 8}) + "\n" for i, r in rates.items()))
    (folder / "summary.json").write_text(json.dumps({**{k: task[k] for k in ("task_id", "cohort_id", "training_seed", "completed_update", "responses",
                                                                             "snapshot_sha256")}, "rate": rates}))
    return rates


def test_puzzle_stage_opens_only_when_enough_puzzles_can_be_learned(g, monkeypatch):
    first = stages.f19_items()
    assert [i["state"] for i in first] == ["ready", "blocked"] and first[0]["task"]["input_bundle"].startswith(str(g.root))
    finish_cache(g, lambda k: 0.5 if k < 79 else 0.0)
    closed = stages.f19_items()
    assert closed[0]["state"] == "done" and closed[1]["gate"] == "closed" and "79 of 400" in closed[1]["reason"]


def test_puzzle_runs_read_the_measured_rates(g, monkeypatch):
    rates = finish_cache(g, lambda k: (k % 9) / 8)
    seen = []
    monkeypatch.setattr(added2, "knights_tasks", lambda g, seed, bundle: seen.append(bundle) or {"prefix": None, "A": None})
    items = stages.f19_items()
    assert len(seen) == 5 and len(set(seen)) == 5 and [i["state"] for i in items[1:]] == ["blocked"] * 10
    b = read_json(seen[0])
    assert all(sum(b["cached_rewards"][i]) == round(8 * rates[i]) for i in b["candidate_ids"])
    from srgc_rebuttal.plan import validate_inputs
    validate_inputs({**b, "schema": "srgc-inputs-v1"})             # what the GPU child checks before it loads the model
    assert b["ranking_validation_ids"] == b["validation_pool_ids"][:50] and not set(b["evaluation_ids"]) & set(b["candidate_ids"])


def test_observed_branch_needs_a_switch_and_the_chosen_rate(g, monkeypatch):
    monkeypatch.setattr(runs, "prefix", lambda g, seed: {})
    with pytest.raises(added2.Blocked, match="f9"):
        monkeypatch.setattr(runs, "frozen_dir", lambda: g.root)
        added2.observed_rate()
    (g.root / "cheap_observed.json").write_text(json.dumps({"chosen": {"kind": "observed", "rate": 0.5}}))
    made = []
    monkeypatch.setattr(added2.tasks, "train", lambda cfg, **k: made.append(k) or {"run_id": k["arm"], **k})
    monkeypatch.setattr(stages, "_train", lambda stage, g, task, key, **k: [{"key": key, "task": task}])
    monkeypatch.setattr(stages, "_snap", lambda *a: {"at": a[3]})
    monkeypatch.setattr(runs, "policy", lambda g, seed, name: runs.Policy([(g.root, "r", 25, 275, None, False)], switch=None if seed == 5 else 125))
    items = [i for i in stages.f17_items()]
    assert sum(i.get("gate") == "closed" for i in items) == 2        # seed 5 in both settings
    late = [k for k in made if k["arm"] == "s3_observed"]
    assert len(late) == 8 and all(k["base"] == "bank_sr_t125" and k["parent"] == {"at": 125} and k["block"]["batch"]["rate"] == 0.5 for k in late)


def test_replay_of_thinned_and_swapped_times(monkeypatch):
    seeds = (5, 6)
    paths = {5: [(u, -1.0) for u in range(25, 275, 25)], 6: [(u, 1.0) for u in range(25, 275, 25)]}
    monkeypatch.setattr(analysis, "DEV", [("DEV", "olmo_math")])
    monkeypatch.setattr(analysis, "_group", lambda k: NS(key=k, seeds=seeds))
    monkeypatch.setattr(analysis, "_paths", lambda k, s, kind: paths[s])
    monkeypatch.setattr(analysis, "bank_reward", lambda g, s, t: 50.0 if t is None else 60.0 - t / 25)
    res = {}
    text = "\n".join(added2.e22(res))
    row = res["E22"]["olmo_math"]
    from v11lib import rules
    own = rules.first(paths[5], rules.fires_s)
    half = rules.first(added2.thin(paths[5]), rules.fires_s)
    assert row["own"] == {5: own, 6: None} and row["thinned"] == {5: half, 6: None} and half % 50 == 0
    assert row["thinned_minus_own"] == pytest.approx(((own - half) / 25) / 2)
    assert row["swapped_minus_own"] == pytest.approx(((50 - (60 - own / 25)) + ((60 - own / 25) - 50)) / 2)
    assert "pending" not in text
