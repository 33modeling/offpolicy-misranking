import json

import pytest

from v9lib import env
from v9lib.stages import PLANNERS
from v11lib import after, outputs, runs, spec, stages, tasks


@pytest.fixture
def empty(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUP_VOLUME", str(tmp_path))
    monkeypatch.setenv("OM_USER", "u")
    for name in ("OM_WORK", "V8_ROOT", "V9_ROOT", "V9_ALLOW_FAKE"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_stages_are_the_last_ones_of_the_queue():
    assert env.STAGES[-15:-1] == env.V11_STAGES and env.STAGES[-1] == "collect"
    assert set(env.V11_STAGES) <= set(PLANNERS) and set(stages.TITLES) == set(env.V11_STAGES)
    from v9lib.status_view import STAGE_TITLES
    assert {n: STAGE_TITLES[n] for n in env.V11_STAGES} == stages.TITLES


def test_missing_inputs_are_named_and_start_nothing(empty):
    for name in env.V11_STAGES:
        items = PLANNERS[name]()
        assert items and all(i["state"] == "blocked" and i["reason"] and i["task"] is None for i in items), name


def test_report_is_written_without_any_result(empty):
    from v11lib import report
    path = report.write_report()
    text = path.read_text()
    assert "verdict: withheld" in text and "section not written" not in text and "record files not written" not in text
    have = {p.name for p in (path.parent / "v11").iterdir()}
    assert have == {"manifest.yaml", "runs.csv", "checks.csv", "cost.csv", "eval.csv.gz", "branches.csv", "paired.csv", "decision.json"}
    assert json.loads((path.parent / "v11" / "decision.json").read_text())["verdict"] == "withheld"


def test_a_setting_of_the_run_changes_the_run_id():
    import toyrun  # noqa: F401 - toy config only
    cfg = {"cohort_id": "olmo_math"}
    ids = set()
    for block in ({}, {"batch": {"kind": "mixture", "epsilon": 0.25}}, {"batch": {"kind": "mixture", "epsilon": 0.5}}):
        ids.add(tasks.measure_id("t", "c", 5, "x", "s", block))
    assert len(ids) == 3 and cfg


def test_frozen_file_is_written_once(tmp_path):
    f = tmp_path / "a.json"
    assert runs.frozen(f, lambda: {"value": 1}) == {"value": 1}
    assert runs.frozen(f, lambda: {"value": 2}) == {"value": 1}


def test_return_and_refresh_need_two_blocks_in_a_row(monkeypatch):
    class G:
        pass
    ds = {75: 1.0, 100: -1.0, 125: 1.0, 150: 1.0, 175: 1.0}
    monkeypatch.setattr(after, "probe", lambda g, s, r, u: {"check": {"D": ds[u]}})
    assert after.return_update(G, 5, "r", [75, 100, 125, 150, 175]) == (150, [75, 100, 125, 150])
    assert after.return_update(G, 5, "r", [75, 100, 125]) == (None, [75, 100, 125])
    monkeypatch.setattr(after, "threshold", lambda: {"threshold": 0.2})
    monkeypatch.setattr(after, "drift", lambda g, s, r, u: {"selected": {75: .3, 100: .2, 125: .3, 150: .21}[u]})
    assert after.refresh_update(G, 5, "r", [75, 100, 125, 150]) == (150, [75, 100, 125, 150])


def test_new_math_pool_shares_no_problem_with_math500():
    from srgc_rebuttal.build_inputs import normalized
    from v9lib import bench
    pool, tests = ({normalized(r[1]) for r in bench.suite_rows(s)[0]} for s in ("mathrest", "math500"))
    assert len(pool) == 500 and len(tests) == 500 and not pool & tests


def test_spec_keeps_the_registered_values():
    s = spec.load()
    assert s["fresh"]["open"] is False and s["bootstrap"]["draws"] == 10000 and s["simulation"]["paths"] == 10000
    assert s["budget"]["multiples"] == [0.75, 1.0, 1.25] and s["budget"]["cap"] == 400
    assert outputs.manifest([]).startswith("commit: ")


def test_equal_time_extension_keeps_the_mode_of_the_run(monkeypatch):
    """After update 275 a policy goes on in its last mode; REV and REF on an S3 run that never switched are Alignment."""
    from types import SimpleNamespace as NS
    g = NS(root="r", s=NS(H=275, every=25, c={}, cl=NS(interval=25)))
    monkeypatch.setattr(runs, "cost", lambda p, u: float(u))
    monkeypatch.setattr(stages, "_snap", lambda *a: {"sha256": "s"})
    from switching import matrix as mx
    monkeypatch.setattr(mx, "manifest", lambda *a: {"task": {"method": {"initial_selector": "on_policy"}}})
    monkeypatch.setattr(tasks, "train", lambda cfg, *, base, block, **k: {"base": base, "block": block})
    seg = [("r", "run", 25, 275, None, False)]

    def mode(name, switch, note=None):
        t = stages.extension(g, 5, name, runs.Policy(seg, switch=switch, note=note), 400.0)
        return t["base"], t["block"]
    never = "S3 never switched in this seed"
    for name in ("A", "T19", "S3", "T3", "N3", "B3"):
        assert mode(name, None) == ("on_continued", None), name
    for name in ("REV", "REF"):
        assert mode(name, None, never) == ("on_continued", None), name
        assert mode(name, 100, "the trigger never fired") == ("bank_sr_t275", None), name
    assert mode("REV", 100, "fork at 150") == ("on_continued", None)
    assert mode("REF", 100, "fork at 150") == ("bank_sr_t275", {"keep_cache": True})
    for name in ("C", "F50", "S3", "T19"):
        assert mode(name, 50) == ("bank_sr_t275", None), name
    assert mode("C", None) == ("bank_sr_t275", None) and mode("R", None) == ("uniform_early", None)
