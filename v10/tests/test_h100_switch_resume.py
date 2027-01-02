"""Same switch-v10 rule, rollback across two scoring blocks, no GPU."""
import pytest
import toyrun
from switching.common import read_json, read_jsonl
from v9lib.checkpoints import protected_training
from v9lib.completion import check_train
from v10lib.engine import read_checks


@pytest.mark.parametrize("arm", ["seq", "three_v1", "budget_v1"])
def test_switch_rule_restores_verified_retained_step(tmp_path, arm, monkeypatch):
    # Hold measured cost adjustment fixed when comparing different wall-clock runs.
    from v10lib import rule
    monkeypatch.setattr(rule, "budget_lambda", lambda *args: 0.001)
    fixture = toyrun.setup(tmp_path, horizon=53)
    base, cut = (toyrun.seq(fixture, arm=arm, role=name) for name in ("base", "cut"))
    assert toyrun.run(fixture, base) == "completed_horizon"
    full = tmp_path / "runs" / base["run_id"]
    interrupted = tmp_path / "runs" / cut["run_id"]
    with protected_training(lambda *a, **kw: None):
        assert toyrun.run(fixture, cut, stop_after=50) == "interrupted"
        original = (interrupted / "snapshots.jsonl").read_bytes()
        (interrupted / "latest.pt").write_bytes(b"truncated")
        assert toyrun.run(fixture, cut) == "completed_horizon"
    assert read_json(interrupted / "manifest.json")["attempts"][-1]["start_update"] == 50
    assert (interrupted / "snapshots.jsonl").read_bytes().startswith(original)
    assert check_train(interrupted, cut, verify_bytes=True) == (25, 53)
    for filename in ("training_stats.jsonl", "decisions.jsonl"):
        def values(folder):
            return [{k: v for k, v in r.items() if k != "run_id"} for r in read_jsonl(folder / filename)]
        assert values(full) == values(interrupted)
    assert read_jsonl(full / "snapshots.jsonl")[-1]["identity"] == read_jsonl(interrupted / "snapshots.jsonl")[-1]["identity"]
    assert [(r["update"], r["decision"], r["D"]) for r in read_checks(full)] == [
        (r["update"], r["decision"], r["D"]) for r in read_checks(interrupted)]
