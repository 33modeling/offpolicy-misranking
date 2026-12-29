"""Same switch-v10 rule, rollback across two scoring blocks, no GPU."""
import toyrun
from switching.common import read_json, read_jsonl
from v9lib.checkpoints import protected_training
from v9lib.completion import check_train
from v10lib.engine import read_checks


def test_switch_rule_restores_verified_retained_step(tmp_path):
    fixture = toyrun.setup(tmp_path, horizon=53)
    base, cut = (toyrun.seq(fixture, role=name) for name in ("base", "cut"))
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
