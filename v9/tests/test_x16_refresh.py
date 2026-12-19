"""X16: a bank_srrefresh run whose cache rebuild failed is plain Staged and stays out of the Staged-refresh tables."""
import json
from types import SimpleNamespace

import pytest

from v9lib import env, stages
from v9lib.common import item


@pytest.mark.parametrize("event", ["failed", "committed"])
def test_x16_run_whose_cache_rebuild_failed_is_not_staged_refresh(tmp_path, monkeypatch, event):
    """bank_srrefresh keeps the initial cache when the rebuild fails twice (retain_previous_and_log): such a run is
    plain Staged, so its X16 cell stays pending instead of entering the Staged-refresh tables and X18."""
    from switching import cluster, matrix as mx
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    cohort, tau = env.X16_COHORTS[0], 75
    snap = {"kind": "snapshot", "run_id": "traj", "completed_update": tau, "path": str(tmp_path / "s.pt"),
            "sha256": "0" * 64, "state_hash": "1" * 64}
    monkeypatch.setattr(stages, "ensure_locator", lambda c: {"seeds": {}})
    monkeypatch.setattr(stages, "bank", lambda c, s, **k: SimpleNamespace(traj={"run_id": "traj"}))
    monkeypatch.setattr(mx, "parent_from_snapshot", lambda root, rid, u: dict(snap))
    monkeypatch.setattr(cluster, "ClusterLocator", lambda root, c: SimpleNamespace(interval=25))
    monkeypatch.setattr(stages, "eval_item", lambda stage, cohort, root, rid, u, key, loc=None:
                        item(stage, cohort, key, "ready", task={"run_id": rid, "update": u}))
    c = stages.cfg(cohort)
    seed = c["seeds"]["training"][0]
    task = mx.train_task(c, role="v9_x16", seed=seed, method_id=f"bank_srrefresh_t{tau:03d}", parent=snap,
                         horizon=c["training"]["matched_update_endpoint"], stage="x16-refresh", interval=25)
    rdir = tmp_path / "v9" / cohort / "runs" / task["run_id"]
    rdir.mkdir(parents=True)
    (rdir / "manifest.json").write_text(json.dumps({"status": "completed_horizon", "task": task}))
    rows = [{"completed_update": tau, "event": "failed", "attempt": 1}]
    if event == "committed":
        rows.append({"completed_update": tau, "event": "committed", "attempt": 2, "cache_id": "k"})
    else:
        rows.append({"completed_update": tau, "event": "failed", "attempt": 2})
    (rdir / "cache_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = [i for i in stages._x16_cohort(cohort, tau) if i.get("seed") == seed or str(i["key"]).startswith(f"s{seed}.")]
    keys = {i["key"]: i for i in got}
    assert keys[f"s{seed}.staged_refresh.train"]["state"] == "done"
    if event == "committed":
        assert f"s{seed}.staged_refresh.eval" in keys
    else:
        assert not any(k.endswith(".eval") for k in keys)
        blocked = keys[f"s{seed}.staged_refresh"]
        assert blocked["state"] == "blocked" and "cache refresh failed at 75" in blocked["reason"]
