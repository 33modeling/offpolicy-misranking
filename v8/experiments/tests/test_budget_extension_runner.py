"""Budget-capped extensions in the runner: the budget is read from the first extension update on
(X10/X26 extensions carry horizon = hard cap), and a last update that ends over the cap leaves the
state one update earlier indexed, so the budget endpoint is not pushed back to the last grid snapshot."""
import os
import unittest
from unittest import mock

os.environ.setdefault("V8_FSYNC", "0")
from helpers import HAS_CODE, tmpdir  # noqa: E402
from switching.common import read_json  # noqa: E402


@unittest.skipUnless(HAS_CODE, "code repository not available")
class BudgetExtension(unittest.TestCase):
    H, CAP = 50, 120

    def setUp(self):
        from switching import backends, coderepo, matrix as mx, smoke, spec
        from switching.engine import make_engine_class
        from switching.runner import execute_train
        srgc = coderepo.srgc()
        PE = make_engine_class(srgc)
        feat, ans, data = backends.toy_problem(0)
        self.cfg = spec.resolve("olmo_math", role="smoke", extra={
            "cohort_id": "t", "seeds": {"training": [5]},
            "training": {"matched_update_endpoint": self.H, "hard_safety_update_cap": self.CAP}})
        self.out = tmpdir()
        self.mx = mx
        self.ctx = smoke.toy_ctx(self.out, 5, srgc, PE, feat, ans, data, self.H)
        smoke.make_prefix(self.ctx, 5, 25, srgc)
        loc = smoke.Locator(self.out, self.cfg, 25)
        traj = mx.build_stage("bank-trajectory", self.cfg, loc, self.out, seeds=[5])[0][0]
        execute_train(traj, self.ctx)
        self.rid = traj["run_id"]
        self.snap = mx.parent_from_snapshot(self.out, self.rid, self.H)
        own = mx.snapshot_index(self.out, self.rid)[self.H]["own_continuation_gpu_seconds"]
        self.per_update = own / (self.H - 25)
        self.assertGreater(self.per_update, 0)

    def extension(self, horizon, budget):
        extra = {"initial_selector": "sr", "policy": {"policy": "never"}, "extension_of": self.rid}
        task = self.mx.train_task(self.cfg, role="smoke", seed=5, method_id="bank_sr_t025", parent=self.snap,
                                  horizon=horizon, stage="test-extension", budget_cap=budget, cost_offset=0.0,
                                  extra=extra)
        task["est_update_gpu_seconds"] = self.per_update
        return task

    def test_extension_with_cap_horizon_stops_at_budget(self):
        from switching.runner import execute_train
        task = self.extension(self.CAP, 2.5 * self.per_update)  # X10/X26 style: horizon = hard cap
        res = execute_train(task, self.ctx)
        self.assertLess(res["completed_updates"], self.H + 5)
        man = read_json(self.out / "runs" / task["run_id"] / "manifest.json")
        self.assertEqual(man["status"], "completed_budget")

    def test_last_update_over_budget_keeps_previous_state(self):
        from switching.budget import select_endpoint
        from switching.runner import execute_train
        last = self.H + 3
        task = self.extension(self.H, 1e9)  # X2 style: horizon = parent update

        def under_estimate(step, cumulative_cost=None, **kw):
            # toy costs are wall-clock: the cap is put just above the measured cost at last - 1, and the
            # update after it still starts (an estimate below its real cost), so it ends over the cap
            if step == last - 1:
                task["budget_cap_gpu_seconds"] = cumulative_cost * (1 + 1e-9)
            return step < last
        with mock.patch("switching.runner.should_continue", under_estimate):
            res = execute_train(task, self.ctx)
        budget = task["budget_cap_gpu_seconds"]
        self.assertEqual(res["completed_updates"], last)
        idx = self.mx.snapshot_index(self.out, task["run_id"])
        self.assertGreater(idx[last]["own_continuation_gpu_seconds"], budget)  # precondition: overshoot
        self.assertIn(last - 1, idx)
        self.assertLessEqual(idx[last - 1]["own_continuation_gpu_seconds"], budget)
        rows = [{"completed_update": u, "cumulative_cost": r["own_continuation_gpu_seconds"]} for u, r in idx.items()]
        self.assertEqual(select_endpoint(rows, budget)["endpoint"]["completed_update"], last - 1)
        self.assertFalse((self.out / "runs" / task["run_id"] / "budget-prev.pt").exists())

    def test_end_within_budget_adds_no_extra_snapshot(self):
        from switching.runner import execute_train
        task = self.extension(self.H, 1e9)  # never over the cap: stops at the hard cap
        res = execute_train(task, self.ctx)
        self.assertEqual(res["completed_updates"], self.CAP)
        idx = self.mx.snapshot_index(self.out, task["run_id"])
        self.assertEqual(sorted(idx), [self.H, self.H + 25, self.H + 50, self.CAP])
        self.assertFalse((self.out / "runs" / task["run_id"] / "budget-prev.pt").exists())

if __name__ == "__main__":
    unittest.main()
