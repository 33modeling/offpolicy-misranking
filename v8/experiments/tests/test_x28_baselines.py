"""V9 X28 baselines. dynreuse_early (DAPO dynamic sampling with reused rollouts): every batch slot takes the first
candidate of its own scan whose training-stream rollouts have mixed rewards, and training draws exactly those
rollouts. mopps_early (MoPPS, uniform prior, top-k): one Beta draw per candidate, the batch closest to 0.5, and the
success counts of the training rollouts enter the posteriors of the trained prompts once. Both: a resume gives the
same batches, and the hashes of all earlier methods are unchanged."""

import os
import unittest

import numpy as np

os.environ.setdefault("V8_FSYNC", "0")
from helpers import HAS_CODE, toy_setup  # noqa: E402


@unittest.skipUnless(HAS_CODE, "code repository not available")
class Baselines(unittest.TestCase):
    def setUp(self):
        self.srgc, self.PE, self.data, self.cfg, self.backend, self.prefix = toy_setup(seed=5, prefix_updates=25)

    def engine(self, mid, state=None, *, fork=True, record=None):
        from switching.engine import fork_arm_for
        from switching.methods import method
        m = method(mid)
        e = self.PE(self.backend(record) if record else self.backend(), self.data["candidate_ids"],
                    self.data["ranking_validation_ids"], self.data["cached_rewards"], method=m, config=self.cfg)
        e.load_state_dict(state or self.prefix, fork_arm=fork_arm_for(m) if fork else None)
        return e

    def draw(self, step):
        rng = np.random.default_rng(self.srgc.stream_seed(self.cfg.seed, step, "candidate-draw"))
        return list(rng.choice(self.data["candidate_ids"], self.cfg.scoring_prompts, replace=False))

    # ---- DAPO with reused rollouts
    def test_reuse_slots_take_their_first_mixed_candidate_and_train_on_the_scanned_rollouts(self):
        e = self.engine("dynreuse_early")
        n = self.cfg.training_prompts
        hist = [e.update() for _ in range(40)]
        for r in hist:
            draw = self.draw(r["checkpoint"])
            f = r["rollout_reuse"]
            means = f["scored_means"]
            self.assertEqual(r["training_candidate_ids"], draw)
            self.assertEqual(list(means), draw[:f["rounds"] * n])           # whole rounds, in draw order
            for j, i in enumerate(r["train_ids"]):
                slot = [x for x in draw[j::n] if x in means]
                mixed = [x for x in slot if 0 < means[x] < 1]
                self.assertEqual(i, mixed[0] if mixed else draw[j])
            self.assertEqual(f["kept_mixed"] + f["filled"], n)
            self.assertEqual(f["kept_mixed"], sum(0 < means[i] < 1 for i in r["train_ids"]))
            # the trained rollouts are the scanned ones: same batch mean, to the last bit of the mean of means
            self.assertTrue(f["same_rollouts"])
            self.assertAlmostEqual(r["metrics"]["sample_reward"], np.mean([means[i] for i in r["train_ids"]]), places=12)
            if not f["filled"]:  # stopped at the round that completed the batch
                last = max(draw.index(i) for i in r["train_ids"]) // n
                self.assertEqual(f["rounds"], last + 1)
        self.assertTrue(any(r["rollout_reuse"]["filled"] == 0 for r in hist))

    def test_reuse_scan_is_selection_cost(self):
        events = []
        e = self.engine("dynreuse_early", record=events.append)
        e.update()
        self.assertIn("selection", {ev.get("phase") for ev in events})
        self.assertNotIn("rollout_preview", {ev.get("phase") for ev in events})

    # ---- MoPPS
    def test_mopps_batch_is_the_thompson_top_k_and_feedback_enters_once(self):
        e = self.engine("mopps_early")
        c, n = self.cfg, self.cfg.training_prompts
        post = {}
        for _ in range(40):
            t = e.step
            r = e.update()
            rng = np.random.default_rng(self.srgc.stream_seed(c.seed, t, "mopps-candidate-draw"))
            cand = [str(i) for i in rng.choice(self.data["candidate_ids"], 16 * n, replace=False)]
            self.assertEqual(r["training_candidate_ids"], cand)
            self.assertEqual(len(set(cand)), 64)
            ab = np.asarray([post.get(i, (1.0, 1.0)) for i in cand])
            pred = np.random.default_rng(self.srgc.stream_seed(c.seed, t, "mopps-thompson")).beta(ab[:, 0], ab[:, 1])
            want = [cand[k] for k in np.argsort((pred - 0.5) ** 2, kind="stable")[:n]]
            self.assertEqual(r["train_ids"], want)
            f = r["posterior_sampling"]
            self.assertTrue(f["same_rollouts"])
            self.assertAlmostEqual(r["metrics"]["sample_reward"],
                                   sum(f["successes"].values()) / (n * c.responses), places=12)
            for i in want:
                a, b = post.get(i, (1.0, 1.0))
                post[i] = [a + f["successes"][i], b + c.responses - f["successes"][i]]
                self.assertEqual(f["posterior_after"][i], post[i])
        self.assertEqual(e.posterior, post)
        self.assertEqual(sum(a + b - 2 for a, b in post.values()), 40 * n * c.responses)  # every rollout counted once

    def test_mopps_preview_is_outside_the_algorithm_cost(self):
        from switching.ledger import METER_PHASES, REQUIRED
        events = []
        e = self.engine("mopps_early", record=events.append)
        e.update()
        self.assertIn("rollout_preview", {ev.get("phase") for ev in events})
        self.assertNotIn("selection", {ev.get("phase") for ev in events})
        self.assertNotIn("rollout_preview", METER_PHASES)      # booked as ("other", "startup")
        self.assertNotIn("startup", REQUIRED["mopps"])
        self.assertEqual(REQUIRED["dynamic_reuse"], REQUIRED["dynamic_sampling"])

    # ---- both
    def test_resume_gives_the_same_batches_and_posterior(self):
        for mid in ("dynreuse_early", "mopps_early"):
            a = self.engine(mid)
            full = [a.update()["train_ids"] for _ in range(20)]
            b = self.engine(mid)
            for _ in range(7):
                b.update()
            c = self.engine(mid, b.state_dict(), fork=False)
            self.assertEqual(full[7:], [c.update()["train_ids"] for _ in range(13)], mid)
            if mid == "mopps_early":
                self.assertEqual(a.posterior, c.posterior)

    def test_hashes_of_earlier_methods_unchanged(self):
        from switching.common import sha256_json
        from switching.methods import EXECUTION_FIELDS, NEW_KEYS, equivalent_key, method, method_hash
        for mid in ("on_continued", "sr_early", "uniform_early", "fixed_sr_t050", "bank_sr_t025", "srgc_current",
                    "sr_early_refreshed_k025", "sr_hold025", "uniform_hold025", "dynsample_early",
                    "bank_srrefresh_t050"):
            m = method(mid)
            for k in NEW_KEYS:
                self.assertNotIn(k, m)
            want = {k: m.get(k) for k in EXECUTION_FIELDS}
            for k in ("hold_interval", "dynamic_filter"):
                if m.get(k):
                    want[k] = m[k]
            self.assertEqual(method_hash(m), sha256_json(want))
        # pinned values of the methods the finished stages ran (computed on origin/master 522e3f4)
        self.assertEqual(PINNED, {mid: method_hash(method(mid))[:16] for mid in PINNED})
        ids = ("dynreuse_early", "mopps_early", "dynsample_early", "uniform_early")
        self.assertEqual(len({method_hash(method(i)) for i in ids}), 4)
        self.assertEqual(len({equivalent_key(method(i), start_update=25) for i in ids}), 4)


PINNED = {'on_continued': '53195fc597b8d076', 'on_monitored': 'c2a275d11c5d02d6', 'sr_early': 'fe94297a25e5c6c1',
          'uniform_early': 'ce944b06e1ea9927', 'fixed_sr_t050': '8d771d1046b7542c', 'bank_sr_t025': 'fe94297a25e5c6c1',
          'bank_sr_t050': 'fe94297a25e5c6c1', 'bank_uniform_t050': 'ce944b06e1ea9927',
          'srgc_current': '1b90cb626ff740de', 'sr_early_refreshed_k025': '30443363b67558f9',
          'sr_hold025': 'e089fbf1ee723a1a', 'uniform_hold025': '16938647ca1bb745',
          'bank_srhold_t050': 'e089fbf1ee723a1a', 'bank_srrefresh_t050': 'cb66107626ff2be9',
          'dynsample_early': '1b77339c8ae214c3'}

if __name__ == "__main__":
    unittest.main()
