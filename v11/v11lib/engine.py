"""V11Engine: the additional arms of switch-v11, on top of the V10 SeqEngine (v10lib/engine.py, unchanged).

A task whose method carries `v11` = {"arm", "spec_sha256", ...} runs under this class. Keys of the block:

  rule      "T" | "N" | "B" (with the `v10` block, decide on): the stopping rule applied to the D values of the V10
            check; "B" accumulates D - lambda with `kappa`, a cost ratio fixed before the run
  config    fields of the trainer's Config that differ from the cohort (selection_interval, objective)
  stress    [[lo, hi, share], ...]: composition of the 40 candidates in a window of updates
  keep_cache  a fork goes on with the cache its parent had rebuilt (extension of a refreshed run)
  keep_sum  a fork of a main-rule run that has not switched goes on with the D values of its parent (f15)
  batch     how a Cached update picks its 4 prompts: {"kind": "observed" | "mixture" | "difficulty" | "periodic"}
  rotate    {"top": k}: an Alignment refresh keeps its k best prompts and every update draws 4 of them (f18)

Everything else (draws, seeds, scoring, training, snapshots, resume) is the code of the runs it is compared with.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from v10lib import rule as v10rule

from . import rules

DIFFICULTIES = (0.125, 0.375, 0.625, 0.875)


def make_v11_engine_class(seq_make):
    def make(srgc):
        Seq = seq_make(srgc)

        class V11Engine(Seq):
            def __init__(self, backend, candidate_ids, validation_ids, cached_rewards, *, method, config, **kw):
                self.x = dict(method.get("v11") or {})
                if self.x.get("config"):
                    config = dataclasses.replace(config, **self.x["config"])
                super().__init__(backend, candidate_ids, validation_ids, cached_rewards, method=method, config=config,
                                 **kw)
                self.x_p0 = {i: float(np.mean(cached_rewards[i])) for i in self.candidates}
                self.x_rate = dict(self.x_p0)       # `observed`: the rate each prompt is ranked by now
                self.x_picked = None
                self.x_top = None                   # `rotate`: the best prompts of the last refresh, best first
                if self.x.get("rotate") and not self.config.training_prompts <= int(self.x["rotate"]["top"]) <= self.config.scoring_prompts:
                    raise ValueError(f"v11 rotate {self.x['rotate']} does not fit the batch and the scored prompts")
                batch = self.x.get("batch") or {}
                if batch.get("kind", "observed") not in ("observed", "mixture", "difficulty", "periodic"):
                    raise ValueError(f"unknown v11 batch rule {batch}")
                if self.x.get("rule") and self.x["rule"] not in rules.ONLINE:
                    raise ValueError(f"unknown v11 stopping rule {self.x['rule']}")
                if self.x.get("rule") and not (self.seq or {}).get("decide"):
                    raise ValueError("a v11 stopping rule needs the deciding v10 block")
                half = len(self.candidates) // 2
                order = sorted(self.candidates, key=lambda i: (self.x_p0[i], i))
                self.x_hard, self.x_easy = order[:half], order[half:]

            # ---- draws
            def _draw_candidates(self):
                window = next((w for w in self.x.get("stress") or [] if w[0] <= self.step < w[1]), None)
                if window is None:
                    return super()._draw_candidates()
                n = self.config.scoring_prompts
                hard = int(round(float(window[2]) * n))
                rng = np.random.default_rng(srgc.stream_seed(self.config.seed, self.step, "v11-stress-draw"))
                ids = [*rng.choice(self.x_hard, hard, replace=False), *rng.choice(self.x_easy, n - hard, replace=False)]
                return tuple(str(ids[k]) for k in rng.permutation(n))

            def _x_pick(self, candidates):
                """The 4 prompts of a Cached update under `batch`, a pure function of the state and the draw."""
                spec, k = self.x["batch"], self.config.training_prompts
                position = {i: r for r, i in enumerate(self.sr_ranked_ids)}
                if spec["kind"] == "observed":
                    return tuple(sorted(candidates, key=lambda i: (abs(self.x_rate[i] - 0.5), position[i]))[:k])
                if spec["kind"] == "difficulty":
                    left, out = list(candidates), []
                    for j in range(k):
                        target = DIFFICULTIES[j % len(DIFFICULTIES)]
                        best = min(left, key=lambda i: (abs(self.x_p0[i] - target), position[i]))
                        out.append(best)
                        left.remove(best)
                    return tuple(out)
                eps = float(spec["epsilon"])
                w = np.asarray([self.x_p0[i] * (1 - self.x_p0[i]) for i in candidates], dtype=np.float64)
                uniform = np.full(len(w), 1.0 / len(w))
                p = eps * uniform + (1 - eps) * (w / w.sum() if w.sum() > 0 else uniform)
                rng = np.random.default_rng(srgc.stream_seed(self.config.seed, self.step, "v11-mixture"))
                return tuple(str(i) for i in rng.choice(list(candidates), k, replace=False, p=p / p.sum()))

            def _training_batch(self, selector, candidates):
                kind = (self.x.get("batch") or {}).get("kind")
                if self.phase != "sr" or kind in (None, "periodic"):
                    return super()._training_batch(selector, candidates)
                if self.x_picked is not None and self.x_picked["step"] == self.step:
                    return tuple(self.x_picked["train_ids"])
                return self._x_pick(candidates)

            def _x_rotated(self):
                rng = np.random.default_rng(srgc.stream_seed(self.config.seed, self.step, "v11-rotate"))
                picks = rng.choice(len(self.x_top["ids"]), self.config.training_prompts, replace=False)
                return [self.x_top["ids"][k] for k in sorted(int(k) for k in picks)]

            def _end(self, phase, started):
                if phase == "selection" and self.x.get("rotate") and (self.active_selection or {}).get("step") == self.step:
                    # the ranking of this refresh, longer than the 4 prompts the base engine keeps; same scores, same ties
                    ids, sel, val = self.active_selection["on_ids"], self._stash["selection"], self._stash["validation"]
                    v = np.stack([val[i] for i in self.validation]).mean(axis=0)
                    best = srgc.top_ids(ids, srgc.cosine_scores(np.stack([sel[i] for i in ids]), v), int(self.x["rotate"]["top"]),
                                        srgc.stream_seed(self.config.seed + 1000, self.step, "online-ties"))
                    self.x_top = {"step": self.step, "ids": list(best)}
                    self.active_selection["train_ids"] = self._x_rotated()
                return super()._end(phase, started)

            # ---- decision
            def _seq_check(self):
                name = self.x.get("rule")
                if name is None:
                    return super()._seq_check()
                t = self.step
                sel, val = self._stash.get("selection"), self._stash.get("validation")
                if sel is None or val is None or self._seq_half is None:
                    raise RuntimeError("v11 check: the refresh left no scored vectors")
                rec = self._seq_values(t, self.active_selection["on_ids"], sel, val, self._seq_half,
                                       self.active_selection["train_ids"], "forward")
                value = rec["D"]
                if name == "B":
                    kappa = float(self.x["kappa"])
                    lam = v10rule.budget_lambda(kappa, self.config.selection_interval, rec["mean_mbar"],
                                                rec["gain_cached"], float(self.seq_rule["c_kn"]["value"]))
                    rec.update(kappa_fixed=kappa, lambda_fixed=lam)      # never clipped, also when negative
                    value = rec["D"] - lam
                self.seq_forward.append(value)
                s, v = v10rule.sums(self.seq_forward)
                fire = bool(rules.ONLINE[name](self.seq_forward))
                rec.update(rule_value=value, stopping_rule=name, n=len(self.seq_forward), S=s, V=v,
                           t=v10rule.t_statistic(self.seq_forward), rule_fires=fire, decision="continue")
                if fire:
                    rec["decision"] = "switch"
                    self._seq_switch(t, rec, {"S": s, "V": v, "n": len(self.seq_forward)})
                self._seq_pending = rec

            # ---- update
            def update(self):
                spec, t = self.x.get("batch") or {}, self.step
                kind = spec.get("kind")
                if kind == "periodic":
                    # one Alignment pass at the start of every period; its batch serves one selection interval
                    inside = t % int(spec["period"]) < self.config.selection_interval
                    self.phase = "on_policy" if inside else "sr"
                if kind == "observed" and self.phase == "sr":
                    ids = self._x_pick(self._draw_candidates())
                    means = self._metered("rollout_preview", t, lambda: self._training_rollout_means(ids, t))
                    self.x_picked = {"step": t, "train_ids": list(ids), "means": means}
                if self.x.get("rotate") and self.phase == "on_policy" and t % self.config.selection_interval:
                    if self.x_top is None or self.x_top["step"] != self.active_selection["step"]:
                        raise ValueError(f"rotate at update {t} has no ranking of the last refresh")
                    self.active_selection["train_ids"] = self._x_rotated()
                ranked = self.sr_ranked_ids
                record = super().update()
                if self.x and self.sr_ranked_ids != ranked and record.get("metrics") is not None:
                    # a rebuilt cache: how much of the head of the ranking it replaced (kept in the update log)
                    record["metrics"]["cache_top100_replaced"] = 1 - len(set(ranked[:100]) & set(self.sr_ranked_ids[:100])) / 100
                if self.x_picked is not None:
                    seen = float(np.mean([self.x_picked["means"][i] for i in self.x_picked["train_ids"]]))
                    trained = (record.get("metrics") or {}).get("sample_reward")
                    rate = float(spec["rate"])
                    for i, r in self.x_picked["means"].items():
                        self.x_rate[i] = (1 - rate) * self.x_rate[i] + rate * r
                    record["observed_cache"] = {"means": dict(self.x_picked["means"]), "rate": rate,
                                                "same_rollouts": trained is not None and abs(trained - seen) < 1e-9}
                    self.x_picked = None
                if self.x.get("stress"):
                    drawn = record.get("on_ids") or record.get("training_candidate_ids") or []
                    hard = set(self.x_hard)
                    record["stress_hard_share"] = sum(i in hard for i in drawn) / len(drawn) if drawn else None
                return record

            # ---- state
            def state_dict(self):
                s = super().state_dict()
                if self.x:
                    s["v11"] = {"block": self.x, "rate": dict(self.x_rate)}
                    if self.x.get("rotate"):
                        s["v11"]["top"] = None if self.x_top is None else {"step": self.x_top["step"], "ids": list(self.x_top["ids"])}
                return s

            def load_state_dict(self, state, *, fork_arm=None):
                if fork_arm is not None and self.x.get("config"):
                    # a fork takes over model, optimizer and pools; only the named Config fields are its own
                    state = dict(state, config={**state["config"], **self.x["config"]})
                    if state["step"] % self.config.selection_interval == 0:
                        state["active_selection"] = None       # the first update of the fork scores anew
                keep = fork_arm is not None and self.x.get("keep_cache")
                if keep:       # continue Cached with the cache the parent run had rebuilt
                    self.sr_ranked_ids = tuple(state["sr_ranked_ids"])
                super().load_state_dict(state, fork_arm=fork_arm)
                if keep:
                    self.cache_state = dict(state["v8"]["cache_state"])
                if fork_arm is not None and self.x.get("keep_sum"):
                    saved = state.get("v10")
                    if not saved or saved["rule_sha256"] != self.seq["rule_sha256"] or saved["extra"]["switches"]:
                        raise ValueError("keep_sum continues an Alignment-phase run of the same rule file")
                    self.seq_forward = list(saved["forward"])
                if fork_arm is None and self.x:
                    saved = state.get("v11")
                    if not saved or saved["block"] != self.x:
                        raise ValueError("resume requires a checkpoint of the same v11 arm and settings")
                    self.x_rate = dict(saved["rate"])
                    self.x_top = saved.get("top")
                self.x_picked = None

        V11Engine.__name__ = "V11Engine"
        return V11Engine
    return make
