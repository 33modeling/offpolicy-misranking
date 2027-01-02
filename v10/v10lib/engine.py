"""SeqEngine: the V10 arms on top of the V8 PolicyEngine (v8/experiments/switching/engine.py, unchanged).

A task whose method carries `v10` = {"arm", "rule_sha256", "decide", "refresh", "two_way"} runs under this subclass;
any other method behaves exactly as under PolicyEngine. Per Alignment refresh the engine asks the backend for the
half sums of the candidate gradients (v10lib/halves.py: same scoring call, same result), computes the check values
(v10lib/rule.py) inside the selection phase, and

  decide      switches to Cached at this update when the frozen rule fires: from then on the run is what a
              bank_sr_t<update> branch is (Cached every update, same draws, model and optimizer kept);
  refresh     (arm seq_refresh) after the switch, every `check_every` updates, compares the training-batch success
              rates since the switch with the cached rates of the same prompts and rebuilds the cache once through
              PolicyEngine._maybe_refresh_cache (the X16 path; meter phase cache_refresh);
  two_way     (arm seq2) after the switch, every `probe_every` updates, runs one Alignment scoring pass (selection
              phase, charged) and returns to Alignment when the mirrored rule fires over the probes;
  decide off  records only (the Alignment baselines of Llama and Gemma).

Every check is one record in engine state (`v10`, saved in latest.pt and every snapshot, so a resumed run continues
with the same D history) and one line of runs/<run_id>/seq_checks.jsonl, rewritten by rank 0 from that state.
`seq_pass()` runs the scoring part alone (stage e1: saved states, no training).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import rule as rule_mod

CHECKS_FILE = "seq_checks.jsonl"
REFRESH_CACHE = {"policy": "periodic_current", "refresh_interval": None, "refresh_origin": "entry_once",
                 "refresh_failure": "retain_previous_and_log", "max_attempts": 2}


def read_checks(run_dir):
    path = Path(run_dir) / CHECKS_FILE
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:      # a torn last line
            break
    return rows


def write_checks(run_dir, rows):
    path = Path(run_dir) / CHECKS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def make_seq_engine_class(base_make, *, run_dir_for=None, rule_path=None):
    """Replacement for switching.engine.make_engine_class. `run_dir_for(run_id)` -> directory of the check file."""

    def make(srgc):
        PE = base_make(srgc)

        class SeqEngine(PE):
            seq_default = None       # hooks: record-only block for plain Alignment runs of Llama and Gemma

            def __init__(self, backend, candidate_ids, validation_ids, cached_rewards, *, method, **kw):
                super().__init__(backend, candidate_ids, validation_ids, cached_rewards, method=method, **kw)
                self.seq = method.get("v10") or type(self).seq_default
                self.seq_implicit = "v10" not in method
                self.seq_checks, self.seq_forward, self.seq_probes = [], [], []
                self.seq_extra = {"refreshed_at": None, "returns": [], "drift": [], "switches": []}
                self._seq_due, self._seq_pending, self._seq_half, self._seq_cache = None, None, None, {}
                self._seq_refresh_at = None
                if self.seq is None:
                    return
                self.seq_rule, sha = rule_mod.load_rule(rule_path)
                if self.seq_implicit:
                    self.seq = {**self.seq, "rule_sha256": sha}
                if self.monitor:
                    raise ValueError("a v10 run does not measure the SR-GC contrast (monitor must be off)")
                if sha != self.seq["rule_sha256"]:
                    raise ValueError(f"v10 rule file of this checkout ({sha[:12]}) is not the one the task was "
                                     f"planned with ({self.seq['rule_sha256'][:12]}); pull the same commit on "
                                     "every node")
                if not hasattr(backend, "v10_split"):
                    raise ValueError("v10 arm needs the half-split backend wrapper (v10lib.halves)")
                if self.seq.get("decide") and self.destination != "sr":
                    raise ValueError("a deciding v10 arm needs destination sr")
                self._seq_p0 = {i: float(np.mean(cached_rewards[i])) for i in self.candidates}

            # ---- helpers
            def _seq_file(self):
                if run_dir_for is None or self.run_id is None or int(getattr(self.backend, "rank", 0) or 0) != 0:
                    return
                write_checks(run_dir_for(self.run_id), self.seq_checks)

            def _seq_values(self, t, on_ids, sel, val, half, train_ids, kind):
                c = self.config
                vs = np.stack([val[i] for i in self.validation])
                v = vs.mean(axis=0)
                pos = rule_mod.validation_halves(len(self.validation))
                vbar = {"1": vs[pos[0]].mean(axis=0), "2": vs[pos[1]].mean(axis=0)}
                # half means of the candidate gradient: p = (pbar^A + pbar^B) / 2
                pbar = {"A": np.stack([2.0 * half[i] for i in on_ids]),
                        "B": np.stack([2.0 * (sel[i] - half[i]) for i in on_ids])}
                m = {h + w: (pbar[h] @ vbar[w]).tolist() for h in "AB" for w in "12"}
                s = {h + w: srgc.cosine_scores(pbar[h], vbar[w]).tolist() for h in "AB" for w in "12"}
                a = [float(v @ sel[i]) for i in on_ids]
                a_a = [float(v @ half[i]) for i in on_ids]
                a_b = [float(v @ (sel[i] - half[i])) for i in on_ids]
                eligible = set(on_ids)
                order = [i for i in self.sr_ranked_ids if i in eligible]
                position = {i: r for r, i in enumerate(order)}
                n = len(on_ids)
                # q = Cached's key -|p0 - 1/2| (rule `q`, manuscript eq. sr); the rank form is kept for top-k
                q = [-abs(self._seq_p0[i] - 0.5) for i in on_ids]
                q_rank = [n - 1 - position[i] for i in on_ids]
                stats = rule_mod.check_statistics(m, s, a_a, a_b, q, c.training_prompts, q_rank=q_rank)
                info = getattr(self.backend, "v10_last", None) or {}
                return {"update": t, "kind": kind, "phase": self.phase, "candidate_ids": list(on_ids),
                        "m": m, "s": s, "a_a": a_a, "a_b": a_b, "a": a, "q": q, "q_rank": q_rank,
                        "cached_rate_initial": [self._seq_p0[i] for i in on_ids],
                        "cache_version": self.cache_state["version"],
                        "alignment_selected": list(train_ids), "cached_selected": order[:c.training_prompts],
                        **stats, "validation_norm": float(np.linalg.norm(v)),
                        "validation_half_norms": [float(np.linalg.norm(vbar["1"])), float(np.linalg.norm(vbar["2"]))],
                        "validation_half_prompts": [len(pos[0]), len(pos[1])],
                        "half_split": {k: info.get(k) for k in ("modes", "split_mode", "extra_seconds",
                                                                "extra_backward", "taps", "separate", "reused")},
                        "arm": self.seq["arm"], "rule_sha256": self.seq["rule_sha256"]}

            def _seq_cost(self, rec, pass_seconds):
                """Budget-aware value: D - lambda, rule `secondary.budget_aware`."""
                rec["selection_gpu_seconds"] = pass_seconds
                train = [r.get("training_gpu_seconds") for r in self.history
                         if isinstance(r.get("training_gpu_seconds"), (int, float))]
                per_update = sum(train) / len(train) if train else None
                if self.seq["arm"] == "budget_v1" and not train:
                    per_update = self.seq_extra.get("prefix_seconds")
                kappa = lam = None
                if per_update and pass_seconds is not None and per_update > 0:
                    kappa = pass_seconds / per_update
                    lam = rule_mod.budget_lambda(kappa, self.config.selection_interval, rec["mean_mbar"],
                                                 rec["gain_cached"], float(self.seq_rule["c_kn"]["value"]))
                rec.update(training_gpu_seconds_per_update=per_update, kappa=kappa, budget_lambda=lam,
                           D_budget_aware=None if lam is None else rec["D"] - lam)

            def _seq_switch(self, t, rec, out):
                decision = {"completed_update": t, "action": "switch", "reason": "v10_self_normalized_sum",
                            "rule_id": self.seq["arm"], "S": out["S"], "V": out["V"], "n": out["n"]}
                if self.seq["arm"] in ("three_v1", "budget_v1"):
                    decision["reason"] = "v10_" + self.seq["arm"]
                self._log_decision(decision)
                self._enter("sr", t, decision)
                self.switched_at = t          # the base engine trains this update with the Cached batch
                self.seq_probes = []
                self.seq_extra["switches"].append(t)

            def _seq_measure(self):
                """Forward check of the refresh that has just been scored (inside the selection phase)."""
                t = self.step
                sel, val = self._stash.get("selection"), self._stash.get("validation")
                if sel is None or val is None or self._seq_half is None:
                    raise RuntimeError("v10 check: the refresh left no scored vectors")
                return self._seq_values(t, self.active_selection["on_ids"], sel, val, self._seq_half,
                                       self.active_selection["train_ids"], "forward")

            def _seq_check(self, rec=None):
                if rec is None:
                    rec = self._seq_measure()
                t = self.step
                if self.seq["arm"] == "budget_v1":
                    # Include this pass, never the training step that follows the decision.
                    self._seq_cost(rec, self.costs["selection_gpu_seconds"] - self._before_pass)
                    # Timing can vary across ranks. Use one decision input on all ranks.
                    import sys
                    dist = sys.modules.get("torch.distributed")
                    if dist and dist.is_available() and dist.is_initialized():
                        payload = [{key: rec[key] for key in ("selection_gpu_seconds", "kappa",
                                    "training_gpu_seconds_per_update", "budget_lambda", "D_budget_aware")}]
                        dist.broadcast_object_list(payload, src=0)
                        rec.update(payload[0])
                    if rec["D_budget_aware"] is None or not np.isfinite(rec["D_budget_aware"]):
                        raise RuntimeError("budget_v1 requires measured selection and prior training times")
                    self.seq_forward.append(rec["D_budget_aware"])
                else:
                    self.seq_forward.append(rec["D"])
                out = rule_mod.decide(self.seq_forward)
                if self.seq["arm"] == "three_v1":
                    out["switch"] = len(self.seq_forward) >= 3 and max(self.seq_forward[-3:]) < 0
                rec.update(n=out["n"], S=out["S"], V=out["V"], t=rule_mod.t_statistic(self.seq_forward),
                           rule_fires=out["switch"], decision="continue")
                if not self.seq.get("decide"):
                    rec["decision"] = "record_only"
                elif out["switch"]:
                    rec["decision"] = "switch"
                    self._seq_switch(t, rec, out)
                self._seq_pending = rec

            def seq_pass(self, kind="measure"):
                """One Alignment scoring pass at the current state, without training: the refresh block of
                Engine.update (same draws, same seeds, same ranking). Returns the check values."""
                srgc_mod, c, t = srgc, self.config, self.step
                before = self.costs["selection_gpu_seconds"]
                started = self._begin("selection")
                self._seq_due = t
                try:
                    on_ids = self._draw_candidates()
                    gradients = self._vectors(on_ids, c.candidate_group_size, "selection")
                    half = self._seq_half
                    val = self._vectors(self.validation, c.responses, "validation")
                    v = np.stack([val[i] for i in self.validation]).mean(axis=0)
                    scores = srgc_mod.cosine_scores(np.stack([gradients[i] for i in on_ids]), v)
                    train_ids = srgc_mod.top_ids(on_ids, scores, c.training_prompts,
                                                 srgc_mod.stream_seed(c.seed + 1000, t, "online-ties"))
                    rec = self._seq_values(t, on_ids, gradients, val, half, train_ids, kind)
                    rec["cosine"] = scores.tolist()
                    self._seq_pending = rec           # the selection-end hook must not read this pass as a refresh
                finally:
                    self._end("selection", started)
                    self._seq_due = None
                self._seq_pending = None
                self._seq_cache = {("selection", t): (tuple(on_ids), gradients, half),
                                   ("validation", t): (tuple(self.validation), val, None)}
                self._seq_cost(rec, self.costs["selection_gpu_seconds"] - before)
                return rec

            def _seq_probe(self, t):
                """Two-way arm, Cached phase: one charged scoring pass; mirrored rule over the probes."""
                rec = self.seq_pass("probe")
                self.seq_probes.append(rec["D"])
                out = rule_mod.decide(self.seq_probes, direction=+1)
                rec.update(n=out["n"], S=out["S"], V=out["V"], t=rule_mod.t_statistic(self.seq_probes),
                           rule_fires=out["switch"], decision="stay_cached")
                if out["switch"]:
                    rec["decision"] = "return"
                    self._log_decision({"completed_update": t, "action": "return_to_alignment",
                                        "reason": "v10_self_normalized_sum_mirrored", "rule_id": self.seq["arm"],
                                        "S": out["S"], "V": out["V"], "n": out["n"]})
                    self.phase, self.switched_at, self.entry_update = "on_policy", None, None
                    self.seq_extra["returns"].append(t)
                    self.seq_forward = [rec["D"]]   # the forward rule starts again from this check
                else:
                    self._seq_cache = {}
                self.seq_checks.append(rec)
                self._seq_file()
                return rec["decision"] == "return"

            def _seq_drift(self, t):
                """seq_refresh arm, Cached phase: the frozen drift trigger; True when the cache is to be rebuilt."""
                since = self.transition_update
                rows = [r for r in self.history if r["completed_updates"] > since
                        and (r.get("metrics") or {}).get("sample_reward") is not None]
                batch = [float(r["metrics"]["sample_reward"]) for r in rows]
                cached = [float(np.mean([self._seq_p0[i] for i in r["train_ids"]])) for r in rows]
                value, signed = rule_mod.drift(batch, cached)
                spec = self.seq_rule["refresh"]
                fire = value is not None and value > float(spec["threshold"])
                self.seq_extra["drift"].append({"update": t, "updates": len(rows), "mean_abs_difference": value,
                                                "mean_difference": signed, "threshold": spec["threshold"],
                                                "rebuild": bool(fire)})
                return fire

            # ---- PolicyEngine / Engine overrides
            def _vectors(self, ids, group_size, purpose):
                hit = self._seq_cache.get((purpose, self.step))
                if hit is not None and hit[0] == tuple(ids):
                    # the probe of this update already scored these prompts with the same seeds: not scored twice
                    self._stash[purpose] = hit[1]
                    if purpose == "selection":
                        self._seq_half = hit[2]
                    return hit[1]
                want = self.seq is not None and purpose == "selection" and self._seq_due == self.step
                if not want:
                    return super()._vectors(ids, group_size, purpose)
                self.backend.v10_split = True
                try:
                    result = super()._vectors(ids, group_size, purpose)
                finally:
                    self.backend.v10_split = False
                last = getattr(self.backend, "v10_last", None)
                if not last or set(last["half_a"]) != set(ids):
                    raise RuntimeError("v10: the backend returned no half sums for the scored candidates")
                self._seq_half = {i: np.asarray(last["half_a"][i], dtype=np.float64) for i in ids}
                return result

            def _end(self, phase, started):
                if (phase == "selection" and self.seq is not None and self._seq_due == self.step
                        and self._seq_pending is None):
                    if self.seq["arm"] == "budget_v1":
                        rec = self._seq_measure()
                        result = super()._end(phase, started)
                        self._seq_check(rec)
                        return result
                    self._seq_check()
                return super()._end(phase, started)

            def _maybe_refresh_cache(self, t):
                if self._seq_refresh_at != t:
                    return super()._maybe_refresh_cache(t)
                method, entry = self.method, self.entry_update
                self.method, self.entry_update = {**method, "cache": dict(REFRESH_CACHE)}, t
                try:
                    super()._maybe_refresh_cache(t)
                finally:
                    self.method, self.entry_update = method, entry
                if self.cache_state["version"] == f"refresh@{t}":
                    self.seq_extra["refreshed_at"] = t
                self.seq_extra["drift"][-1]["committed"] = self.cache_state["version"] == f"refresh@{t}"
                self._seq_refresh_at = None

            def update(self):
                if self.seq is None:
                    return super().update()
                t, c = self.step, self.config
                self._seq_pending, self._seq_half, self._seq_refresh_at = None, None, None
                self._seq_cache = {k: v for k, v in self._seq_cache.items() if k[1] == t}
                returned = False
                if self.phase == "sr" and self.transition_update is not None and t > self.transition_update:
                    gap = t - self.transition_update
                    if (self.seq.get("two_way") and t % c.selection_interval == 0
                            and gap % int(self.seq_rule["two_way"]["probe_every"]) == 0):
                        returned = self._seq_probe(t)
                    if (not returned and self.seq.get("refresh") and self.seq_extra["refreshed_at"] is None
                            and gap % int(self.seq_rule["refresh"]["check_every"]) == 0
                            and not any(d["update"] == t for d in self.seq_extra["drift"])):
                        if self._seq_drift(t):
                            self._seq_refresh_at = t
                    elif (not returned and self.seq.get("refresh") and self.seq_extra["refreshed_at"] is None
                          and any(d["update"] == t and d["rebuild"] for d in self.seq_extra["drift"])):
                        self._seq_refresh_at = t      # the trigger row of this update exists already
                due = self.phase == "on_policy" and t % c.selection_interval == 0 and not returned
                self._seq_due = t if due or returned else None
                if returned:
                    self._seq_pending = {"skip": True}     # this update's refresh reuses the probe: no second check
                self._before_pass = self.costs["selection_gpu_seconds"]
                record = super().update()
                rec = self._seq_pending
                self._seq_due, self._seq_pending = None, None
                if rec is not None and not rec.get("skip"):
                    rec["cosine"] = list(record.get("ranking_scores") or [])
                    if self.seq["arm"] != "budget_v1":
                        self._seq_cost(rec, record.get("selection_gpu_seconds"))
                    self.seq_checks.append(rec)
                    self._seq_file()
                    record["v10"] = {"D": rec["D"], "S": rec["S"], "V": rec["V"], "n": rec["n"],
                                     "decision": rec["decision"]}
                    if rec["decision"] == "switch":
                        record["switched"] = True
                return record

            def state_dict(self):
                s = super().state_dict()
                if self.seq is not None:
                    s["v10"] = {"arm": self.seq["arm"], "rule_sha256": self.seq["rule_sha256"],
                                "checks": [dict(r) for r in self.seq_checks], "forward": list(self.seq_forward),
                                "probes": list(self.seq_probes),
                                "extra": json.loads(json.dumps(self.seq_extra))}
                return s

            def load_state_dict(self, state, *, fork_arm=None):
                super().load_state_dict(state, fork_arm=fork_arm)
                if self.seq is None:
                    return
                self._seq_cache = {}
                if fork_arm is None:
                    saved = state.get("v10")
                    if saved is None and self.seq_implicit:
                        saved = {"arm": self.seq["arm"], "rule_sha256": self.seq["rule_sha256"], "checks": [],
                                 "forward": [], "probes": [], "extra": dict(self.seq_extra)}
                    if saved and self.seq_implicit and saved["rule_sha256"] != self.seq["rule_sha256"]:
                        # a record-only baseline: the rule file decides nothing in it. The records keep their own
                        # rule_sha256 (readers take those of the current file); the accumulated sum starts again.
                        saved = {**saved, "rule_sha256": self.seq["rule_sha256"], "forward": []}
                    if not saved or (saved["arm"], saved["rule_sha256"]) != (self.seq["arm"],
                                                                             self.seq["rule_sha256"]):
                        raise ValueError("resume requires a checkpoint of the same v10 arm and rule file")
                    self.seq_checks = [dict(r) for r in saved["checks"]]
                    self.seq_forward, self.seq_probes = list(saved["forward"]), list(saved["probes"])
                    self.seq_extra = json.loads(json.dumps(saved["extra"]))
                else:
                    self.seq_checks, self.seq_forward, self.seq_probes = [], [], []
                    self.seq_extra = {"refreshed_at": None, "returns": [], "drift": [], "switches": []}
                    if self.seq["arm"] == "budget_v1":
                        times = [r.get("training_gpu_seconds") for r in state.get("history", [])]
                        if times and all(isinstance(t, (int, float)) and t > 0 for t in times):
                            self.seq_extra["prefix_seconds"] = sum(times) / len(times)
                self._seq_file()

        SeqEngine.__name__ = "SeqEngine"
        return SeqEngine
    return make
