"""Method registry: selector x transition policy x destination x cache policy (plan Code §5.2)."""

from __future__ import annotations

import re

from .common import sha256_json

PREFIX = 25


def method(method_id: str, *, frozen: dict | None = None, interval: int = 25, prefix: int = PREFIX) -> dict:
    """Resolve a method id to its specification. `frozen` supplies tuned values (read-only).

    `interval` is the selection/check cadence (25 in every cohort; smaller only in the tiny smoke).
    """
    frozen = frozen or {}
    m = None
    if method_id in ("on_continued", "on_monitored"):
        m = dict(initial_selector="on_policy", destination=None, policy={"policy": "never"},
                 family="on_continued", monitor=method_id == "on_monitored")
    elif method_id == "sr_early":
        m = dict(initial_selector="sr", destination=None, policy={"policy": "never"}, family="sr_early")
    elif method_id == "uniform_early":
        m = dict(initial_selector="uniform", destination=None, policy={"policy": "never"}, family="uniform_early")
    elif re.fullmatch(r"fixed_sr_t\d{3}", method_id):
        m = dict(initial_selector="on_policy", destination="sr",
                 policy={"policy": "fixed", "fixed_update": int(method_id[-3:])}, family="fixed_sr")
    elif method_id == "fixed_sr_tuned":
        tau = frozen.get("fixed_sr_tuned_tau")
        if tau is None:
            raise ValueError("fixed_sr_tuned requires frozen_tuning.json (development-selected tau)")
        m = dict(initial_selector="on_policy", destination="sr", policy={"policy": "fixed", "fixed_update": tau},
                 family="fixed_sr", tuned_from=frozen.get("tuning_hash"))
    elif re.fullmatch(r"(sr|uniform)_hold\d{3}", method_id):
        # V9 X8 refresh-frequency control: draw 40 candidates and pick 4 every `hold` updates (the draw of the
        # Alignment refresh at the same update), then train on the same 4 until the next refresh.
        dest = method_id.split("_")[0]
        m = dict(initial_selector=dest, destination=None, policy={"policy": "never"},
                 family=f"{dest}_hold", hold_interval=int(method_id[-3:]))
    elif method_id == "dynsample_early":
        # V9 X11 baseline: DAPO-style dynamic sampling. Each update the 40 drawn candidates are rolled out with the
        # current policy in draw order (chunks of 8, 8 responses); the first 4 with mixed rewards (0 < p < 1) train.
        m = dict(initial_selector="uniform", destination=None, policy={"policy": "never"}, family="dynamic_sampling",
                 dynamic_filter={"rule": "first_mixed_in_draw_order", "chunk": 8, "responses": "config",
                                 "fill": "unscored_then_rejected_in_draw_order"})
    elif method_id == "dynreuse_early":
        # V9 X28 baseline: DAPO dynamic sampling with the filter rollouts reused for training (Yu et al. 2025,
        # arXiv 2503.14476, Sec. 3.2, Eq. 11 and Algorithm 1: over-sample, keep the prompts whose sampled outputs are neither all correct
        # nor all wrong, train on those outputs). Batch slot j scans every training_prompts-th candidate of the
        # update's 40-candidate draw, starting at j, with the rollouts of the training stream (same seed, same
        # rank); the first candidate with mixed rewards trains, on rollouts identical to the scanned ones.
        m = dict(initial_selector="uniform", destination=None, policy={"policy": "never"}, family="dynamic_reuse",
                 rollout_reuse={"rule": "first_mixed_per_slot", "rollouts": "training_stream",
                                "fill": "first_candidate_of_slot"})
    elif method_id == "mopps_early":
        # V9 X28 baseline: MoPPS, uniform-prior top-k variant (Qu et al., KDD 2026, arXiv 2507.04632v5, Eq. 15-17
        # and Appendix C.3 MATH settings; sampler checked against thu-rllab/MoPPS 4110c5ab, as src/mopps.py).
        # Each update: candidate_multiplier x training_prompts candidates uniformly without replacement, one
        # Thompson draw per candidate from its Beta posterior, the training_prompts closest to the target train,
        # and the posteriors of the trained prompts take the success counts of their training rollouts.
        m = dict(initial_selector="uniform", destination=None, policy={"policy": "never"}, family="mopps",
                 posterior_sampling={"rule": "thompson_topk_squared_distance", "prior": [1.0, 1.0], "target": 0.5,
                                     "decay": 1.0, "candidate_multiplier": 16, "feedback": "training_rollouts"})
    elif re.fullmatch(r"bank_srhold_t\d{3}", method_id):
        # V9 X8 Staged-hold: branch of the On trajectory after update t that continues with SR-hold.
        m = dict(initial_selector="sr", destination=None, policy={"policy": "never"}, family="fixed_srhold",
                 branch_update=int(method_id[-3:]), hold_interval=interval)
    elif re.fullmatch(r"bank_srrefresh_t\d{3}", method_id):
        # V9 X16: branch of the On trajectory after update t that rebuilds the SR cache from the current policy once,
        # at the switch (pool x responses), and then continues with SR on that cache.
        m = dict(initial_selector="sr", destination=None, policy={"policy": "never"}, family="fixed_srrefresh",
                 branch_update=int(method_id[-3:]),
                 cache={"policy": "periodic_current", "refresh_interval": None, "refresh_origin": "entry_once",
                        "refresh_failure": "retain_previous_and_log", "max_attempts": 2})
    elif re.fullmatch(r"bank_(sr|uniform)_t\d{3}", method_id):
        dest = method_id.split("_")[1]
        m = dict(initial_selector=dest, destination=None, policy={"policy": "never"},
                 family="fixed_sr" if dest == "sr" else "fixed_uniform", branch_update=int(method_id[-3:]))
    elif re.fullmatch(r"srgc_(current|one_negative|two_negative|three_negative)(_c50)?", method_id):
        rule = re.sub(r"_c50$", "", method_id[len("srgc_"):])
        every = 2 * interval if method_id.endswith("_c50") else interval
        m = dict(initial_selector="on_policy", destination="sr",
                 policy={"policy": "sr_gc", "rule": rule, "check_interval": every, "first_check": every},
                 family="srgc", check_interval=every, first_check=every)
    elif method_id == "srgc_uniform_destination":
        m = dict(initial_selector="on_policy", destination="uniform",
                 policy={"policy": "sr_gc", "rule": "current", "check_interval": interval,
                         "first_check": interval}, family="srgc_uniform_destination")
    elif re.fullmatch(r"plateau_sr_eps\d{4}", method_id):
        eps = int(method_id[-4:]) / 1000.0
        m = dict(initial_selector="on_policy", destination="sr",
                 policy={"policy": "reward_plateau", "plateau": {"window_updates": interval, "epsilon": eps,
                         "consecutive_checks": 2, "check_interval": interval}}, family="plateau_sr")
    elif method_id == "plateau_sr_tuned":
        eps = frozen.get("plateau_epsilon")
        if eps is None:
            raise ValueError("plateau_sr_tuned requires a frozen epsilon")
        m = method(f"plateau_sr_eps{int(round(eps * 1000)):04d}", interval=interval, prefix=prefix)
        m["tuned_from"] = frozen.get("tuning_hash")
    elif method_id == "sampled_time_sr":
        m = dict(initial_selector="on_policy", destination="sr",
                 policy={"policy": "sampled_time", "sampled_update": None, "distribution_hash": None,
                         "schedule_seed": None}, family="sampled_time_sr")
    elif re.fullmatch(r"sr_early_refreshed_k\d{3}", method_id):
        m = dict(initial_selector="sr", destination=None, policy={"policy": "never"}, family="sr_refreshed",
                 cache={"policy": "periodic_current", "refresh_interval": int(method_id[-3:]),
                        "refresh_origin": "sr_entry_update", "refresh_failure": "retain_previous_and_log",
                        "max_attempts": 2})
    elif re.fullmatch(r"srgc_current_refreshed_k\d{3}", method_id):
        m = method("srgc_current", interval=interval, prefix=prefix)
        m["cache"] = {"policy": "periodic_current", "refresh_interval": int(method_id[-3:]),
                      "refresh_origin": "sr_entry_update", "refresh_failure": "retain_previous_and_log",
                      "max_attempts": 2, "scope": "after_transition_only"}
        m["family"] = "srgc"
    elif method_id == "switch_repeat_external":
        m = dict(initial_selector="on_policy", destination="sr", policy={"policy": "bidirectional"},
                 family="srgc", external_arm="switch_repeat")
    if m is None:
        raise ValueError(f"unknown method {method_id!r}")
    m.setdefault("cache", {"policy": "static_initial"})
    m.setdefault("monitor", False)
    m["method_id"] = method_id
    m["prefix_updates"] = prefix
    return m


def equivalent_key(m: dict, *, start_update: int):
    """Two specs with the same key are the same computation (dedupe; plan Code §8 E1)."""
    pol = m["policy"]
    if pol["policy"] == "fixed" and pol["fixed_update"] == start_update:
        core = {"selector": m["destination"], "start": start_update, "cache": m["cache"]}
    elif pol["policy"] == "never" or (pol["policy"] == "sampled_time" and pol.get("sampled_update") is None
                                      and pol.get("distribution_hash")):
        core = {"selector": m["initial_selector"], "start": start_update, "cache": m["cache"]}
    else:
        core = {k: m[k] for k in ("initial_selector", "destination", "policy", "cache")}
        core["start"] = start_update
        core["check"] = (m.get("check_interval"), m.get("first_check"))
    if m.get("hold_interval"):  # only hold methods carry the key, so every earlier key is unchanged
        core["hold_interval"] = m["hold_interval"]
    if m.get("dynamic_filter"):
        core["dynamic_filter"] = m["dynamic_filter"]
    for k in NEW_KEYS:
        if m.get(k):
            core[k] = m[k]
    return sha256_json(core)


# Keys carried only by the methods added on 2026-12-16 (X28); every earlier key and hash is unchanged.
NEW_KEYS = ("rollout_reuse", "posterior_sampling")
EXECUTION_FIELDS = ("initial_selector", "destination", "policy", "cache", "monitor", "check_interval",
                    "first_check", "prefix_updates")


def method_hash(m: dict) -> str:
    fields = {k: m.get(k) for k in EXECUTION_FIELDS}
    if m.get("hold_interval"):  # added only for hold methods: the hashes of all earlier methods stay the same
        fields["hold_interval"] = m["hold_interval"]
    if m.get("dynamic_filter"):  # same rule: only the X11 baseline carries it
        fields["dynamic_filter"] = m["dynamic_filter"]
    for k in NEW_KEYS:
        if m.get(k):
            fields[k] = m[k]
    return sha256_json(fields)
