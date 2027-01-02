"""Paths and imports shared by every V9 command.

V8 results are read from $V8_ROOT (default $WORK/v8) and never written. V9 writes only below
$V9_ROOT (default $WORK/v9). The V8 runner (v8/experiments/switching) and the frozen trainer
(V8_CODE_ROOT/srgc_rebuttal) are imported, not copied.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
V9_DIR = REPO / "v9"
V8_RUNNER = REPO / "v8" / "experiments"

# Cohorts with a V8 Branch Bank (the V8 queue builds them) and the Llama cohorts (new training in V9).
BANK_COHORTS = ("olmo_math", "olmo_mbpp", "qwen_mbpp", "qwen_math")
LLAMA_COHORTS = ("llama_math", "llama_mbpp")
X1_COHORTS = BANK_COHORTS + LLAMA_COHORTS
X2_COHORTS = ("olmo_math", "olmo_mbpp")
X3_COHORTS = ("olmo_math",)
X4_COHORT = "olmo_math"
X4_SEEDS = (10, 11, 12, 13, 14)
X5_UPDATES = (25, 50, 100, 175, 275)
DEV_COHORT = "olmo_math"           # tau is selected on this cohort only
TAU_TOLERANCE_PP = 0.5
HORIZON_X3 = 400
# X8 refresh-frequency control: SR-hold, Random-hold (from the 25-update prefix), Staged-hold (from the On
# trajectory at tau0); the batch chosen at each Alignment refresh is held for the same 25 updates.
X8_COHORTS = ("olmo_math", "olmo_mbpp")
# X9 online SR: SR whose reward cache is rebuilt from the current policy at every refresh (V8 sr_early_refreshed).
X9_COHORT = "olmo_math"
# X10 budget sensitivity of the switch-time rule: every tau, SR and Alignment scored at these fractions of the
# frozen V8 OLMo-3 MATH budget (fixed before any V9 result; 1.0 is the manuscript's B).
X10_COHORT = "olmo_math"
X10_FRACTIONS = (0.75, 1.25)
# X11 baseline: DAPO-style dynamic sampling (V8 method dynsample_early) from each seed's 25-update prefix.
X11_COHORTS = ("olmo_math", "olmo_mbpp")
# X12 public benchmarks (v9lib/bench.py): the update-275 snapshots of these arms in every cohort.
X12_ARMS = {"x1": ("random", "alignment", "sr", "staged"), "x11": ("dynamic_sampling",)}
# X13 warm-up control: Random until tau0, then SR (branch of the X1 Random run). X14 order reversal: SR until tau0
# (V8 SR branch snapshot), then Alignment. Design: paper repo v9/X13_X15_DESIGN.md (decision rules fixed before running).
X13_COHORTS = ("olmo_math", "olmo_mbpp")
X14_COHORTS = ("olmo_math",)
# X15 scale: 16 prompts per update, 160 candidates per draw, OLMo MATH seeds 5-9, branched design from the initial model.
X15_COHORT = "olmo_math"
# X16 Staged-refresh (SR cache rebuilt once at the switch) and X17 drift measurement on seeds 6-9; X18 (collect only)
# applies the rule fixed before the data: rebuild the cache at the switch when the update-25 success gain over the
# cache exceeds X18_THRESHOLD. Design: paper repo v9/X16_X18_DESIGN.md.
X16_COHORTS = ("qwen_mbpp", "olmo_math", "qwen_math", "olmo_mbpp")
X17_COHORTS = ("olmo_mbpp", "qwen_math", "qwen_mbpp")
X17_UPDATES = (25, 50, 275)
X18_THRESHOLD = 0.15
# X19-X22 reviewer controls (paper repo v9/X19_X22_DESIGN.md): X19 held-out reward curves of the four X1 arms at every
# retained snapshot; X20 the update-275 states re-scored with 32 responses from an independent generation stream;
# X21 Random-hold until tau0 then SR (branch of the X8 Random-hold run); X22 (collect only) switch-time transfer
# across cohorts, seed-bootstrap stability of the rule and multiplicity-adjusted switch-time contrasts.
X19_COHORTS = ("olmo_math", "olmo_mbpp", "qwen_math", "qwen_mbpp")
X19_ARMS = ("alignment", "sr", "staged", "random")
X19_EVERY = 25
X20_COHORTS = X19_COHORTS
X20_RESPONSES = 32
X20_SEED_PURPOSE = "reporting-evaluation-x20-r32"
X21_COHORTS = ("olmo_math", "olmo_mbpp")
X22_BOOTSTRAP = 2000
X22_BOOTSTRAP_SEED = 20261129
# X23-X24 (design: docs/SWITCH_V9_X23_X24_DESIGN.md; code v9/v9lib/x23_x24.py; entry `bash v9/run.sh`).
# x23: fresh seeds 10-14 (four arms, V8 prospective path as in X4) in the three cohorts that X4 did not cover,
# in this priority order. x24: learning-rate intervention on OLMo-3 MATH seeds 5-9 from the shared update-25
# prefix (the prefix keeps the original 1e-5); per rate one Alignment trajectory and SR / Staged branches.
X23_COHORTS = ("olmo_mbpp", "qwen_mbpp", "qwen_math")
X23_SEEDS = X4_SEEDS
X24_COHORT = "olmo_math"
X24_BASE = 1e-5                 # srgc_rebuttal.torch_backend AdamW lr of every V8/V9 run
X24_LR = (("lrx3", 3e-5), ("lrx03", 3e-6))   # tag (no dots: status keys split on '.'), AdamW lr from update 25
X24_SWITCH = (100, 150)         # extra Staged branches besides tau0 (switch-time shift under the rate change)
X24_MEASURE_UPDATES = (50, 175, 275)
X23_X24_STAGES = ("x23", "x24")
# 2026-12-16 revision (v9/AUDIT-2026-12-16.md, v9/DESIGN-REVISION-2026-12-16.md). New stage names; no earlier stage,
# task id, run id or result file changes, and the new work is queued after every earlier stage.
# x25: X12 on a MATH benchmark disjoint from the training pool (the MATH cohorts train on MATH-500 itself).
X25_COHORTS = ("olmo_math", "qwen_math")
# x26: equal compute, two corrections. (a) the X2 budget with Staged continued to B like SR (X2 scored Staged at 275
# when its cost was below B); (b) the V8 budget with the one-time reward-cache cost inside B for the arms that read
# the cache (SR, Staged).
X26_SYM_COHORTS = X2_COHORTS
X26_CACHE_COHORTS = BANK_COHORTS
# x27: phase controls from the initial model. Every earlier arm shares the Alignment prefix 0-25, so X13/X14/X21
# changed a single block (25-50). Here the whole phase before tau0 is SR, Random or (X1) Alignment.
X27_COHORT = "olmo_math"
# x28: published online baselines with their own data flow: DAPO dynamic sampling with reused rollouts, MoPPS.
X28_COHORT = "olmo_math"
X28_ARMS = {"dapo_reuse": "dynreuse_early", "mopps": "mopps_early"}
REVISION_STAGES = ("x25", "x26", "x27", "x28")
# switch-v10 (v10/README.md): the sequential switch rule. Planners, engine and report are in v10/v10lib; the stages
# run in this queue right after x1 (x1 holds the baselines they are compared with), in this order.
V10_DIR = REPO / "v10"
V11_DIR = REPO / "v11"
V10_STAGES = ("e1", "e2", "e3", "e5", "e4")
# switch-v11 (v11/README.md): the experiments of the 2026-12-27 plan that no earlier stage holds, after every V9 and V10 stage.
V11_STAGES = ("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19")
STAGES = ("freeze-tau", "x1", *V10_STAGES, "x2", "x5", "x3", "x4", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16",
          "x17", "x21", "x19", "x20", *X23_X24_STAGES, *REVISION_STAGES, *V11_STAGES, "collect")


def work():
    group = os.environ.get("GROUP_VOLUME") or "/group-volume"
    user = os.environ.get("OM_USER") or "minsoo3.kim"
    return Path(os.environ.get("OM_WORK") or f"{group}/{user}/offpolicy-misranking")


def v8_root():
    return Path(os.environ.get("V8_ROOT") or work() / "v8")


def v9_root():
    return Path(os.environ.get("V9_ROOT") or work() / "v9")


def code_root():
    """The frozen trainer checkout (same discovery order as the V8 launchers)."""
    for name in ("V8_CODE_ROOT", "OM_CODE_ROOT"):
        if os.environ.get(name) and (Path(os.environ[name]) / "srgc_rebuttal" / "srgc.py").is_file():
            return Path(os.environ[name]).resolve()
    for cohort in BANK_COHORTS:
        loc = v8_root() / cohort / "locator.json"
        if loc.is_file():
            try:
                saved = json.loads(loc.read_text()).get("code", {}).get("code_root")
            except (OSError, ValueError):
                saved = None
            if saved and (Path(saved) / "srgc_rebuttal" / "srgc.py").is_file():
                return Path(saved).resolve()
    if (REPO / "srgc_rebuttal" / "srgc.py").is_file():
        return REPO
    raise FileNotFoundError("the trainer checkout (srgc_rebuttal/srgc.py) was not found; set V8_CODE_ROOT")


def activate():
    """Make `switching` (V8 runner) and `srgc_rebuttal` (frozen trainer) importable."""
    root = code_root()
    os.environ.setdefault("V8_CODE_ROOT", str(root))
    for p in (str(V11_DIR), str(V10_DIR), str(V9_DIR), str(V8_RUNNER), str(root / "scripts"), str(root), str(root / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def cohort_python(cohort, fallback):
    """Same precedence as the V8 launchers (srgc_v8_nodes.cohort_python)."""
    names = ["V8_PYTHON_" + cohort.upper()]
    if cohort.startswith("qwen_"):
        names.append("QWEN_PYTHON")
    if cohort.startswith("llama_"):
        names.append("LLAMA_PYTHON")
    if cohort.startswith("gemma_"):
        names += ["GEMMA_PYTHON", "LLAMA_PYTHON"]   # the Gemma entry asks for the interpreter of the Llama job
    names.append({"math": "PAIR_PYTHON", "mbpp": "SWITCH_PYTHON"}.get(cohort.rsplit("_", 1)[-1], ""))
    names.append("V8_PYTHON")
    for name in names:
        if name and os.environ.get(name):
            return os.environ[name]
    return fallback
