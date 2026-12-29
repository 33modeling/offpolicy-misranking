"""Gemma 4 12B IT cohorts: locate the original seed 5-9 runs and check their runtime (as v9lib/llama.py for Llama).

The original Gemma runs (scripts/run_srgc_gemma4.sh -> srgc_research.dispatch.gemma4_it) used the unchanged
srgc_rebuttal Engine and checkpoint format with the Gemma adapter (srgc_research/dispatch/gemma4_it/adapter.py):
plans <root>/experiments/gemma4-12b-it-{math,mbpp}.json, root = $WORK/srgc-rebuttal/<extension> (storage.py),
per seed <run root>/seed-N/{prefix.pt, prefix-ready.json, run.json}; run.json records
implementation_sha256 = sha256(srgc_rebuttal digest + adapter_digest()).

Their arm results (run_experiment endpoints) were made by the base Engine with its own evaluation and cost files,
not by the V8 runner: no V8 run records, no evaluation records with the V8 identity, no retained states. So V10
trains the Gemma baselines again under the V8 runner from the same prefixes (stage e2) and reuses only the
prefixes, the input bundles (pool, validation, held-out split, reward cache) and the model snapshot.
Nothing here can run on CPU; the code path is the Llama one with the Gemma adapter and was not executed locally.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path

from v9lib import env
from v9lib.common import Blocked, allow_fake, read_json, v9c

ADAPTER = "srgc_research.dispatch.gemma4_it.adapter"
STORAGE = "srgc_research.dispatch.gemma4_it.storage"
RUNTIME = "srgc_research.dispatch.gemma4_it.runtime"
SEEDS = (5, 6, 7, 8, 9)


def plan_path(dataset, environ=None):
    storage = importlib.import_module(STORAGE)
    return Path(storage.default_root(environ or os.environ)) / "experiments" / f"gemma4-12b-it-{dataset}.json"


def expected_identity(code_root):
    from switching.coderepo import implementation_digest
    adapter = importlib.import_module(ADAPTER)
    digest = adapter.adapter_digest()
    return hashlib.sha256((implementation_digest(code_root) + digest).encode()).hexdigest(), digest


def locate(cohort):
    """Write v9/<cohort>/locator.json for a Gemma cohort, or raise Blocked with the exact reason."""
    from switching.common import atomic_write_json, sha256_file, utc_now
    dst = v9c(cohort) / "locator.json"
    fake = env.work() / "v9-fake-inputs" / f"{cohort}-locator.json"
    if allow_fake() and fake.is_file():
        if not dst.is_file():
            atomic_write_json(dst, read_json(fake))
        return read_json(dst)
    if dst.is_file():
        return read_json(dst)
    dataset = cohort.split("_", 1)[1]
    code = env.code_root()
    try:
        path = plan_path(dataset)
    except Exception as exc:  # noqa: BLE001
        raise Blocked(f"Gemma storage module unavailable: {type(exc).__name__}: {exc}") from None
    if not path.is_file():
        raise Blocked(f"Gemma plan not found: {path} (original Gemma IT runs not on this volume; "
                      "bash scripts/run_srgc_gemma4.sh makes the prefixes and the reward cache)")
    try:
        plan = importlib.import_module(ADAPTER).validate_extension(path, read_only=True)
    except Exception as exc:  # noqa: BLE001
        raise Blocked(f"Gemma plan rejected by the Gemma adapter: {type(exc).__name__}: {exc}") from None
    from srgc_rebuttal.plan import input_path
    from srgc_rebuttal.runtime import run_root
    identity, adapter_sha = expected_identity(code)
    out = {"cohort": cohort, "located_at": utc_now(), "profile": "gemma", "code": {"code_root": str(code)},
           "gemma_identity_expected": identity, "seeds": {}}
    problems = []
    for seed in SEEDS:
        folder = run_root(path, plan) / f"seed-{seed}"
        bundle = input_path(path, plan, seed)
        rec = {"plan_path": str(path), "plan_sha256": sha256_file(path), "folder": str(folder),
               "model": plan.get("model"), "model_revision": plan.get("model_revision"), "input_bundle": str(bundle)}
        ready, run = folder / "prefix-ready.json", folder / "run.json"
        if not bundle.is_file():
            problems.append(f"s{seed}: no input bundle {bundle}")
        if not ready.is_file():
            problems.append(f"s{seed}: no prefix-ready.json in {folder}")
        else:
            r = read_json(ready)
            rec.update(prefix_path=str(folder / "prefix.pt"), prefix_sha256=r["checkpoint_sha256"],
                       prefix_completed_updates=r["completed_updates"])
        if not run.is_file():
            problems.append(f"s{seed}: no run.json in {folder}")
        else:
            impl = read_json(run).get("implementation_sha256")
            ok = impl == identity and (not ready.is_file()
                                       or read_json(ready).get("implementation_sha256") in (None, impl))
            rec.update(run_implementation_sha256=impl, implementation_matches_code_root=ok,
                       runtime_selection={"mode": "gemma_adapter", "implementation_sha256": identity,
                                          "adapter_sha256": adapter_sha})
            if not ok:
                problems.append(f"s{seed}: run.json implementation {str(impl)[:12]} != current srgc_rebuttal+Gemma "
                                f"adapter digest {identity[:12]} (code or adapter bytes changed since the run)")
        out["seeds"][str(seed)] = rec
    if problems:
        raise Blocked("Gemma runtime not runnable: " + "; ".join(problems[:4]))
    atomic_write_json(dst, out)
    return out


def verify_child(seed_loc):
    identity, _ = expected_identity(env.code_root())
    if seed_loc.get("run_implementation_sha256") != identity:
        raise SystemExit("Gemma run identity differs from srgc_rebuttal + adapter digest of this checkout")


def activate_packages(seed_loc):
    """Before Torch / Transformers are imported in a rank: group-volume caches and the pinned package overlay of
    the original Gemma entry (srgc_research.dispatch.gemma4_it.entry). The overlay is installed once under a lease
    and only checked afterwards. As in the original rank wrapper (rank_runtime.py), an inherited
    PYTORCH_CUDA_ALLOC_CONF without expandable_segments gets it added; v9/run.sh sets it only when unset."""
    from srgc_research.dispatch.selection_resume import expandable_segments
    expandable_segments()
    storage = importlib.import_module(STORAGE)
    storage.setup_storage(Path(seed_loc["plan_path"]).absolute().parent.parent, os.environ, scan_tree=False)
    return importlib.import_module(RUNTIME).activate(os.environ)
