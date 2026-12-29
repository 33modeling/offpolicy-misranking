#!/usr/bin/env python3
"""torchrun child for one V9 task (one process per GPU).

    torchrun --standalone --nproc_per_node=4 v9/child.py --cohort olmo_math --task-file <task.json> --root $V9_ROOT

Task kinds:
  train     V8 execute_train (fork from a retained V8/V9 state, resumable from latest.pt)
  evaluate  V8 execute_eval  (immutable final-split evaluation of one retained snapshot)
  measure   v9lib.measure.execute_measure (X5; scoring and log-probs only, no optimizer step)
  bench     v9lib.bench.execute_bench (X12; public-benchmark evaluation of one retained snapshot)
  v11_rates, v11_grams  v11lib.measure.execute (switch-v11; fresh success rates, per-response gradients)
  v10_score v10lib.score.execute_score (switch-v10 e1; one Alignment scoring pass on a saved state)
A training whose method carries a `v10` block (arms seq, seq_refresh, seq2) and the plain Alignment runs of the
Llama and Gemma cohorts run under v10lib (half sums inside the scoring pass, SeqEngine); see v10/README.md.

OLMo/Qwen cohorts reuse v8/experiments/cluster_child.py unchanged (model loading, LoRA, verifier
runtime, attention, protected rollouts); only the task dispatch is extended to `measure`.
Llama cohorts enter the original Llama adapter contexts (see v9lib/llama.py). A fake locator
(local CPU checks only, V9_ALLOW_FAKE=1) builds the code repository's ToyBackend or a tiny OLMo-3.
Exit codes follow the V8 child: 75 = busy elsewhere or interrupted (resumable), written to $V8_EXIT_FILE.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v9lib import env  # noqa: E402

env.activate()


def dispatch_factory(original_train, beta=None):
    from switching.runner import Interrupted, StopRequested
    from v9lib.measure import execute_measure

    def dispatch(task, ctx):
        if task.get("kind") == "measure":
            return execute_measure(task, ctx, beta=beta)
        if task.get("kind") == "bench":
            from v9lib.bench import execute_bench
            return execute_bench(task, ctx)
        if task.get("kind") == "v10_score":
            from v10lib.score import execute_score
            return execute_score(task, ctx)
        if str(task.get("kind")).startswith("v11_"):
            from v11lib.measure import execute
            return execute(task, ctx)
        try:
            from v9lib.checkpoints import protected_training
            from v9lib.operations import progress
            with protected_training(progress):
                return original_train(task, ctx)
        except (Interrupted, StopRequested):
            # The trainer can be stopped in a short block or an optimizer update
            # after a long scoring pass returned, outside the pass's stop handler.
            flush = getattr(ctx.backend, "_v9_save_pending", None)
            if flush is not None:
                flush()
            raise
    return dispatch


def install_hangup_handler():
    # torchrun forwards SIGHUP when the terminal closes. The V8 handlers
    # and their watchdog understand SIGTERM/SIGINT. Route the hangup through
    # that same stop path without modifying the frozen training runtime.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: signal.raise_signal(signal.SIGTERM))


def v8_entry_fixes(root, task_id, *, repairs=True):
    """The cluster fixes V8 runs every task with (scripts/v8_task_entry.py), for V9 tasks too:

    - the 30-min periodic faulthandler dump that cluster_child.install_diagnostics arms is cancelled: its watchdog
      thread walks every thread's frames without the GIL and SIGSEGVs a rank on Python 3.12 (every V8 native crash
      11-08..11-16 ended 30/60/90 min after start). SIGUSR1 and fatal-signal dumps stay;
    - the NCCL wait limit (srgc_rebuttal pins 1800 s) is raised to V8_COLLECTIVE_TIMEOUT_SECONDS (default 6 h), so a
      rank that waits for a slower rank's generation does not abort;
    - a rank that dies of a native signal writes its stack to $V9_ROOT/.state/progress/<task>/native-fault-rank-N-*.log
      (the worker puts the crash place into the failure reason);
    - V8's runtime repairs (checkpoint, memory and MBPP checker launch fixes; no scoring change), OLMo/Qwen only.
    V8_PERIODIC_STACK_DUMP=1 keeps the old periodic dump. Returns the names of the fixes applied."""
    import faulthandler
    sys.path.insert(0, str(env.REPO / "scripts"))   # this checkout's entry (the V8 launcher uses its own sibling)
    import v8_task_entry as entry
    os.environ.setdefault("SRGC_PROGRESS_DIR", str(Path(root) / ".state" / "progress" / task_id))
    entry.install_native_fault_handler()
    done = ["native-fault-log"]
    if entry.disable_periodic_stack_dump():
        done.append("periodic-stack-dump-off")
    if entry.extend_collective_timeout() is not None:
        done.append("collective-timeout")
    import cluster_child
    original = cluster_child.install_diagnostics
    if not getattr(original, "_v9_fixed", False):
        def install_diagnostics(*a, **k):
            handle = original(*a, **k)
            if os.environ.get("V8_PERIODIC_STACK_DUMP") != "1":
                faulthandler.cancel_dump_traceback_later()
            entry.install_native_fault_handler()   # cluster_child rebinds the fatal-signal file; restore ours
            return handle
        install_diagnostics._v9_fixed = True
        cluster_child.install_diagnostics = install_diagnostics
    if repairs:
        entry.install_runtime_repairs()
        done.append("runtime-repairs")
    return done


PLAN_OVERRIDE_KEYS = ("training_prompts", "scoring_prompts_per_set")


def install_plan_overrides(overrides):
    """X15: the task changes only the prompts per update and the candidates per draw of the code-repo plan.
    cluster_child imports srgc_rebuttal.plan.load_plan after activating the code-repo runtime, so the wrapper is
    installed on that activation; every other plan field is unchanged."""
    bad = set(overrides) - set(PLAN_OVERRIDE_KEYS)
    if bad:
        raise SystemExit(f"plan_overrides: unsupported keys {sorted(bad)}")
    from switching import coderepo

    def patch():
        import srgc_rebuttal.plan as plan_mod
        if getattr(plan_mod.load_plan, "_v9_overrides", False):
            return
        load = plan_mod.load_plan

        def load_plan(*pa, **pk):
            plan = dict(load(*pa, **pk))
            plan.update(overrides)
            return plan
        load_plan._v9_overrides = True
        plan_mod.load_plan = load_plan

    def wrap(fn):
        def run(*a, **k):
            out = fn(*a, **k)
            patch()  # after activation the (possibly saved) srgc_rebuttal is the one cluster_child imports
            return out
        return run
    coderepo.activate = wrap(coderepo.activate)
    coderepo.activate_source_runtime = wrap(coderepo.activate_source_runtime)


LR_STATE = {"lr": None, "applied": 0}


def _set_lr(optimizer):
    for g in optimizer.param_groups:
        g["lr"] = LR_STATE["lr"]
    LR_STATE["applied"] += 1
    if LR_STATE["applied"] <= 2 and os.environ.get("RANK", "0") == "0":
        print(f"X23-X24 child: AdamW learning rate set to {LR_STATE['lr']:.3g} ({type(optimizer).__name__})", flush=True)


def install_lr_override(lr):
    """X23-X24 x24: every torch optimizer in this child gets lr after it is built and after every
    load_state_dict (a fork or a resume restores the saved param_groups, whose lr is the parent's 1e-5). The trainer
    (srgc_rebuttal.torch_backend) builds one AdamW over the LoRA parameters and no other optimizer, so this changes
    the policy learning rate only. Patched on torch itself, so it holds for any activated srgc_rebuttal copy."""
    import torch
    lr = float(lr)
    if not (0 < lr < 1):
        raise SystemExit(f"learning_rate_override out of range: {lr}")
    LR_STATE["lr"] = lr
    opt = torch.optim.Optimizer
    if getattr(opt.load_state_dict, "_x24", False):
        return
    load, init = opt.load_state_dict, torch.optim.AdamW.__init__

    def load_state_dict(self, state_dict):
        out = load(self, state_dict)
        _set_lr(self)
        return out

    def adamw_init(self, *a, **k):
        init(self, *a, **k)
        _set_lr(self)
    load_state_dict._x24 = True
    opt.load_state_dict = load_state_dict
    torch.optim.AdamW.__init__ = adamw_init


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--task-file", required=True, type=Path)
    ap.add_argument("--root", required=True, help="V9 root ($WORK/v9)")
    args = ap.parse_args()
    from v9lib import source
    if not source.child_is_current():        # git pull between the start of the worker and this task
        if os.environ.get("RANK", "0") == "0":
            from switching.runner import write_exit_marker
            write_exit_marker(75, "code_changed")
            print("V9 child: the checkout no longer holds the files the worker was started from; the worker starts again "
                  "from the new ones, then this task", flush=True)
        raise SystemExit(75)
    task = json.loads(args.task_file.read_text())["tasks"][0]
    task_id = task.get("task_id") or task["run_id"]
    loc = json.loads((Path(args.root) / args.cohort / "locator.json").read_text())
    seed_loc = loc["seeds"][str(task["training_seed"])]
    if seed_loc.get("fake"):
        if os.environ.get("V9_ALLOW_FAKE") != "1":
            raise SystemExit("fake locator on a real run root; refusing")
        if task.get("learning_rate_override") is not None:
            install_lr_override(task["learning_rate_override"])
        from fake.fake_child import main as fake_main
        return fake_main(args, task, seed_loc)
    gemma_cohort = args.cohort.startswith("gemma_")
    if gemma_cohort:   # caches and the pinned package overlay, before Torch / Transformers are imported
        from v10lib import gemma
        gemma.activate_packages(seed_loc)
    from switching import runner
    install_hangup_handler()
    fixes = v8_entry_fixes(args.root, task_id, repairs=not args.cohort.startswith(("llama_", "gemma_")))
    if os.environ.get("RANK", "0") == "0":
        print(f"V9 child: V8 entry fixes {', '.join(fixes)}", flush=True)
    import cluster_child  # v8/experiments/cluster_child.py (unchanged)
    from v9lib import collective_watch, rank_runtime
    collective_watch.install()
    rank_runtime.install(cluster_child)  # below the v10 per-response observer
    if task.get("input_bundle"):   # switch-v11 f11: the same cohort on another prompt split
        load_bundle = cluster_child.load_bundle
        cluster_child.load_bundle = lambda _path: load_bundle(task["input_bundle"])
    from v9lib import eval_resume
    if eval_resume.install(cluster_child, Path(args.root) / args.cohort, task) and os.environ.get("RANK", "0") == "0":
        print("V9 child: evaluation saves its finished questions on an adaptive interval and continues from them after a kill", flush=True)
    from v9lib import bounded_verify
    if bounded_verify.install(cluster_child) and os.environ.get("RANK", "0") == "0":
        print(f"V9 child: math verifier runs in a worker process, one call ends within "
              f"{bounded_verify.hard_seconds():.0f}s (V9_VERIFY_HARD_SECONDS)", flush=True)
    from v10lib import hooks as v10_hooks   # below step-resume: a prompt that is reused keeps its saved half
    if v10_hooks.install(cluster_child, Path(args.root) / args.cohort, task) and os.environ.get("RANK", "0") == "0":
        print("V10 child: half sums of the candidate gradients are taken inside the scoring pass (v10/README.md)", flush=True)
    from v9lib import step_resume
    if step_resume.install(cluster_child, Path(args.root) / args.cohort, task) and os.environ.get("RANK", "0") == "0":
        print("V9 child: long scoring and cache blocks save on an adaptive interval and continue after a kill", flush=True)
    if args.cohort.startswith("llama_"):
        from v9lib.llama_child import main as llama_main
        runner.execute_train = dispatch_factory(runner.execute_train)
        return llama_main(args, task_id)
    if gemma_cohort:
        from v10lib.gemma_child import main as gemma_main
        runner.execute_train = dispatch_factory(runner.execute_train)
        return gemma_main(args, task_id)
    runner.execute_train = dispatch_factory(runner.execute_train)
    if task.get("plan_overrides"):
        install_plan_overrides(task["plan_overrides"])
    if task.get("learning_rate_override") is not None:
        install_lr_override(task["learning_rate_override"])
    sys.argv = [sys.argv[0], "--cohort", args.cohort, "--matrix", str(args.task_file), "--task", task_id,
                "--v8-root", str(args.root)]
    return cluster_child.main()


if __name__ == "__main__":
    from v9lib import rank_error
    rank_error.install()   # an error's Python place goes into the failure record and the report
    main()
