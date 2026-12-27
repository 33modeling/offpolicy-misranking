"""Where the V10 pieces enter a child process (v9/child.py and v9/fake/fake_child.py call these).

`install` (GPU child): wraps `cluster_child.protected_backend_class` with the half-split class and replaces
`switching.engine.make_engine_class` with the SeqEngine factory. It must run before v9lib.step_resume.install so
that the step-resume class is the outermost one (a prompt it reuses is then never passed to the scorer, and the
half-split class reads the half it saved for that prompt).
`install_ctx` (CPU stand-in): the same on an already built runner Context.
"""

from __future__ import annotations

from pathlib import Path

from . import halves
from .engine import make_seq_engine_class

RECORD_ONLY = {"arm": "alignment", "decide": False}
RECORD_COHORT_PREFIXES = ("llama_", "gemma_")
KINDS = ("train", "v10_score")


def wanted(task):
    """True when this task needs the V10 engine: a v10 arm, a scoring task, or a plain Alignment run of a cohort
    whose Alignment baseline records the statistic."""
    if task.get("kind") not in KINDS:
        return False
    if v11_block(task):
        return True
    if task.get("kind") == "v10_score" or (task.get("method") or {}).get("v10"):
        return True
    return implicit(task)


def v11_block(task):
    """The switch-v11 part of a training or scoring task (v11/v11lib/engine.py), None for every other task."""
    return (task.get("method") or {}).get("v11") or task.get("v11")


def implicit(task):
    return (task.get("kind") == "train" and task.get("method_id") == "on_continued"
            and str(task.get("cohort_id", "")).startswith(RECORD_COHORT_PREFIXES))


def half_dir(cohort_root, task):
    return Path(cohort_root) / "partial-updates" / task["run_id"]


def _engine_factory(cohort_root, task):
    import switching.engine as engine_mod
    base = getattr(engine_mod.make_engine_class, "_v10_base", engine_mod.make_engine_class)
    make = make_seq_engine_class(base, run_dir_for=lambda run_id: Path(cohort_root) / "runs" / run_id)
    if v11_block(task):
        from v11lib.engine import make_v11_engine_class
        make = make_v11_engine_class(make)

    def factory(srgc):
        cls = make(srgc)
        cls.seq_default = dict(RECORD_ONLY) if implicit(task) else None
        return cls
    factory._v10_base = base
    return factory


def install(cluster_child, cohort_root, task):
    if not wanted(task):
        return False
    import switching.engine as engine_mod
    engine_mod.make_engine_class = _engine_factory(cohort_root, task)
    original = cluster_child.protected_backend_class
    if not getattr(original, "_v10_half", False):
        directory = half_dir(cohort_root, task) if task.get("kind") == "train" else None

        def protected_backend_class(base_class):
            return halves.half_class(original(base_class), directory)
        protected_backend_class._v10_half = True
        cluster_child.protected_backend_class = protected_backend_class
    return True


def install_ctx(ctx, cohort_root, task, *, persist=True):
    """CPU stand-in / tests: wrap the built backend object and the engine class of a runner Context."""
    if not wanted(task):
        return False
    backend = ctx.backend
    if not hasattr(backend, "v10_split"):
        directory = half_dir(cohort_root, task) if persist and task.get("kind") == "train" else None
        backend.__class__ = halves.wrap_backend_class(type(backend), directory)
    ctx.engine_class = _engine_factory(cohort_root, task)(ctx.srgc)
    return True
