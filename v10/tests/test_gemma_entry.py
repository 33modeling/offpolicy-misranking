"""The V10 Gemma rank entry keeps the operational settings of the original Gemma rank wrapper (CPU, no weights)."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from v10lib import gemma


@pytest.mark.parametrize("inherited,expected", [
    (None, "expandable_segments:True"),
    ("max_split_size_mb:512", "max_split_size_mb:512,expandable_segments:True"),
    ("expandable_segments:False", "expandable_segments:False"),
])
def test_inherited_allocator_setting_keeps_expandable_segments(monkeypatch, inherited, expected):
    # OOM-046: v9/run.sh sets the option only when the variable is unset.
    if inherited is None:
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", inherited)
    seen = []
    modules = {
        gemma.STORAGE: SimpleNamespace(setup_storage=lambda *a, **k: None),
        gemma.RUNTIME: SimpleNamespace(activate=lambda env: seen.append(env.get("PYTORCH_CUDA_ALLOC_CONF"))),
    }
    original = gemma.importlib.import_module
    monkeypatch.setattr(gemma.importlib, "import_module", lambda name: modules.get(name) or original(name))
    gemma.activate_packages({"plan_path": "/unused/experiments/gemma4-12b-it-math.json"})
    assert seen == [expected]      # set before the package overlay is active, so before Torch is imported
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == expected


def test_allocator_setting_does_not_import_torch():
    repo = Path(__file__).resolve().parents[2]
    code = "import sys; import srgc_research.dispatch.selection_resume; raise SystemExit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=repo, timeout=120).returncode == 0


def test_gemma_entry_waits_longer_than_the_pinned_nccl_limit(monkeypatch, tmp_path):
    # GEMMA-036: srgc_rebuttal/distributed.py pins 1800 s; Gemma tasks run v8_entry_fixes with repairs=False.
    dist = pytest.importorskip("torch.distributed")
    import child

    limits = []
    monkeypatch.delenv("V8_COLLECTIVE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("SRGC_PROGRESS_DIR", str(tmp_path))
    monkeypatch.setenv("V8_STACK_DUMP_SECONDS", "0")
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **k: limits.append(k["timeout"].total_seconds()))
    monkeypatch.setattr(sys, "path", list(sys.path))
    import cluster_child
    monkeypatch.setattr(cluster_child, "install_diagnostics", cluster_child.install_diagnostics)
    assert "collective-timeout" in child.v8_entry_fixes(tmp_path, "gemma-task", repairs=False)
    from datetime import timedelta
    dist.init_process_group("nccl", timeout=timedelta(seconds=1800))
    assert limits == [21600.0]
