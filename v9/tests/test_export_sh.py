"""v9/export.sh: a listed file that cannot be packed fails the copy step (sh has no pipefail)."""
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

V9 = Path(__file__).resolve().parents[1]


def _export(tmp_path, root):
    here = tmp_path / "code" / "v9"
    here.mkdir(parents=True)
    shutil.copy(V9 / "export.sh", here / "export.sh")
    (here / "run.sh").write_text("exit 0\n")  # collect/status stand-ins: only the copy step is checked
    out = tmp_path / "out"
    env = dict(os.environ, V9_ROOT=str(root), V9_EXPORT_OUT=str(out), OM_WORK=str(tmp_path / "work"))
    r = subprocess.run(["sh", str(here / "export.sh")], env=env, capture_output=True, text=True, timeout=120)
    (tgz,) = out.glob("*.tar.gz")
    with tarfile.open(tgz) as tf:
        steps = next(tf.extractfile(m).read().decode() for m in tf.getmembers() if m.name.endswith("/steps.txt"))
        names = [m.name for m in tf.getmembers()]
    return r, steps, names, out


def test_copy_ok(tmp_path):
    root = tmp_path / "v9root"
    (root / "paper").mkdir(parents=True)
    (root / "paper" / "a.csv").write_text("a\n")
    r, steps, names, out = _export(tmp_path, root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "copy exit=0 files=1" in steps
    assert any(n.endswith("/v9/paper/a.csv") for n in names)
    assert sorted(p.name.split(".", 1)[1] for p in out.iterdir()) == ["tar.gz", "tar.gz.sha256"]


def test_unreadable_listed_file_fails_copy(tmp_path):
    if os.geteuid() == 0:
        import pytest
        pytest.skip("root reads every file")
    root = tmp_path / "v9root"
    (root / "paper").mkdir(parents=True)
    (root / "paper" / "a.csv").write_text("a\n")
    bad = root / "paper" / "b.csv"
    bad.write_text("b\n")
    bad.chmod(0)
    try:
        r, steps, names, _ = _export(tmp_path, root)
    finally:
        bad.chmod(0o644)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "copy exit=1" in steps and "copy exit=0" not in steps
    assert any(n.endswith("/logs/copy-errors.txt") for n in names)
