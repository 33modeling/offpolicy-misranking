"""v9/export_text.sh: status and collect run side by side, the answers are re-scored after the report."""
import os
from pathlib import Path
import shutil
import subprocess
import time

V9 = Path(__file__).resolve().parents[1]


def _run(tmp_path, rc):
    here, root = tmp_path / "code" / "v9", tmp_path / "root"
    here.mkdir(parents=True)
    (root / "paper").mkdir(parents=True)
    (root / "paper" / "x1_seeds.txt").write_text("SR 51.25\n")
    shutil.copy(V9 / "export_text.sh", here)
    shutil.copytree(V9.parent / "scripts", here.parent / "scripts", ignore=lambda d, n: set(n) - {"short_report.py"})
    (here / "run.sh").write_text(f"""echo "$* ${{V9_RESCORE_SECONDS:-unset}}" >> {tmp_path}/calls
case "$1 $2" in "collect ") exit {rc};; "status ") echo "SCREEN 3 left";; "status --unfinished") echo "UNFINISHED x7";; esac
""")
    env = {**os.environ, "V9_ROOT": str(root), "V9_EXPORT_OUT": str(tmp_path / "out"), "OM_WORK": str(tmp_path)}
    env.pop("V9_RESCORE_SECONDS", None)
    r = subprocess.run(["sh", str(here / "export_text.sh")], env=env, capture_output=True, text=True, timeout=60)
    short, = (tmp_path / "out").glob("*-short.txt")
    for _ in range(50):
        if "rescore-code" in (tmp_path / "calls").read_text():
            break
        time.sleep(0.1)
    return r, short.read_text(), short.with_name(short.name.replace("-short", "")).read_text(), tmp_path


def test_report_has_status_and_tables_and_rescoring_comes_later(tmp_path):
    r, short, full, tmp = _run(tmp_path, 0)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SR 51.25" in short and "SCREEN 3 left" in full and "UNFINISHED x7" in full
    calls = (tmp / "calls").read_text().splitlines()
    assert "collect 0" in calls and "rescore-code unset" in calls
    assert sorted(p.name.rsplit(".", 1)[1] for p in (tmp / "out").iterdir()) == ["log", "sha256", "txt", "txt"]


def test_failed_collect_is_still_reported(tmp_path):
    r, short, _, _ = _run(tmp_path, 3)
    assert r.returncode == 1 and "SR 51.25" in short and "collect exit=3" in r.stdout
