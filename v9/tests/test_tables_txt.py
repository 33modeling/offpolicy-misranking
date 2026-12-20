"""12-20: the cluster writes tables as .txt + tables.json, never .tex; the PC makes .tex with v9/make_tex.py."""
import json
import subprocess
import sys
from pathlib import Path

from v9lib import collect

HERE = Path(__file__).resolve().parents[1]
TEX = ("% generated\n\\providecommand{\\pending}[1]{x}\n% X3: horizon\n\\begin{tabular}{lrr}\n\\toprule\n"
       "Horizon & Staged$-$SR & Alignment \\\\\n\\midrule\n275 & \\textbf{+1.20} [+0.1, +2.3] & \\pending{X3} \\\\\n"
       "\\bottomrule\n\\end{tabular}\n")


def test_text_is_readable_without_latex():
    text = collect.tex_to_text(TEX)
    assert "Horizon | Staged-SR | Alignment" in text and "275 | +1.20 [+0.1, +2.3] | pending" in text
    assert "\\" not in text and "$" not in text and "# X3: horizon" in text


def test_write_makes_txt_not_tex_and_make_tex_rebuilds(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "paper_dir", lambda: tmp_path / "paper")
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "x3_horizon.tex").write_text("old")          # left by older code
    collect.TEX_SOURCES.clear()
    p = collect.write("x3_horizon.tex", TEX)
    collect.write("x1_cohorts.dat", "a b\n")
    assert p.name == "x3_horizon.txt" and not (tmp_path / "paper" / "x3_horizon.tex").exists()
    assert (tmp_path / "paper" / "x1_cohorts.dat").read_text() == "a b\n"     # other outputs unchanged
    (tmp_path / "paper" / "tables.json").write_text(json.dumps({"tables": collect.TEX_SOURCES}))
    export = tmp_path / "v9-results-n-1.txt"
    export.write_text("===== V9 RESULTS\n===== FILE paper/tables.json bytes=1 sha256=x =====\n"
                      + json.dumps({"tables": collect.TEX_SOURCES}) + "\n===== END =====\n")
    for src in (tmp_path / "paper", export):
        out = tmp_path / ("out-" + src.name)
        subprocess.run([sys.executable, str(HERE / "make_tex.py"), str(src), str(out)], check=True)
        assert (out / "x3_horizon.tex").read_text() == TEX
    assert not list((tmp_path / "paper").glob("*.tex"))
