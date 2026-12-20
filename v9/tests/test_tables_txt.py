"""12-20: the cluster sends text only (paper/<name>.txt, no .tex, no LaTeX); the PC makes .tex with v9/make_tex.py."""
import subprocess
import sys
from pathlib import Path

from v9lib import collect

HERE = Path(__file__).resolve().parents[1]
TEX = ("% generated\n\\providecommand{\\pending}[1]{x}\n% X3: horizon\n\\begin{tabular}{lrr}\n\\toprule\n"
       "Horizon & Staged$-$SR & Alignment \\\\\n\\midrule\n275 & \\textbf{+1.20} [+0.1, +2.3] & \\pending{X3} \\\\\n"
       "400 & 61.2\\% $\\pm$ 0.4 & 60.1 \\\\\n\\bottomrule\n\\end{tabular}\n")


def test_text_is_readable_without_latex():
    text = collect.tex_to_text(TEX)
    assert "Horizon | Staged-SR | Alignment" in text and "275 | +1.20 [+0.1, +2.3] | pending" in text
    assert "\\" not in text and "$" not in text and "# X3: horizon" in text


def test_cluster_writes_text_only_and_pc_makes_tex(tmp_path, monkeypatch):
    paper = tmp_path / "paper"
    monkeypatch.setattr(collect, "paper_dir", lambda: paper)
    paper.mkdir()
    (paper / "x3_horizon.tex").write_text("old")                       # left by older code
    p = collect.write("x3_horizon.tex", TEX)
    collect.write("x1_cohorts.dat", "a b\n")
    assert p.name == "x3_horizon.txt" and not list(paper.glob("*.tex"))
    assert "\\" not in p.read_text() and (paper / "x1_cohorts.dat").read_text() == "a b\n"
    export = tmp_path / "v9-results-n-1.txt"
    export.write_text("===== V9 RESULTS\n===== FILE paper/x1_cohorts.dat bytes=4 sha256=x =====\na b\n"
                      f"===== FILE paper/x3_horizon.txt bytes=1 sha256=x =====\n{p.read_text()}\n===== END =====\n")
    for src in (paper, export):
        out = tmp_path / ("out-" + src.name)
        subprocess.run([sys.executable, str(HERE / "make_tex.py"), str(src), str(out)], check=True)
        tex = (out / "x3_horizon.tex").read_text()
        assert sorted(x.name for x in out.iterdir()) == ["x3_horizon.tex"]
        assert "\\begin{tabular}{lrr}" in tex and "Horizon & Staged$-$SR & Alignment \\\\" in tex
        assert "275 & +1.20 [+0.1, +2.3] & \\pending{X3} \\\\" in tex and "61.2\\% $\\pm$ 0.4" in tex
        assert tex.count("\\toprule") == 1 and tex.count("\\midrule") == 1 and tex.count("\\bottomrule") == 1
