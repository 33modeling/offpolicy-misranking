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


def test_text_has_no_latex_left_multicolumn_quad_greek():
    """12-21 export: x15/x2/x9 rows kept \\multicolumn{2}{l}{...}, \\quad, \\beta and braces in the .txt."""
    tex = ("staged $-$ sr & \\multicolumn{2}{l}{\\pending{X15} (n=4)} \\\\\n"
           " & \\quad Staged@275 $-$ this & \\multicolumn{3}{l}{+0.63 [-1.42, +2.69] (4/0/1)} \\\\\n"
           "\\multicolumn{3}{l}{Equal compute, $B$ = 71.98 GPU-h} \\\\\n"
           "KL $\\beta$ & 0.01 \\\\\n")
    text = collect.tex_to_text(tex)
    assert "\\" not in text and "{" not in text and "}" not in text and "$" not in text, text
    assert "staged - sr | pending (n=4)" in text
    assert "+0.63 [-1.42, +2.69] (4/0/1)" in text and "Equal compute, B = 71.98 GPU-h" in text and "beta" in text


def test_make_tex_reads_collect_dump_and_cleans_old_exports(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_tex", Path(__file__).resolve().parents[1] / "make_tex.py")
    mt = importlib.util.module_from_spec(spec); spec.loader.exec_module(mt)
    dump = tmp_path / "v9-collect.txt"
    dump.write_text("===== x15_scale.txt =====\n# note\n" + "-" * 40 + "\nArm | Mean\n" + "-" * 40 + "\n"
                    "sr | pending\nstaged - sr | \\multicolumn{2}{l}{pending (n=4)}\n" + "-" * 40 + "\n", encoding="utf-8")
    tables = mt.tables_from(dump)
    assert set(tables) == {"x15_scale"}
    tex = mt.to_tex("x15_scale", tables["x15_scale"])
    assert "\\multicolumn" not in tex and "staged - sr & pending (n=4)" in tex and "\\pending{X15}" in tex
