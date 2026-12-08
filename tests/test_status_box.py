"""Common status top (scripts/status_box.py): box arithmetic, total row = box, wording of the second line."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import status_box as box  # noqa: E402

NOW = 1_800_000_000.0   # 2027-01-15 17:00 KST
ROWS = [dict(name="x1 cohorts", total=160, done=120, running=8, failed=0, lo=3600.0, hi=7200.0),
        dict(name="x2 budget", total=1504, done=1232, running=16, failed=2, lo=None, hi=None)]


def numbers(line):
    return {k: int(v.replace(",", "")) for k, v in re.findall(r"(LEFT|RUNNING|DONE|FAILED|WAITING) ([\d,]+)", line)}


def test_counts_left_is_running_failed_waiting():
    c = box.counts(1664, 1352, 24, 2)
    assert c == dict(total=1664, done=1352, running=24, failed=2, left=312, waiting=286)
    assert c["left"] == c["running"] + c["failed"] + c["waiting"]
    assert box.add(ROWS) == c


def test_box_line_numbers_and_separators():
    c = box.add(ROWS)
    first, second = box.box_lines(c, NOW, 18 * 3600 + 60, 20 * 3600, nodes=3, gpus=24)
    assert first == "┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 2   WAITING 286"
    n = numbers(first)
    assert n["LEFT"] == n["RUNNING"] + n["FAILED"] + n["WAITING"] == 1664 - n["DONE"]
    assert second == "┃ finish 01-16 11:01–13:00 KST (in 19–20 h) · 3 nodes, 24 GPUs working"


def test_second_line_variants():
    run = box.counts(10, 4, 0, 1)
    assert box.box_lines(run, NOW, start="sh v9/run.sh")[1] == "┃ no node is working · start: sh v9/run.sh"
    done = box.counts(5, 5, 0, 0)
    assert box.box_lines(done, NOW, last_done=NOW - 60, report="sh v9/run.sh collect")[1] == \
        "┃ ALL DONE 5 of 5 · last task finished 01-15 16:59 KST · results: sh v9/run.sh collect"
    busy = box.counts(10, 4, 2, 0)
    assert box.box_lines(busy, NOW, nodes=2)[1] == "┃ finish unknown (no measured run yet) · 2 nodes working"


def test_no_colour_unless_asked_and_colours_when_asked():
    c = box.counts(10, 4, 2, 0)
    rows = [dict(name="s", **{k: c[k] for k in ("total", "done", "running", "failed")})]
    assert "\033[" not in "".join(box.screen("r", "abc", NOW, rows, c))
    first = box.box_lines(c, NOW, color=True)[0]
    assert "\033[1;33mLEFT 6 of 10" in first and "\033[1;32mRUNNING 2" in first and "\033[2mFAILED 0" in first


def test_screen_order_box_last_and_total_row_equals_box():
    c = box.add(ROWS)
    lines = \
        box.screen("offpolicy-misranking V9", "abc1234", NOW, ROWS, c, working=["n1", "n2", "n3"], idle=["n9"],
                   attention=[("t1", "n1", "STOPPED", "failed 2 times · last error: exit code 1")])
    assert lines[0] == "offpolicy-misranking V9 status · code abc1234 · 2027-01-15 17:00 KST"
    assert lines[-2].startswith("┃ LEFT 312 of 1,664") and lines[-1].endswith("· 3 nodes working") and lines[-3] == ""
    assert lines.index(" needs attention (1 task)") < lines.index(" nodes 3 working · 1 idle (n9)") < \
        next(i for i, ln in enumerate(lines) if ln.startswith(" experiments "))
    assert "   t1 · n1 · STOPPED · exit code 1" in lines
    total = lines[-4]
    assert total.split()[:6] == ["total", "1352/1664", "24", "312", "2", "unknown"], total
    x1 = next(ln for ln in lines if ln.startswith(" x1 cohorts"))
    assert x1.split()[2:6] == ["120/160", "8", "40", "0"] and "01-15 18:00–19:00" in x1
    assert not any("does not add up" in ln for ln in lines)
    wrong = box.counts(1664, 1352, 23, 2)
    bad = box.screen("r", "abc", NOW, ROWS, wrong)
    assert any("does not add up" in ln and "running 24 ≠ box 23" in ln for ln in bad), bad
    assert bad[-2].startswith("┃ LEFT")   # the red line goes above, the box stays last
    assert box.check_table(ROWS, dict(c, waiting=c["waiting"] + 1))   # broken arithmetic is named too


def test_fifty_nodes_one_line_and_errors_grouped():
    hosts = [f"n{i:02d}" for i in range(1, 51)]
    assert box.nodes_line(hosts, ["n12", "x1", "x2"], ["n08", "z9"]) == \
        " nodes 50 working · 2 idle (x1, x2) · 2 silent >30 min (n08, z9)"
    many = box.nodes_line(hosts[:5], [f"i{k}" for k in range(12)])
    assert many == " nodes 5 working · 12 idle (i0, i1, i2, i3, i4, i5, i6, i7 +4)", many
    rows = [(f"t{k}", f"n{k % 50:02d}", "STOPPED", f"failure 2/2, CUDA out of memory") for k in range(300)]
    rows += [(f"u{k}", None, "hung", f"no progress record > 30 min (kind {k})") for k in range(40)]
    lines = box.attention_lines(rows)
    assert lines[0] == " needs attention (340 tasks)"
    assert lines[1] == "   300 tasks STOPPED · CUDA out of memory · n00 n01 n02 n03 n04 n05 n06 n07 +42"
    assert len(lines) == 1 + 10 + 1 and lines[-1] == "   +31 more (31 tasks) · status --full"
    c = box.counts(1000, 300, 400, 300)
    stages = [dict(name=f"x{k}", total=100, done=30, running=40, failed=30) for k in range(10)]
    screen = box.screen("r", "abc", NOW, stages, c, working=hosts, attention=rows)
    assert len(screen) <= 30, "\n".join(screen)


def test_in_text():
    assert box.in_text(40 * 60, 40 * 60) == "in 40 m"
    assert box.in_text(40 * 60, 2 * 3600) == "in 40 m–2 h"
    assert box.in_text(18 * 3600 - 1, 20 * 3600) == "in 18–20 h"


def test_idle_nodes_in_color_do_not_crash():
    """Idle nodes are painted 'warn'; on a terminal (color on) that style must exist (cluster KeyError 12-08)."""
    import status_box as b
    assert b.node_cells({}, {"n1"}, color=True) == []   # idle nodes are named on the nodes line
    assert "n1" in b.strip(b.nodes_line({"n2"}, {"n1"}, color=True)) if hasattr(b, "strip") else "n1" in b.nodes_line({"n2"}, {"n1"})
    cells = b.node_cells([("n2", "X1:", "s3 SR100 training")], {"n1"}, color=True)
    assert cells == ["   n2    1 task running: X1: (s3 SR100 training)"]
    assert b.paint("x", "no-such-style", True) == "x"
