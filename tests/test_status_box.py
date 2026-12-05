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
    assert "\033[" not in "".join(box.top("r", "abc", NOW, [dict(name="s", **{k: c[k] for k in ("total", "done", "running", "failed")})], c))
    first = box.box_lines(c, NOW, color=True)[0]
    assert "\033[1;33mLEFT 6 of 10" in first and "\033[1;32mRUNNING 2" in first and "\033[2mFAILED 0" in first


def test_total_row_equals_box_and_mismatch_is_red():
    c = box.add(ROWS)
    lines = box.top("offpolicy-misranking V9", "abc1234", NOW, ROWS, c, None, None, nodes=3)
    assert lines[0] == "offpolicy-misranking V9 status · code abc1234 · 2027-01-15 17:00 KST"
    assert lines[1].startswith("┃ LEFT 312 of 1,664") and lines[3] == ""
    total = next(ln for ln in lines if ln.startswith(" total"))
    assert total.split()[1:6] == ["1352/1664", "24", "312", "2", "unknown"], total
    x1 = next(ln for ln in lines if ln.startswith(" x1 cohorts"))
    assert x1.split()[2:6] == ["120/160", "8", "40", "0"] and "01-15 18:00–19:00" in x1
    assert not any("does not add up" in ln for ln in lines)
    wrong = box.counts(1664, 1352, 23, 2)
    bad = box.top("r", "abc", NOW, ROWS, wrong)
    assert any("does not add up" in ln and "running 24 ≠ box 23" in ln for ln in bad), bad
    assert box.check_table(ROWS, dict(c, waiting=c["waiting"] + 1))   # broken arithmetic is named too


def test_in_text():
    assert box.in_text(40 * 60, 40 * 60) == "in 40 m"
    assert box.in_text(40 * 60, 2 * 3600) == "in 40 m–2 h"
    assert box.in_text(18 * 3600 - 1, 20 * 3600) == "in 18–20 h"
