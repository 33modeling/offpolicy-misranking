"""The ANSWER lines of `run.sh status`: progress, allocated nodes, finish, recent speed, other numbers of nodes. Each
number is checked against a case whose answer is known. An agent repeats these lines, so a wrong one misleads a person."""
import json

from v9lib import status_view

sb = status_view._box()

NOW = 1_800_000_000.
H = 3600.


def box(total, done, running=0, failed=0):
    return sb.counts(total, done, running, failed)


def text(*a, **k):
    return "\n".join(sb.answer_lines(*a, **k))


def test_pace_counts_the_last_day_and_a_run_younger_than_a_day():
    day = [(NOW - k * H, 1.) for k in range(24)] + [(NOW - 40 * H, 500.)]          # 24 GPU-h in the last 24 h
    got = sb.pace(day, 48., NOW)
    assert got["hours"] == 24 and got["seconds"] == 48 * H                          # the older result does not count
    young = sb.pace([(NOW - 4 * H, 2.), (NOW - H, 2.)], 8., NOW)                    # 4 GPU-h since the first, 4 h ago
    assert young["hours"] == 4 and young["seconds"] == 8 * H
    assert sb.pace([(NOW - 30 * H, 9.)], 8., NOW) is None and sb.pace([], 8., NOW) is None


def test_lines_with_nodes():
    got = text(box(200, 50, 8, 1), NOW, work_done=30., work_left=90., hours=90., lo=10 * H, hi=60 * H,
               working={"n02", "n01"}, idle={"n03"}, silent={"n09"}, gpus=12, plans=[(1, 20 * H), (4, None)])
    assert "progress 50 of 200 experiments done (25%) · 25% of the GPU work · about 90 GPU-hours left · FAILED 1" in got
    assert "nodes 3 allocated (n01 n02 n03) · 2 working, 1 idle · 12 GPUs · 1 silent, not counted (n09)" in got
    assert "KST (in 10 h to 2.5 days) if these 3 nodes stay on" in got
    assert "recent speed unknown: no task finished in the last 24 h" in got
    assert "if the number of 4-GPU nodes were: 1 -> " in got and " 4 -> " not in got
    assert all(x.startswith("┃ ANSWER ") for x in got.splitlines())


def test_no_node_unmeasured_finished_and_never_a_false_100_percent():
    assert "finish unknown: no node is on · start: bash scripts/run.sh" in text(box(9, 1), NOW, lo=H, hi=H,
                                                                                start="bash scripts/run.sh")
    part = text(box(9, 1), NOW, working={"n1"}, gpus=4, least=5 * H, note="3 tasks have no measured time yet",
                plans=[(2, 4 * H)])
    assert "finish not before " in part and "3 tasks have no measured time yet" in part
    assert part.endswith("unmeasured tasks not included")
    assert "(99%)" in text(box(10_000, 9_999), NOW)
    assert text(box(5, 5), NOW, work_left=0).endswith("ANSWER finish all done")


def test_a_failing_forecast_leaves_the_screen_alone():
    got = sb.answer_or_reason(lambda: 1 / 0)
    assert len(got) == 1 and "forecast not available (ZeroDivisionError" in got[0]


def done(tid, stage, cohort, kind, hours, ago):
    d = status_view.env.v9_root() / ".state" / "done-times"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tid}.json").write_text(json.dumps(dict(task_id=tid, stage=stage, cohort=cohort, kind=kind, gpus=4,
                                                   seconds=hours * H, at=NOW - ago * H)))


def todo(n, stage="x1", cohort="olmo_math", kind="train", state="ready"):
    return [dict(stage=stage, cohort=cohort, key=f"s{k}.on.{kind}", state=state, task={"kind": kind}) for k in range(n)]


def lines(tasks, working=("n1", "n2")):
    top = dict(box=sb.counts(len(tasks) + 1, 1, 0, 0), lo=None, hi=None)
    return "\n".join(status_view.forecast(tasks, top, NOW, set(working), set(), set())), top


def test_training_and_evaluation_times_are_not_mixed(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    for k in range(5):
        done(f"a{k}", "x1", "olmo_math", "train", 6, 5 + k)
        done(f"b{k}", "x1", "olmo_math", "evaluate", 1, 5 + k)
    got, top = lines(todo(4) + todo(4, kind="evaluate"))
    # 4 x 6 h + 4 x 1 h = 28 node-hours: 14 h on two nodes at the median, 28 h = 112 GPU-hours on one
    assert top["lo"] == 14 * H and "about 112 GPU-hours left" in got and "1 -> " in got and "(28 h)" in got
    assert "if these 2 nodes stay on" in got and "nodes 2 allocated (n1 n2)" in got
    # 35 node-hours finished in the last day (all of it within 9 h of the first result): 28 h of work at that speed
    assert "recent speed of the last 9 h" in got and "(in 8 h)" in got


def test_a_new_stage_borrows_the_time_of_the_same_kind_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    done("a", "x1", "olmo_math", "train", 6, 5)
    got, top = lines(todo(2, stage="e2"))
    assert top["lo"] == 6 * H and "2 tasks use the time of the same kind of task in another stage" in got
    got, top = lines(todo(2) + todo(3, kind="bench"))
    assert top["lo"] is None and "finish not before " in got and "3 tasks have no measured time yet" in got


def test_nothing_can_start_gives_no_date(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    done("a", "x1", "olmo_math", "train", 6, 5)
    got, _ = lines(todo(2, state="blocked"))
    assert "finish unknown: nothing can start now" in got and "if the number of" not in got
