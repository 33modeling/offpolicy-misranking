"""scripts/progress.py: the record of done and left experiments (PROGRESS.md on the PC, LIVE.md on the cluster)."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "progress.py").is_file())
spec = importlib.util.spec_from_file_location("progress_under_test", REPO / "scripts" / "progress.py")
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
GROUP = progress.adapter().GROUPS[0][0]


def stage(sid, done, total, running=0, failed=0):
    return dict(id=sid, label=sid, group=GROUP, done=done, total=total, running=running, failed=failed,
                exp_done=None, exp_total=None)


class LiveRecord(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def test_counts_go_from_the_cluster_report_to_the_pc_unchanged(self):
        stages = [stage("a", 3, 3), stage("b", 2, 9, running=1, failed=1)]
        why = "b/x: STOPPED: cannot open /group-volume/someone/runs/x.pt"
        self.assertTrue(progress.record_live(self.dir, code="abc1234", stages=stages, attention=[why], now=1_800_000_000))
        live = (self.dir / "LIVE.md").read_text(encoding="utf-8")
        self.assertIn("작업 12개 중 5개 완료, 7개 남음", live)
        got = progress.parse_report("== other\n" + (self.dir / "lines.txt").read_text(encoding="utf-8") + "\ntail")
        self.assertEqual({k: (v["done"], v["total"], v["running"], v["failed"]) for k, v in got["stages"].items()},
                         {"a": (3, 3, 0, 0), "b": (2, 9, 1, 1)})
        self.assertEqual((got["at"], got["code"]), (1_800_000_000, "abc1234"))
        self.assertEqual(got["attention"], ["b/x: STOPPED: cannot open <path>"])

    def test_answer_lines_reach_live_md_and_the_pc_without_node_names(self):
        answer = ["\033[1m┃\033[0m ANSWER progress 5 of 12 experiments done (41%)",
                  "┃ ANSWER nodes 2 allocated (h100-a h100-b) · 2 working, 0 idle · 8 GPUs · 1 silent, not counted (h100-c)"]
        progress.record_live(self.dir, code="c", stages=[stage("a", 5, 12)], now=1_800_000_000, answer=answer)
        self.assertIn("- progress 5 of 12 experiments done (41%)\n- nodes 2 allocated (h100-a h100-b)",
                      (self.dir / "LIVE.md").read_text(encoding="utf-8"))
        got = progress.parse_report((self.dir / "lines.txt").read_text(encoding="utf-8"))
        text = progress.render(progress.adapter(), [dict(id="a", label="a", group=GROUP, total=12, exp_total=None)], got, [])
        self.assertIn("nodes 2 allocated · 2 working, 0 idle · 8 GPUs · 1 silent, not counted\n", text)
        self.assertNotIn("h100", text)

    def test_history_grows_on_a_change_or_after_an_hour_and_live_shows_the_difference(self):
        t = 1_800_000_000
        for at, done in ((t, 1), (t + 60, 1), (t + 120, 2), (t + 3720, 2), (t + 7400, 5)):
            progress.record_live(self.dir, code="c", stages=[stage("a", done, 9)], now=at)
        self.assertEqual([h["done"] for h in progress.read_lines(self.dir / "history.jsonl")], [1, 2, 2, 5])
        self.assertIn("완료 2개 → 지금 5개 (+3개)", (self.dir / "LIVE.md").read_text(encoding="utf-8"))

    def test_a_folder_that_cannot_be_written_does_not_stop_the_status(self):
        blocked = self.dir / "file"
        blocked.write_text("")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(progress.record_live(blocked / "x", code="c", stages=[stage("a", 0, 1)], now=1))


class PushRecord(unittest.TestCase):
    def test_every_stage_of_this_repository_has_a_description(self):
        _, rows = progress.compute(REPO)
        self.assertTrue(rows)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))

    def test_unknown_is_never_shown_as_zero(self):
        plan = [dict(id="a", label="a", group=GROUP, total=4, exp_total=None)]
        text = progress.render(progress.adapter(), plan, None, [])
        self.assertIn("완료 수는 확인되지 않음", text)
        self.assertIn("| ?/4 | ? | ? | ? |", text)

    def test_stages_added_after_the_report_count_as_left(self):
        plan = [dict(id=i, label=i, group=GROUP, total=4, exp_total=None) for i in "ab"]
        cluster = {"at": 1, "code": "c", "source": "report", "complete_list": True,
                   "stages": {"a": dict(done=4, total=4, running=0, failed=0)}}
        s = progress.summary(progress.merged(plan, cluster))
        self.assertEqual((s["total"], s["done"], s["left"]), (8, 4, 4))

    def test_the_hook_refuses_a_push_without_a_record_and_accepts_one_with_it(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1", PYTHONDONTWRITEBYTECODE="1")

        def run(*args, cwd=tmp / "repo", ok=True):
            r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
            if ok:
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            return r

        run("git", "init", "-q", "--bare", str(tmp / "remote.git"), cwd=tmp)
        run("git", "init", "-q", "-b", "main", str(tmp / "repo"), cwd=tmp)
        repo = tmp / "repo"
        (repo / "scripts").mkdir()
        (repo / ".githooks").mkdir()
        shutil.copy(REPO / "scripts" / "progress.py", repo / "scripts")
        shutil.copy(REPO / ".githooks" / "pre-push", repo / ".githooks")
        (repo / "n.txt").write_text("3")
        (repo / "scripts" / "progress_plan.py").write_text(
            "from pathlib import Path\nTITLE = UNIT = LIVE = 't'\nPATHS = ('n.txt',)\nGROUPS = (('g', 'what'),)\n"
            "def plan():\n    n = int((Path(__file__).parents[1] / 'n.txt').read_text())\n"
            "    return [dict(id='s', label='s', group='g', total=n, exp_total=None)]\n")
        run("git", "config", "user.name", "t"), run("git", "config", "user.email", "t@example.invalid")
        run("git", "remote", "add", "origin", str(tmp / "remote.git"))
        py = [sys.executable, "scripts/progress.py"]
        run(*py, "hook")
        run(*py, "update", "--note", "first")
        run("git", "add", "."), run("git", "commit", "-qm", "1"), run("git", "push", "-q", "origin", "main")
        (repo / "n.txt").write_text("5")
        run("git", "commit", "-qam", "2")
        refused = run("git", "push", "-q", "origin", "main", ok=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("no new line in docs/progress/history.jsonl", refused.stderr)
        self.assertIn("planned task counts changed", refused.stderr)
        run(*py, "update", "--note", "two more")
        run("git", "add", "."), run("git", "commit", "-qm", "3"), run("git", "push", "-q", "origin", "main")
        last = json.loads((repo / "docs/progress/history.jsonl").read_text().splitlines()[-1])
        self.assertEqual((last["total"], last["delta"], last["note"]), (5, {"g": 2}, "two more"))


if __name__ == "__main__":
    unittest.main()
