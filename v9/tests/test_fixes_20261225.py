"""Fixes of 2026-12-25: rank errors behind exit 75, waiting for a peer between tasks, failure counts of nodes on two
commits, chat format of the Qwen / Llama benchmarks, code verifier v4 and the count of saved answers it changes."""
import json
import os
from pathlib import Path
import stat
import time
from types import SimpleNamespace

import pytest

from v9lib import bench, collect, common, env, eval_resume, orchestrate as o, stages
from v9lib.common import item


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("V9_ROOT", str(tmp_path / "v9"))
    monkeypatch.setenv("V8_ROOT", str(tmp_path / "v8"))
    monkeypatch.setitem(o.STOP, "flag", False)
    monkeypatch.setitem(o.BEAT, "beat", None)


# ------------------------------------------------------------------ exit 75 after a rank's Python error
SUMMARY = """[rank2]: Traceback (most recent call last):
[rank2]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
child.py FAILED
Root Cause (first observed failure):
[0]:
  time      : 2026-12-25_01:00:00
  host      : n01
  rank      : 2 (local_rank: 2)
  exitcode  : {code} (pid: 620592)
  error_file: <N/A>
  traceback : {trace}
"""


def child_run(tmp_path, monkeypatch, code, trace="To enable traceback see: https://pytorch.org"):
    """The real _run_child with a stand-in for torchrun that prints its summary; rank 0 wrote 75."""
    py = tmp_path / "python"
    text = SUMMARY.format(code=code, trace=trace)
    py.write_text("#!/bin/sh\nprintf '{\"exit_code\": 75}' > \"$V8_EXIT_FILE\"\ncat <<'END'\n" + text + "END\nexit 1\n")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(env, "cohort_python", lambda cohort, fallback: str(py))
    monkeypatch.setattr(o.say, "path", None)
    return o._run_child("x1", "qwen_math", "t1", tmp_path / "task.json")


def test_python_error_on_another_rank_is_a_failure_with_its_error(tmp_path, monkeypatch):
    assert child_run(tmp_path, monkeypatch, 1) == 1
    text = o.failure_text(1)
    assert "rank 2 ended with exit code 1" in text and "CUDA out of memory" in text


@pytest.mark.parametrize("code,trace", [(75, "-"), (-15, "Signal 15 (SIGTERM) received by PID 620592")])
def test_a_stop_from_outside_stays_resumable(tmp_path, monkeypatch, code, trace):
    assert child_run(tmp_path, monkeypatch, code, trace) == 75


def test_a_stop_of_this_worker_stays_resumable(tmp_path, monkeypatch):
    monkeypatch.setitem(o.STOP, "flag", True)
    assert child_run(tmp_path, monkeypatch, 1) == 75


# ------------------------------------------------------------------ waiting
def peer(**fields):
    d = o.workers_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "other-1.json").write_text(json.dumps({"host": "other", "pid": 1, "at": time.time(), **fields}))


def test_waits_for_a_peer_that_is_between_two_tasks():
    blocked = [item("x2", "olmo_math", "s5.sr@B", "blocked", "waiting for x1")]
    peer(state="choosing")
    assert "other node(s) run or choose V9 tasks: other" in o.wait_reason(blocked)
    peer(state="waiting")
    assert o.wait_reason(blocked) is None
    peer(state="choosing", after_wait=True)       # woke from a wait with nothing found: no result can open work
    assert o.wait_reason(blocked) is None


def test_two_idle_workers_do_not_keep_each_other_waiting(monkeypatch):
    """Both look at the same time for ever (same nap): each must end after one wait."""
    monkeypatch.setattr(o, "plan", lambda stage: [item(stage, "olmo_math", "a", "blocked", "waiting")])
    beat = o.Beat()
    monkeypatch.setitem(o.BEAT, "beat", beat)
    naps = []

    def plan_peer(**fields):
        beat_set(**fields)
        peer(**{k: v for k, v in fields.items() if k in ("state", "after_wait")})   # the peer mirrors this worker
    beat_set = beat.set
    monkeypatch.setattr(beat, "set", plan_peer)

    def nap(seconds):
        naps.append(seconds)
        if len(naps) > 5:
            o.STOP["flag"] = True
    monkeypatch.setattr(o, "nap", nap)
    o.work(["x2"])
    assert len(naps) == 1


# ------------------------------------------------------------------ failure counts of two commits
def on(monkeypatch, commit):
    monkeypatch.setitem(o.CODE, "commit", commit)


def test_nodes_on_two_commits_do_not_reset_each_other(monkeypatch):
    monkeypatch.setattr(o, "AUTO_RETRIES", 1)
    it = item("x1", "olmo_math", "s5", "failed", "x", task={"run_id": "t1"})
    starts = 0
    for _ in range(20):
        for commit in ("aaa", "bbb"):
            on(monkeypatch, commit)
            if o.failures("t1")["count"] >= o.MAX_FAILURES and not o.auto_retry([it]):
                continue
            o.record_failure("t1", "exit code 1")
            starts += 1
    assert starts == 2 * o.MAX_FAILURES * 2           # per commit: 2 failures, 1 restart, 2 failures
    assert len(o.failures("t1")["errors"]) == starts


def test_old_record_files_are_read_and_an_old_node_can_go_on_writing(monkeypatch):
    p = o.failure_file("t1")
    p.parent.mkdir(parents=True)
    old = {"count": 2, "code": "aaa", "history_count": 6, "auto_retries": [{}, {}, {}], "errors": [{"error": "e"}]}
    p.write_text(json.dumps(old))
    on(monkeypatch, "aaa")
    f = o.failures("t1")
    assert (f["count"], len(f["auto_retries"]), f["history_count"]) == (2, 3, 6)
    on(monkeypatch, "bbb")
    assert o.failures("t1")["count"] == 0
    o.record_failure("t1", "x")
    raw = json.loads(p.read_text())
    assert raw["count"] == 1 and raw["code"] == "bbb"        # what the old code reads
    raw.update(count=1, code="old-node", auto_retries=[])    # old code resets the top level, keeps other keys
    p.write_text(json.dumps(raw))
    assert o.failures("t1")["count"] == 1
    on(monkeypatch, "aaa")
    assert o.failures("t1")["count"] == 2 and len(o.failures("t1")["auto_retries"]) == 3
    o.retry_failed()
    for commit in ("aaa", "bbb", "old-node"):
        on(monkeypatch, commit)
        assert o.failures("t1")["count"] == 0
    assert o.failures("t1")["history_count"] == 6 + 2 + 1 + 1


# ------------------------------------------------------------------ benchmark prompt format
class Tokenizer:
    def __init__(self, thinking=False):
        self.thinking = thinking

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=None):
        assert tokenize is False and add_generation_prompt is True and len(messages) == 1
        tail = "" if enable_thinking is None else "<think></think>"
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n{tail}"


def bench_task(cohort, suite):
    from switching.common import sha256_json
    spec = bench.bench_spec(cohort, suite)
    return {"kind": "bench", "suite": suite, "cohort_id": cohort, "bundles": ["b"], "bench_spec": spec,
            "bench_spec_hash": sha256_json(spec), "snapshot_sha256": "a" * 64, "responses": spec["responses"]}


@pytest.mark.parametrize("cohort,tail", [("qwen_math", "<think></think>"), ("llama_math", "")])
def test_chat_cohorts_are_measured_with_the_training_format(tmp_path, monkeypatch, cohort, tail):
    from srgc_rebuttal.build_inputs import MATH_PROMPT
    from switching import cluster
    tok = Tokenizer()
    kw = {"enable_thinking": False} if tail else {}
    text = MATH_PROMPT.format(question="1+1?")
    trained = tok.apply_chat_template([{"content": text}], tokenize=False, add_generation_prompt=True, **kw)
    bundle = {"records": {"a": {"question": "1+1?", "prompt": trained}}}
    monkeypatch.setattr(cluster, "load_bundle", lambda path: bundle)
    ctx = SimpleNamespace(out_root=tmp_path / "v9" / cohort, primary=lambda fn: fn(), broadcast=lambda v: v,
                          backend=SimpleNamespace(verifier=lambda rec, resp: 1.0, tokenizer=tok))
    old = ctx.out_root / "bench" / "suites" / "aime24.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    suite = bench.ensure_suite(bench_task(cohort, "aime24"), ctx)
    assert suite["spec"] == "x12-public-bench-v2" and suite["n_questions"] == 30 and old.read_text() == "{}"
    for r in suite["records"].values():
        assert r["prompt"].startswith("<|im_start|>user\nSolve the following") and r["prompt"].endswith("assistant\n" + tail)
    bundle["records"]["a"]["prompt"] = text          # a bundle in another format: refuse instead of measuring
    bench.suite_path(ctx.out_root, "aime24").unlink()
    with pytest.raises(ValueError, match="prompt format differs"):
        bench.ensure_suite(bench_task(cohort, "aime24"), ctx)


def test_only_chat_cohorts_are_measured_again_and_specs_are_not_mixed(tmp_path, monkeypatch):
    from switching.common import sha256_json
    v1 = {c: {"spec": "x12-public-bench-v1", "suite": "aime24", "responses": 16, "seed_purpose": "x12-aime24",
              "source": {k: bench.SUITES["aime24"][k] for k in ("repo", "revision", "file")}} for c in ("olmo_math", "qwen_math")}
    for cohort, spec in v1.items():
        root = env.v9_root() / cohort
        (root / "bench" / "results").mkdir(parents=True)
        (root / "locator.json").write_text(json.dumps({"seeds": {"5": {"input_bundle": "/b.json"}}}))
        (root / "bench" / "results" / f"{'c' * 16}__aime24__{sha256_json(spec)[:12]}.json").write_text(
            json.dumps({"reward_fraction": 0.25, "n_questions": 30}))
    monkeypatch.setattr(common, "bundle", lambda path: {"records": {}})
    bench._FREE.clear()
    monkeypatch.setitem(stages.PLANNERS, "x11", lambda: [])
    monkeypatch.setitem(stages.PLANNERS, "x1", lambda: [
        item("x1", c, "s5.random.eval", "done", value=0.4, seed=5, arm="random", snapshot={
            "run_id": f"{c}.v9_x1.s5.uniform_early.abcdef1234", "update": 275, "path": "p", "sha256": "c" * 64,
            "training_seed": 5}) for c in v1])
    items = stages.x12_items()
    got = {i["cohort"]: i for i in items if i["suite"] == "aime24"}
    assert got["olmo_math"]["state"] == "done" and got["olmo_math"]["value"] == 0.25
    task = got["qwen_math"]["task"]
    assert got["qwen_math"]["state"] == "ready" and task["bench_spec"]["prompt_format"].startswith("qwen35")
    # questions answered before the fix are not taken over either
    assert eval_resume.partial_dir("r", task) != eval_resume.partial_dir("r", {**task, "task_id": task["task_id"][:-3]})
    res, tex = collect.x12_tables(items)
    assert res["qwen_math"]["aime24"]["per_seed"]["random"][5] is None
    assert "qwen_math aime24: 1 earlier result(s) measured without the chat format" in tex
    assert "old_format_results_not_used" not in res["olmo_math"]["aime24"]


# ------------------------------------------------------------------ code verifier
ASKED = "Steps.\n```\npython\ndef f(x):\n    return x + 1\n```"
RECORD = {"answer": "assert f(1) == 2", "question": "q", "prompt": "p"}


def test_v4_accepts_the_requested_form_and_v3_is_unchanged():
    from srgc_rebuttal import verifiers
    from v9lib.code_verifier import code_reward_v4, extract_code, language_line
    assert verifiers.CODE_REWARD_VERSION == "parent-checked-values-v3"
    assert verifiers.code_reward(RECORD, ASKED) == 0.0 and code_reward_v4(RECORD, ASKED) == 1.0
    assert code_reward_v4(RECORD, ASKED.replace("+ 1", "+ 2")) == 0.0
    for same in (ASKED.replace("\npython\n", "python\n"), "def f(x): return x + 1", "```\ndef f(x): return x + 1\n```",
                 "python\ndef f(x): return x + 1", "```\npython_version = 3\n```", "no code"):
        assert not language_line(same) and extract_code(same) == verifiers.extract_code(same)


def test_saved_answers_are_counted_into_separate_files_and_continued(monkeypatch):
    from v9lib import rescore_code as rc
    root = env.v9_root() / "qwen_mbpp"
    root.mkdir(parents=True)
    bundle = env.v9_root().parent / "inputs" / "mbpp-seed-5.json"
    bundle.parent.mkdir()
    bundle.write_text(json.dumps({"records": {"a": RECORD, "b": RECORD}, "candidate_ids": ["a", "b"],
                                  "provenance": {"cache": {"verifier": rc.V3}}}))
    saved = bundle.with_suffix(".cache-responses.jsonl")
    fenced = ASKED.replace("\npython\n", "python\n")
    saved.write_text("".join(json.dumps({"id": i, "rewards": [0, 1, 0], "responses": t}) + "\n" for i, t in (
        ("a", [ASKED, fenced, "no"]), ("b", [ASKED, ASKED.replace("+ 1", "+ 3"), "no"]))))
    (root / "locator.json").write_text(json.dumps({"seeds": {"5": {"input_bundle": str(bundle)},
                                                             "6": {"input_bundle": str(bundle) + ".missing"}}}))
    before = {p: p.read_bytes() for p in (bundle, saved)}
    assert "pending" not in rc.run(seconds=60, workers=1).read_text().split("not counted")[0].split("pp)")[1]
    res = json.loads((env.v9_root() / "paper" / "code_rescore.json").read_text())
    row = res["rows"][0]
    assert (row["answers"], row["with_language_line"], row["zero_to_one"], row["one_to_zero"]) == (6, 3, 2, 0)
    assert row["complete"] and "qwen_mbpp s6" in res["not_counted"][0]
    assert {p: p.read_bytes() for p in before} == before
    # stopped part-way: the lines kept are not run again
    path = rc.out_dir("qwen_mbpp") / "s5.jsonl"
    lines = path.read_text().splitlines()
    path.write_text(lines[0] + "\n" + lines[1][:9])
    path.with_suffix(".json").unlink()
    part = rc.rescore_seed("qwen_mbpp", 5, bundle, deadline=time.monotonic() + 60, stop=lambda: True, workers=1)
    assert part["run"] == 1 and not part["complete"]
    again = rc.rescore_seed("qwen_mbpp", 5, bundle, deadline=time.monotonic() + 60, workers=1)
    assert (again["run"], again["zero_to_one"], again["complete"]) == (3, 2, True)
    assert len(rc.read_rows(path)) == 3


_ = (os, Path)
