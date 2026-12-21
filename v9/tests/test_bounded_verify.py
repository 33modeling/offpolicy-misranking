"""X15 SR hang (12-20/12-21): a math verifier call ends within the hard limit, also inside one C call."""
import json
import os
import textwrap
import time

import pytest

from v9lib import bounded_verify


def module(tmp_path, body, name="math_reward"):
    path = tmp_path / f"verifier_{abs(hash(body)) % 10**8}.py"
    path.write_text(textwrap.dedent(body))
    import importlib.util
    spec = importlib.util.spec_from_file_location(path.stem, path)   # not in sys.modules, as scripts/ loads it
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


PLAIN = """
def math_reward(record, response):
    return 1.0 if response.strip() == str(record["answer"]) else 0.0
"""

HANG = """
import re, time
def math_reward(record, response):
    if response == "c-loop":
        re.match(r"(a+)+$", "a" * 64 + "b")     # one C call: SIGALRM is not delivered inside it
    if response == "sleep":
        time.sleep(3600)
    return 1.0 if response == str(record["answer"]) else 0.0
"""

FAIL = """
def tolerant_math_reward(record, response):
    raise ValueError("gold answer could not be parsed")
"""


def test_same_values_as_in_process(tmp_path):
    fn = module(tmp_path, PLAIN)
    b = bounded_verify.bound(fn, limit=30)
    assert b is not fn and b.__name__ == "math_reward" and b.__module__ == fn.__module__
    for rec, resp in [({"answer": 4}, "4"), ({"answer": 4}, "5"), ({"answer": "x"}, " x ")]:
        assert b(rec, resp) == fn(rec, resp)
    b._v9_worker.stop()


@pytest.mark.parametrize("response", ["c-loop", "sleep"])
def test_a_hanging_call_ends_at_the_limit_scores_zero_and_is_recorded(tmp_path, monkeypatch, response):
    monkeypatch.setenv("SRGC_PROGRESS_DIR", str(tmp_path / "progress"))
    monkeypatch.setenv("RANK", "2")
    b = bounded_verify.bound(module(tmp_path, HANG), limit=3)
    assert b({"answer": "7"}, "7") == 1.0                     # worker started
    started = time.monotonic()
    assert b({"answer": "7"}, response) == 0.0
    assert time.monotonic() - started < 10
    case = json.loads((tmp_path / "progress" / "verify-timeouts-rank-2.jsonl").read_text().splitlines()[-1])
    assert case["rank"] == 2 and case["reward"] == 0.0 and case["limit_seconds"] == 3
    assert b({"answer": "7"}, "7") == 1.0                     # a new worker takes the next call
    b._v9_worker.stop()


def test_verifier_error_still_raises(tmp_path):
    b = bounded_verify.bound(module(tmp_path, FAIL, "tolerant_math_reward"), limit=30)
    with pytest.raises(RuntimeError, match="gold answer could not be parsed"):
        b({"answer": "1"}, "1")
    b._v9_worker.stop()


def test_only_math_verifiers_and_off_switch(tmp_path, monkeypatch):
    def mbpp_reward(record, response):
        return 0.0
    assert bounded_verify.bound(mbpp_reward, limit=30) is mbpp_reward
    fn = module(tmp_path, PLAIN)
    assert bounded_verify.bound(fn, limit=0) is fn
    monkeypatch.setenv("V9_VERIFY_HARD_SECONDS", "0")
    assert bounded_verify.bound(fn) is fn


def test_backend_class_wraps_every_assignment_and_records_where(tmp_path, monkeypatch):
    monkeypatch.setenv("SRGC_PROGRESS_DIR", str(tmp_path / "progress"))
    monkeypatch.setenv("RANK", "0")
    fn = module(tmp_path, PLAIN)

    class Base:
        def __init__(self, verifier):
            self.records, self.verifier = {"p1": {"answer": 3}}, verifier

        def _rollout(self, prompt_id, responses, seed):
            return [self.verifier(self.records[prompt_id], "3") for _ in range(responses)]

    cls = bounded_verify.bounded_class(Base)
    b = cls(fn)
    assert getattr(b.verifier, "_v9_bounded", False)
    assert b._rollout("p1", 2, 0) == [1.0, 1.0]
    assert json.loads((tmp_path / "progress" / "rank-0.json").read_text())["stage"] == "verify"
    b.verifier = module(tmp_path, PLAIN.replace("1.0 if", "1.0 if True or"))   # runtime repair replaces it
    assert getattr(b.verifier, "_v9_bounded", False)
    b.verifier._v9_worker.stop()
    plain = Base(fn)
    plain.__class__ = cls                                     # class set after __init__ (V9 tests do this)
    assert getattr(plain.verifier, "_v9_bounded", False)


def test_child_installs_it_for_every_task_kind():
    text = (bounded_verify.Path(__file__).resolve().parents[1] / "child.py").read_text()
    assert "bounded_verify.install(cluster_child)" in text
    assert text.index("bounded_verify.install") < text.index("step_resume.install")


def test_report_lists_verifier_timeouts(tmp_path, monkeypatch):
    from v9lib import env, unfinished
    monkeypatch.setattr(env, "v9_root", lambda: tmp_path)
    d = tmp_path / ".state" / "progress" / "t1"
    d.mkdir(parents=True)
    (d / "rank-1.json").write_text(json.dumps({"stage": "verify", "updated": time.time(), "prompt": "p9"}))
    (d / "verify-timeouts-rank-1.jsonl").write_text(json.dumps({"time": time.time(), "prompt": "p9",
                                                                 "limit_seconds": 60}) + "\n")
    rows = unfinished.rank_progress("t1")
    assert any("rank-1: verify" in r and "prompt=p9" in r for r in rows)
    assert any("verify-timeouts-rank-1: 1 verifier call(s) over 60s, last prompt p9" in r for r in rows)
