#!/usr/bin/env python3
"""Build humanevalplus.jsonl: the HumanEval questions with more tests, taken from the HumanEval+ release v0.1.10.

    python3 -I v9/bench_data/build_humanevalplus.py HumanEvalPlus.jsonl.gz

The question text is the one of humaneval.jsonl. `plus_tests` holds up to MAX_TESTS lines `assert f(args) == value`, where
the value is the output of the release's own canonical solution. Kept: exact comparisons (atol 0), literal inputs and
outputs without floats, short lines, evenly spread over the release's inputs. Each problem runs in its own process."""

import ast
import gzip
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
MAX_TESTS, MAX_CHARS, LIMIT = 60, 300, 20


def has_float(x):
    if isinstance(x, float):
        return True
    if isinstance(x, dict):
        return any(has_float(v) for kv in x.items() for v in kv)
    return isinstance(x, (list, tuple, set)) and any(has_float(v) for v in x)


def worker(row, queue):
    space = {}
    exec(row["prompt"] + row["canonical_solution"], space)       # noqa: S102 - the benchmark's own reference code
    f, lines = space[row["entry_point"]], []
    for args in row["plus_input"]:
        text = ", ".join(map(repr, args))
        if len(text) > MAX_CHARS or has_float(args):
            continue
        try:
            value = f(*args)
            line = f"assert {row['entry_point']}({text}) == {value!r}"
            if has_float(value) or len(line) > MAX_CHARS or ast.literal_eval(repr(value)) != value:
                continue
        except Exception:  # noqa: BLE001 - an input the reference refuses is not a test
            continue
        lines.append(line)
    step = max(1, -(-len(lines) // MAX_TESTS))
    queue.put(lines[::step][:MAX_TESTS])


def main():
    data = Path(sys.argv[1]).read_bytes()
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    plus = {r["task_id"]: r for r in map(json.loads, raw.decode().splitlines())}
    base = [json.loads(x) for x in (HERE / "humaneval.jsonl").read_text().splitlines()]
    out = []
    for r in base:
        p, tests = plus[r["task_id"]], []
        if not p.get("atol"):
            queue = mp.Queue()
            proc = mp.Process(target=worker, args=(p, queue), daemon=True)
            proc.start()
            try:
                tests = queue.get(timeout=LIMIT)
            except Exception:  # noqa: BLE001 - too slow for a test of a generated answer
                tests = []
            proc.kill()
            proc.join()
        out.append({**{k: r[k] for k in ("task_id", "prompt", "canonical_solution", "test", "entry_point")}, "plus_tests": tests})
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in out)
    (HERE / "humanevalplus.jsonl").write_text(text)
    path = HERE / "MANIFEST.json"
    manifest = json.loads(path.read_text())
    manifest["humanevalplus"] = {"columns": sorted(out[0]), "jsonl_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                 "rows": len(out), "source_file": URL, "source_sha256": hashlib.sha256(data).hexdigest()}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(len(out), "problems,", sum(bool(r["plus_tests"]) for r in out), "with added tests,",
          sum(len(r["plus_tests"]) for r in out), "tests")


if __name__ == "__main__":
    main()
