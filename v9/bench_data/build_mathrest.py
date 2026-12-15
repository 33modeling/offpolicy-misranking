"""Rebuild v9/bench_data/mathrest.jsonl (the X25 suite) from the pinned Hub files. Needs pyarrow; run once online.

    python v9/bench_data/build_mathrest.py <dir with the seven test parquet files>

Source: EleutherAI/hendrycks_math at REVISION, <subject>/test-00000-of-00001.parquet (the 5,000 MATH test problems).
Rule, fixed here and not tuned on any result:
  1. gold answer = content of the last \\boxed{...} of the reference solution; a problem without one is left out;
  2. a problem whose normalized text is in MATH-500 (v9/bench_data/math500.jsonl) is left out, because MATH-500 is
     the training candidate pool and validation set of the MATH cohorts;
  3. problems with the same normalized text are kept once;
  4. the remaining problems are ordered by SHA-256 of the normalized text and the first ROWS are kept.
The JSONL keeps problem, answer, subject, level; MANIFEST.json gets the file hashes and the counts of each step.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unicodedata

REPO = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
            "precalculus")
ROWS = 500
HERE = Path(__file__).resolve().parent


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def boxed(solution):
    i = solution.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 1, i + len("\\boxed{")
    while j < len(solution) and depth:
        depth += {"{": 1, "}": -1}.get(solution[j], 0)
        j += 1
    return solution[i + len("\\boxed{"):j - 1].strip() if depth == 0 else None


def main(src):
    import pyarrow.parquet as pq
    banned = {normalized(json.loads(ln)["problem"]) for ln in (HERE / "math500.jsonl").read_text().splitlines()
              if ln.strip()}
    files, rows, seen = {}, [], set()
    count = {"source_rows": 0, "no_boxed_answer": 0, "in_math500": 0, "duplicate_text": 0}
    for subject in SUBJECTS:
        path = Path(src) / f"{subject}.parquet"
        files[f"{subject}/test-00000-of-00001.parquet"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for r in pq.read_table(path).to_pylist():
            count["source_rows"] += 1
            ans = boxed(str(r["solution"]))
            key = normalized(str(r["problem"]))
            if not ans:
                count["no_boxed_answer"] += 1
            elif key in banned:
                count["in_math500"] += 1
            elif key in seen:
                count["duplicate_text"] += 1
            else:
                seen.add(key)
                rows.append({"problem": str(r["problem"]), "answer": ans, "subject": subject, "level": r.get("level")})
    count["eligible"] = len(rows)
    rows.sort(key=lambda r: hashlib.sha256(normalized(r["problem"]).encode()).hexdigest())
    rows = rows[:ROWS]
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    (HERE / "mathrest.jsonl").write_text(text)
    mpath = HERE / "MANIFEST.json"
    manifest = json.loads(mpath.read_text())
    manifest["mathrest"] = {
        "columns": ["problem", "answer", "subject", "level"], "rows": len(rows),
        "jsonl_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_file": "<subject>/test-00000-of-00001.parquet", "source_files_sha256": files,
        "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "selection": {"rule": "last boxed answer; not in MATH-500; unique text; first rows by SHA-256 of the "
                              "normalized problem text", "counts": count,
                      "math500_jsonl_sha256": manifest["math500"]["jsonl_sha256"]}}
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(manifest["mathrest"]["selection"]["counts"]), len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
