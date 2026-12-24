"""How many saved MBPP answers change under code verifier v4 (v9lib/code_verifier.py). CPU only, part of `collect`.

Sources: the initial-policy responses behind the success-rate cache of every seed of the MBPP cohorts, the only MBPP
answers whose text is saved: <bundle>.cache-responses.jsonl (or the receipts in <bundle>.cache/) of Qwen and Llama,
and rollouts_behavior_train.jsonl of the OLMo source runs (token ids, decoded with the run's tokenizer). Training
rollouts and held-out evaluations save rewards without text, so their change cannot be counted.

Only answers with a language line inside the fence can differ; only those are run. Nothing that exists is changed:
    $V9/<cohort>/rescore/parent-checked-values-v4/s<seed>.jsonl   one line per answer that was run
    $V9/<cohort>/rescore/parent-checked-values-v4/s<seed>.json    counts of the seed
    $V9/paper/code_rescore.txt, code_rescore.json                 the table in the report
One call runs V9_RESCORE_SECONDS (default 300; 0 turns it off); the next call goes on where it stopped.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

from . import env
from .code_verifier import CODE_REWARD_VERSION, code_reward_v4, language_line
from .common import read_json, v9c

COHORTS = ("olmo_mbpp", "qwen_mbpp", "llama_mbpp")
V3 = "srgc_rebuttal.verifiers:code_reward"


def out_dir(cohort):
    return v9c(cohort) / "rescore" / CODE_REWARD_VERSION


def saved_answers(bundle_path, bundle):
    """[(candidate id, response index, text)] and the source path; raises with the reason when there are none."""
    bundle_path = Path(bundle_path)
    cache = bundle.get("provenance", {}).get("cache")
    cache = cache if isinstance(cache, dict) else {}
    jsonl, folder = bundle_path.with_suffix(".cache-responses.jsonl"), bundle_path.with_suffix(".cache")
    if jsonl.is_file() or folder.is_dir():
        if cache.get("verifier", V3) != V3:
            raise ValueError(f"scored by another verifier ({cache['verifier']})")
        rows = ([json.loads(x) for x in jsonl.read_text().splitlines() if x.strip()] if jsonl.is_file() else
                [read_json(p) for p in sorted(folder.glob("*.json"))])
        rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("responses"), list) and r.get("id")]
        if rows:
            return [(r["id"], k, t) for r in rows for k, t in enumerate(r["responses"])], jsonl if jsonl.is_file() else folder
    rollouts = Path(cache.get("file") or "")
    if rollouts.suffix == ".jsonl" and rollouts.is_file():
        from transformers import AutoTokenizer
        config = read_json(rollouts.with_name("run_config.json"))
        tokenizer = AutoTokenizer.from_pretrained(config["model_resolved"], local_files_only=True)
        out = []
        with rollouts.open() as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    text = tokenizer.decode(r["input_ids"][r["resp_start"]:r["resp_end"]], skip_special_tokens=True)
                    out.append((bundle["candidate_ids"][int(r["prompt_idx"])], int(r["rollout_idx"]), text))
        return out, rollouts
    raise ValueError("no saved answer text on this volume")


def score(job):
    """One answer under both verifiers; v3 is run only when v4 gives 1 (v3 runs the same code after a NameError)."""
    from srgc_rebuttal.verifiers import code_reward
    rid, k, record, text = job
    new = code_reward_v4(record, text)
    return {"id": rid, "response": k, "v3": code_reward(record, text) if new else 0.0, "v4": new}


def read_rows(path):
    rows = {}
    for line in path.read_text().splitlines() if path.is_file() else []:
        try:
            r = json.loads(line)
        except ValueError:       # torn last line
            continue
        rows[(r["id"], r["response"])] = r
    return rows


def rescore_seed(cohort, seed, bundle_path, *, deadline, stop=lambda: False, workers=None):
    from switching.common import atomic_write_json, utc_now
    d = out_dir(cohort)
    summary, path = d / f"s{seed}.json", d / f"s{seed}.jsonl"
    if summary.is_file() and read_json(summary).get("complete"):
        return read_json(summary)
    if time.monotonic() >= deadline:
        if summary.is_file():
            return read_json(summary)
        raise TimeoutError("not started yet; the next collect continues")
    bundle = read_json(bundle_path)
    answers, source = saved_answers(bundle_path, bundle)
    jobs = [(i, k, bundle["records"][i], t) for i, k, t in answers if language_line(t)]
    d.mkdir(parents=True, exist_ok=True)
    rows = read_rows(path)
    todo = [j for j in jobs if (j[0], j[1]) not in rows]
    workers = workers or min(8, os.cpu_count() or 1)
    if todo and time.monotonic() < deadline:
        with open(path, "a") as handle, ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
            if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
                handle.write("\n")
            for a in range(0, len(todo), 8 * workers):
                if stop() or time.monotonic() >= deadline:
                    break
                for r in pool.map(score, todo[a:a + 8 * workers]):
                    rows[(r["id"], r["response"])] = r
                    handle.write(json.dumps(r) + "\n")
                handle.flush()
    done = [rows[(j[0], j[1])] for j in jobs if (j[0], j[1]) in rows]
    res = {"cohort": cohort, "seed": seed, "verifier": CODE_REWARD_VERSION, "source": str(source),
           "answers": len(answers), "with_language_line": len(jobs), "run": len(done),
           "zero_to_one": sum(r["v3"] == 0 and r["v4"] == 1 for r in done),
           "one_to_zero": sum(r["v3"] == 1 and r["v4"] == 0 for r in done),
           "complete": len(done) == len(jobs), "at": utc_now()}
    atomic_write_json(summary, res)
    return res


def run(*, seconds=None, stop=lambda: False, workers=None):
    """Re-score what is left and write the table; returns its path, None when no MBPP cohort is located yet."""
    from switching.common import Busy, atomic_write_json, atomic_write_text, file_lock
    seconds = float(os.environ.get("V9_RESCORE_SECONDS", "300")) if seconds is None else seconds
    located = [c for c in COHORTS if (v9c(c) / "locator.json").is_file()]
    if seconds <= 0 or not located:
        return None
    deadline, rows, missing = time.monotonic() + seconds, [], []
    try:
        with file_lock(env.v9_root() / ".state" / "rescore-code.lock"):
            for cohort in located:
                for seed, rec in sorted(read_json(v9c(cohort) / "locator.json")["seeds"].items(), key=lambda x: int(x[0])):
                    if not rec.get("input_bundle") or rec.get("fake"):
                        continue
                    try:
                        rows.append(rescore_seed(cohort, int(seed), rec["input_bundle"], deadline=deadline, stop=stop,
                                                 workers=workers))
                    except Exception as exc:  # noqa: BLE001 - one seed's source must not hide the others
                        missing.append(f"{cohort} s{seed}: {type(exc).__name__}: {exc}"[:300])
    except Busy:
        return None                          # another node writes the same table now
    if not rows and not missing:
        return None
    L = ["Saved MBPP answers under code verifier v4 (a `python` line inside the fence is no longer run as code)",
         "The verifier of every run and of every table is v3; no reward, cache or table is changed by this count.",
         "Answers = initial-policy responses behind the success-rate cache. Training rollouts and held-out evaluations",
         "save no text, so their change is not known.", "",
         "cohort      seed  answers  python line  run  0 -> 1  1 -> 0  change of mean reward (pp)"]
    for r in rows:
        pp = (f"{100 * (r['zero_to_one'] - r['one_to_zero']) / r['answers']:+.2f}" if r["complete"] and r["answers"]
              else "pending (the next collect continues)")
        L.append(f"{r['cohort']:<11} {r['seed']:>4} {r['answers']:>8} {r['with_language_line']:>12} {r['run']:>4} "
                 f"{r['zero_to_one']:>7} {r['one_to_zero']:>7}  {pp}")
    L += [f"not counted: {m}" for m in missing]
    paper = env.v9_root() / "paper"
    paper.mkdir(parents=True, exist_ok=True)
    atomic_write_text(paper / "code_rescore.txt", "\n".join(L) + "\n")
    atomic_write_json(paper / "code_rescore.json", {"rows": rows, "not_counted": missing})
    return paper / "code_rescore.txt"
