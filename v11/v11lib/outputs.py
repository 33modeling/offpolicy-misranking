"""The record files of the plan (section 8), written to paper/v11/ from stored records at every collect.

eval rows are eval.csv.gz (the nodes have no parquet writer). A stored evaluation keeps the number of correct responses per
question, not each response, so parsed answers and error types stay empty; the column `granularity` says so."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

from v9lib import env
from v9lib.common import read_json, v8c, v9c

from . import added, added2, analysis, runs, spec


def _csv(path, columns, rows, packed=False):
    from switching.common import atomic_write_text
    if packed:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as z, io.TextIOWrapper(z, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def used_runs():
    """[(group, seed, policy name, root, run id, lo, hi)] of every policy that has its runs."""
    from .after import FORKS
    seen = []
    for g in analysis.groups():
        for seed in g.seeds:
            for name in ("A", "C", "R", "F50", "T19", "S3", "T3", "N3", "B3", *FORKS):
                p = analysis.policy(g, seed, name)
                if not p.why:
                    seen += [(g, seed, name, r, i, lo, hi) for r, i, lo, hi, *_ in p.segments]
    return seen + added.used() + added2.used()


def write_all(folder, res):
    from switching.common import atomic_write_json
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    used = used_runs()
    by_run = {}
    for g, seed, name, root, rid, lo, hi in used:
        by_run.setdefault((str(root), rid), []).append((g, seed, name))
    _csv(folder / "runs.csv", ["run_id", "parent_id", "checkpoint_hash", "cohort", "model", "task", "seed", "method", "mode", "status", "failure_reason", "used_as"],
         list(run_rows(by_run)))
    _csv(folder / "checks.csv", ["run_id", "cohort", "seed", "update", "candidate_ids", "validation_ids", "half_ids", "G", "H", "D", "D19", "lambda", "S", "Q",
                                 "decision", "selected_ids", "zero_rate", "tie_rate"], list(check_rows(used)))
    _csv(folder / "cost.csv", ["run_id", "update", "phase", "gpu_count", "gpu_type", "seconds", "gpu_hours", "cumulative_hours", "prompt_tokens", "response_tokens", "peak_memory"],
         list(cost_rows(by_run)))
    _csv(folder / "eval.csv.gz", ["run_id", "update", "split", "item_id", "sample_id", "reward", "parsed_answer", "error_type", "truncated", "verifier_version", "granularity"],
         eval_rows(by_run), packed=True)
    branches = [dict(r, start_update=r["update"], horizon=r["update"] + r["steps"]) for r in res.get("_branches") or []]
    _csv(folder / "branches.csv", ["cohort", "seed", "parent_id", "start_update", "horizon", "D", "score_A", "score_C", "delta", "paired_cost", "matched_rng"], branches)
    _csv(folder / "paired.csv", ["setting", "seed", "multiple", "policy", "budget_gpu_seconds", "update", "cost_gpu_seconds", "left_gpu_seconds", "reached_cap", "run_id", "reward"],
         (res.get("E07") or {}).get("endpoints") or [])
    atomic_write_json(folder / "decision.json", json.loads(json.dumps(res.get("decision") or {}, default=str)))
    (folder / "manifest.yaml").write_text(manifest(used), encoding="utf-8")
    return sorted(p.name for p in folder.iterdir())


def run_rows(by_run):
    from switching import matrix as mx
    for (root, rid), uses in sorted(by_run.items()):
        m = mx.manifest(root, rid)
        t, parent = m["task"], m["task"]["parent"]
        model, _, task = m["cohort_id"].partition("_")
        yield {"run_id": rid, "parent_id": parent.get("run_id") or parent["kind"], "checkpoint_hash": parent.get("sha256"), "cohort": m["cohort_id"], "model": model,
               "task": task, "seed": m["training_seed"], "method": m["method_id"], "mode": t["method"].get("initial_selector"), "status": m["status"],
               "failure_reason": failure(rid), "used_as": " ".join(sorted({f"{g.key}:{n}" for g, _, n in uses}))}


def failure(rid):
    p = env.v9_root() / ".state" / "failures" / f"{rid}.json"
    if not p.is_file():
        return None
    e = (read_json(p).get("errors") or [None])[-1]
    return str(e.get("error") if isinstance(e, dict) else e)[:300] if e else None


def check_rows(used):
    done = set()
    for g, seed, name, root, rid, *_ in used:
        if (rid, name in ("A",)) in done:
            continue
        done.add((rid, name in ("A",)))
        d19 = dict(analysis._paths(g.key, seed, 19)) if g.name == "DEV" and name == "A" else {}
        rows = analysis._checks(g, seed) if name == "A" else [(r["update"], r) for r in runs.checks(root, rid)]
        for u, r in rows:
            modes, n = (r.get("half_split") or {}).get("modes") or {}, len(r["candidate_ids"])
            q = r.get("q") or []
            yield {"run_id": rid, "cohort": g.cohort, "seed": seed, "update": u, "candidate_ids": " ".join(r["candidate_ids"]), "validation_ids": "ranking validation of the bundle",
                   "half_ids": "responses 0-3 / 4-7; validation prompts at even / odd positions", "G": r.get("gain_alignment"), "H": r.get("gain_cached"), "D": r["D"],
                   "D19": d19.get(u), "lambda": r.get("lambda_fixed", r.get("budget_lambda")), "S": r.get("S"), "Q": None if r.get("V") is None else r["V"] ** 2,
                   "decision": r.get("decision"), "selected_ids": " ".join(r.get("alignment_selected") or []), "zero_rate": None if modes.get("zero") is None else modes["zero"] / n,
                   "tie_rate": 1 - len(set(q)) / n if q else None}


def cost_rows(by_run):
    from switching.runner import run_events
    for root, rid in sorted(by_run):
        total = 0.0
        rows = [e for e in run_events(Path(root) / "runs" / rid) if e.get("attribution") != "exclusive_stage"]
        for e in sorted(rows, key=lambda e: (e.get("start_epoch_ns") or 0)):
            total += e.get("gpu_seconds") or 0.0
            yield {"run_id": rid, "update": e.get("completed_update"), "phase": e.get("component") or e.get("source_phase"), "gpu_count": e.get("gpu_count"), "gpu_type": e.get("gpu_type"),
                   "seconds": e.get("wall_seconds"), "gpu_hours": None if e.get("gpu_seconds") is None else e["gpu_seconds"] / 3600, "cumulative_hours": total / 3600,
                   "prompt_tokens": e.get("prompt_tokens"), "response_tokens": e.get("response_tokens"), "peak_memory": e.get("peak_memory_bytes")}


def eval_rows(by_run):
    want = {rid for _, rid in by_run}
    for cohort in sorted({g.cohort for uses in by_run.values() for g, *_ in uses}):
        for (rid, u, split), r in sorted(analysis.evals(cohort).items()):
            if rid not in want:
                continue
            n = r["responses_per_question"]
            for q, k in (r.get("per_question_correct") or {}).items():
                yield {"run_id": rid, "update": u, "split": split, "item_id": q, "sample_id": f"0-{n - 1}", "reward": k / n, "verifier_version": r.get("verifier"),
                       "granularity": f"mean of {n} responses"}


def manifest(used):
    """Plain YAML written by hand (no YAML package on the nodes)."""
    q = json.dumps
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=spec.SPEC_PATH.parent, capture_output=True, text=True).stdout.strip()
    L = [f"commit: {q(code or None)}", f"spec: {q(str(spec.SPEC_PATH.name))}", f"spec_sha256: {q(spec.sha())}",
         "results_seen_before_the_design: " + q("DEV seeds 5-9 of OLMo and Qwen; the earlier baselines of CONF-S and of Llama in CONF-M"),
         "regenerate: " + q("bash scripts/run.sh collect"), "environment: " + q("v8 runtime of the work directory (.venv-cu126); versions are in each run's manifest.json"),
         "rng: " + q("srgc.stream_seed(training seed, update, purpose); purposes of draws, scoring, training, evaluation and refresh are distinct"), "cohorts:"]
    for cohort in sorted({g.cohort for g, *_ in used}):
        loc = next((read_json(r / "locator.json") for r in (v9c(cohort), v8c(cohort)) if (r / "locator.json").is_file()), {})
        cfg = env.cohort_config(cohort) if hasattr(env, "cohort_config") else {}
        L += [f"  {cohort}:", f"    model: {q(loc.get('model') or cfg.get('model'), default=str)}", f"    model_revision: {q(loc.get('model_revision') or cfg.get('model_revision'))}", "    data:"]
        for seed, r in sorted((loc.get("seeds") or {}).items(), key=lambda x: int(x[0])):
            f = Path(r.get("input_bundle") or "-")
            L.append(f"      {seed}: {q({'bundle': f.name, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None})}")
    L.append("policies:")
    seen = {}
    for g, seed, name, *_ in used:
        seen.setdefault((g.key, name), set()).add(seed)
    L += [f"  - {q({'setting': k, 'policy': n, 'seeds': sorted(s)})}" for (k, n), s in sorted(seen.items())]
    return "\n".join(L) + "\n"
