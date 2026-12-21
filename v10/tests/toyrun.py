"""Toy-backend helpers for the V10 tests (ToyBackend of the frozen package, V8 runner, CPU)."""

from pathlib import Path

from switching import backends, coderepo, matrix as mx, snapshots, spec
from switching.common import read_json, read_jsonl
from switching.engine import make_engine_class
from switching.runner import Interrupted, execute_train
from switching.smoke import Locator, make_prefix, toy_ctx

from v10lib import hooks, tasks


def setup(root, seed=5, horizon=None):
    srgc = coderepo.srgc()
    PE = make_engine_class(srgc)
    feat, ans, data = backends.toy_problem(0)
    cfg = spec.resolve("olmo_math", role="smoke", extra={"cohort_id": "smoke_toy", "model": {
        "repository": "toy", "revision": "code-repo"}, "seeds": {"training": [seed]}})
    H = horizon or cfg["training"]["matched_update_endpoint"]
    ctx = toy_ctx(Path(root), seed, srgc, PE, feat, ans, data, H)
    make_prefix(ctx, seed, cfg["training"]["prefix_updates"], srgc)
    return {"cfg": cfg, "ctx": ctx, "root": Path(root), "H": H, "seed": seed,
            "prefix": Locator(root, cfg, 25).prefix(seed), "srgc": srgc, "PE": PE}


def run(env, task, stop_after=None):
    ctx = env["ctx"]
    ctx.engine_class = env["PE"]
    hooks.install_ctx(ctx, env["root"], task)
    t = dict(task)
    if stop_after is not None:
        t["debug_stop_after_update"] = stop_after
    try:
        execute_train(t, ctx)
    except Interrupted:
        return "interrupted"
    return read_json(env["root"] / "runs" / task["run_id"] / "manifest.json")["status"]


def plain(env, method_id, parent=None, role="t"):
    return mx.train_task(env["cfg"], role=role, seed=env["seed"], method_id=method_id,
                         parent=parent or env["prefix"], horizon=env["H"], stage="test")


def seq(env, arm="seq", role="t"):
    return tasks.seq_task(env["cfg"], role=role, seed=env["seed"], arm=arm, parent=env["prefix"],
                          horizon=env["H"], stage="test")


def updates(env, task):
    rows = {}
    for p in sorted((env["root"] / "runs" / task["run_id"] / "attempts").glob("*/updates.jsonl")):
        for r in read_jsonl(p):
            rows[r["completed_updates"]] = r
    return [rows[k] for k in sorted(rows)]


def final_state(env, task):
    return snapshots.load(env["root"] / "runs" / task["run_id"] / "latest.pt")["engine"]
