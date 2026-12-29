"""X23-X24: two new experiments on the V9 infrastructure (design: docs/SWITCH_V9_X23_X24_DESIGN.md).

x23  Fresh training seeds 10-14 in OLMo-3 MBPP, Qwen3.5 MBPP and Qwen3.5 MATH (X4 did OLMo-3 MATH only).
           Same V8 prospective path as X4: V8 prepare-seeds logic in the V9 locator copy (same split and initial
           cache, only the training RNG seed changes) -> 25-update prefix -> Alignment (on_continued), SR (sr_early),
           Staged (fixed_sr_t{tau0}) and Random (uniform_early, `late`) to 275 -> eval-final at 275.
x24     Learning-rate intervention on OLMo-3 MATH seeds 5-9. From each seed's shared update-25 prefix (trained at
           the original 1e-5), the AdamW learning rate is set to each env.X24_LR value for every later update. Per rate:
           one Alignment trajectory to 275 (snapshots every 25), SR from the prefix, Staged = SR branches of that
           trajectory at tau0 and env.X24_SWITCH. eval-final at 275 for every arm; held-out curves every 25 updates
           (Alignment, SR, Staged at tau0) and the X5 drift measurement at env.X24_MEASURE_UPDATES are `late`.

Every run keeps a snapshot every 25 updates (V8 retain_every) and its per-update training-batch reward. collect writes
training-batch rewards and held-out evaluation rewards to two separate files; a value that was not measured is written
as status=unmeasured, never filled in.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import env
from .common import Blocked, cfg, ensure_locator, eval_item, frozen_tau, is_complete, item, measurement, v9c

SEEDS_STAGE = "x23"
LR_STAGE = "x24"
SEEDS_ARMS = {"alignment": "on_continued", "sr": "sr_early", "random": "uniform_early"}


# ================================================================ x23
def seeds_items():
    try:
        tau = frozen_tau()
    except Blocked as exc:
        return [item(SEEDS_STAGE, c, "all", "blocked", str(exc)) for c in env.X23_COHORTS]
    out = []
    for cohort in env.X23_COHORTS:
        try:
            out += _seeds_cohort(cohort, tau)
        except Blocked as exc:
            out.append(item(SEEDS_STAGE, cohort, "all", "blocked", str(exc)))
        except Exception as exc:  # noqa: BLE001 - one cohort's preparation error must not hide the others
            out.append(item(SEEDS_STAGE, cohort, "all", "blocked",
                            f"seed preparation error: {type(exc).__name__}: {exc}"))
    return out


def _seeds_cohort(cohort, tau):
    from switching import matrix as mx
    from switching.cluster import ClusterLocator
    from .stages import _train_then_eval, x4_prepare
    loc = x4_prepare(cohort)          # fresh-seed bundles 10-14 in the V9 locator copy (blocks if the registry differs)
    c = cfg(cohort, role="test")
    root = v9c(cohort)
    H = c["training"]["matched_update_endpoint"]
    seeds = list(env.X23_SEEDS)
    cl = ClusterLocator(root, c)
    arms = dict(SEEDS_ARMS, staged=f"fixed_sr_t{tau:03d}")
    out = []
    prefixes, _ = mx.build_stage("prefix", c, cl, root, role="test", seeds=seeds)
    for task in prefixes:
        seed = task["training_seed"]
        if not is_complete(root, task["run_id"]):
            out.append(item(SEEDS_STAGE, cohort, f"s{seed}.prefix", "ready", task=task, seed=seed))
            out += [item(SEEDS_STAGE, cohort, f"s{seed}.{a}", "blocked", "waiting for the prefix of this seed",
                         seed=seed, arm=a, **({"late": True} if a == "random" else {})) for a in arms]
            continue
        out.append(item(SEEDS_STAGE, cohort, f"s{seed}.prefix", "done", seed=seed))
        tasks, _ = mx.build_stage("prospective", c, cl, root, role="test", seeds=[seed],
                                  prospective_methods=list(arms.values()))
        by = {t["method_id"]: t for t in tasks}
        for arm in ("alignment", "sr", "staged", "random"):
            mid = arms[arm]
            t = by.get(mid) or next(t for t in tasks if mid in t.get("aliases", []))
            out += _train_then_eval(SEEDS_STAGE, cohort, root, t, H, f"s{seed}.{arm}", seed=seed, arm=arm, loc=loc,
                                    **({"late": True} if arm == "random" else {}))
    return out


# ================================================================ x24
def lr_task(c, tag, lr, **kw):
    """V8 train task with the learning rate in the role (run id) and in the method record (manifest); the child sets
    every AdamW parameter group to `learning_rate_override` after the optimizer is built and after every state load."""
    from switching import matrix as mx
    t = mx.train_task(c, role=f"x23_x24_{tag}", stage=LR_STAGE, extra={"x24_learning_rate": lr}, **kw)
    t["learning_rate_override"] = lr
    return t


def lr_switch_times(tau):
    return sorted({tau, *env.X24_SWITCH})


def staged_arm(t, tau):
    return "staged" if t == tau else f"staged_t{t:03d}"


def lr_items():
    try:
        tau = frozen_tau()
    except Blocked as exc:
        return [item(LR_STAGE, env.X24_COHORT, "all", "blocked", str(exc))]
    try:
        return _lr_cohort(env.X24_COHORT, tau)
    except Blocked as exc:
        return [item(LR_STAGE, env.X24_COHORT, "all", "blocked", str(exc))]


def lr_runs(c, cl, root, tag, lr, seed, tau):
    """{arm: task} of one rate and seed (the Staged branches only once their trajectory snapshot exists), or None
    when the seed has no prefix yet."""
    from switching import matrix as mx
    P, H, k = c["training"]["prefix_updates"], c["training"]["matched_update_endpoint"], cl.interval
    try:
        prefix = cl.prefix(seed)
    except Exception:  # noqa: BLE001 - no prefix recorded for this seed yet
        return None
    traj = lr_task(c, tag, lr, seed=seed, method_id="on_continued", parent=prefix, horizon=H, interval=k)
    runs = {"alignment": traj,
            "sr": lr_task(c, tag, lr, seed=seed, method_id=f"bank_sr_t{P:03d}", parent=prefix, horizon=H, interval=k)}
    for t in lr_switch_times(tau):
        snap = mx.parent_from_snapshot(root, traj["run_id"], t)
        runs[staged_arm(t, tau)] = None if snap is None else lr_task(
            c, tag, lr, seed=seed, method_id=f"bank_sr_t{t:03d}", parent=snap, horizon=H, interval=k,
            deps=[traj["run_id"]])
    return runs


def segments(arm, runs, tau, P, H):
    """[(run_id, lo, hi)]: the run that holds each update (lo, hi] of an arm's curve."""
    traj = runs["alignment"]["run_id"]
    if arm == "alignment":
        return [(traj, P, H)]
    if arm == "sr":
        return [(runs["sr"]["run_id"], P, H)]
    t = tau if arm == "staged" else int(arm.rsplit("_t", 1)[1])
    br = runs.get(arm)
    return [(traj, P, t)] + ([(br["run_id"], t, H)] if br else [])


def _lr_cohort(cohort, tau):
    from .stages import _train_then_eval
    from switching.cluster import ClusterLocator
    loc = ensure_locator(cohort)
    c = cfg(cohort)
    root = v9c(cohort)
    P, H = c["training"]["prefix_updates"], c["training"]["matched_update_endpoint"]
    cl = ClusterLocator(root, c)
    arms = ["alignment", "sr"] + [staged_arm(t, tau) for t in lr_switch_times(tau)]
    out, late = [], []
    for tag, lr in env.X24_LR:
        for seed in c["seeds"]["training"]:
            runs = lr_runs(c, cl, root, tag, lr, seed, tau)
            if runs is None:
                out += [item(LR_STAGE, cohort, f"s{seed}.{tag}.{a}", "blocked", "waiting for the V8 prefix of this seed",
                             seed=seed, arm=a, lr_tag=tag) for a in arms]
                continue
            for arm in arms:
                task = runs.get(arm)
                key = f"s{seed}.{tag}.{arm}"
                if task is None:
                    t = tau if arm == "staged" else int(arm.rsplit("_t", 1)[1])
                    out.append(item(LR_STAGE, cohort, key, "blocked", f"waiting for the {tag} trajectory at update {t}",
                                    seed=seed, arm=arm, lr_tag=tag))
                    continue
                out += [dict(i, lr_tag=tag) for i in
                        _train_then_eval(LR_STAGE, cohort, root, task, H, key, seed=seed, arm=arm, loc=loc)]
            late += _lr_curve_items(cohort, root, loc, runs, tag, seed, tau, P, H)
            late += _lr_measure_items(cohort, runs["alignment"], tag, seed, root)
    return out + late


def _lr_curve_items(cohort, root, loc, runs, tag, seed, tau, P, H):
    """Held-out (final split, 8 responses) reward of the retained snapshots P+25 ... H-25 of Alignment, SR and Staged
    (tau0); update H is the eval-final item. Same spec as eval-final, so an evaluated snapshot is never redone."""
    from switching import matrix as mx
    out = []
    for arm in ("alignment", "sr", "staged"):
        segs = segments(arm, runs, tau, P, H)
        for u in range(P + 25, H, 25):
            key = f"s{seed}.{tag}.{arm}.u{u:03d}"
            seg = next((s for s in segs if s[1] < u <= s[2]), None)
            if seg is None or not mx.snapshot_index(root, seg[0]).get(u):
                out.append(item(LR_STAGE, cohort, key + ".eval", "blocked", f"waiting for the {arm} snapshot {u}",
                                seed=seed, arm=arm, update=u, lr_tag=tag, late=True, curve=True))
                continue
            ev = eval_item(LR_STAGE, cohort, root, seg[0], u, key + ".eval", loc=loc)
            ev.update(seed=seed, arm=arm, update=u, run_id=seg[0], lr_tag=tag, late=True, curve=True)
            out.append(ev)
    return out


def _lr_measure_items(cohort, traj, tag, seed, root):
    """X5 measurement (reliability, |p_t - p_beta|, KL to the cache policy) of the rate's Alignment trajectory."""
    from switching import matrix as mx
    from switching.common import sha256_json
    from .measure import MEASURE_SPEC, HALF
    out = []
    for u in env.X24_MEASURE_UPDATES:
        key = f"s{seed}.{tag}.measure.u{u:03d}"
        s = mx.snapshot_index(root, traj["run_id"]).get(u)
        if not s:
            out.append(item(LR_STAGE, cohort, key, "blocked", f"waiting for the {tag} trajectory snapshot {u}",
                            seed=seed, update=u, lr_tag=tag, late=True, measure=True))
            continue
        snap = {"path": str(root / "runs" / traj["run_id"] / s["path"]), "sha256": s["sha256"]}
        spec = {"spec": MEASURE_SPEC, "half": HALF, "snapshot": snap["sha256"]}
        task = {"kind": "measure", "task_id": f"x24lr.{tag}.{cohort}.s{seed}.u{u:03d}.{sha256_json(spec)[:8]}",
                "cohort_id": cohort, "training_seed": seed, "completed_update": u,
                "snapshot_path": snap["path"], "snapshot_sha256": snap["sha256"],
                "source": {"kind": "x24_lr_trajectory", "run_id": traj["run_id"], "learning_rate_tag": tag},
                "responses_half": HALF, "validation_responses": 8, "out_dir": f"x24lr/{tag}/s{seed}/u{u:03d}",
                "beta": {"policy": "pretrained base model without the LoRA adapter (theta_0, the SR-cache policy)",
                         "log_prob": "peft disable_adapter()"}}
        task, summary, note = measurement(v9c(cohort), task)
        if summary is not None:
            out.append(item(LR_STAGE, cohort, key, "done", note, seed=seed, update=u, lr_tag=tag, late=True, measure=True,
                            summary=str(summary)))
        else:
            out.append(item(LR_STAGE, cohort, key, "ready", note, task=task, seed=seed, update=u, lr_tag=tag, late=True,
                            measure=True))
    return out


# ================================================================ records: training-batch reward curves
def batch_rewards(root, run_id):
    """{update: mean training-batch reward} of one run: training_stats.jsonl (finished runs), else the attempts'
    updates.jsonl (latest record per update). Updates without a recorded reward are absent."""
    rdir = Path(root) / "runs" / (run_id or "")
    out = {}
    p = rdir / "training_stats.jsonl"
    if p.is_file():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("valid_response_count"):
                    out[int(r["completed_update"])] = float(r["reward_sum"]) / float(r["valid_response_count"])
        if out:
            return out
    for f in sorted((rdir / "attempts").glob("*/updates.jsonl")) if (rdir / "attempts").is_dir() else []:
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = (r.get("metrics") or {}).get("sample_reward")
            if m is not None and r.get("completed_updates") is not None:
                out[int(r["completed_updates"])] = float(m)
    return out


def curve_rows(root, segs, P, H, every=25, **label):
    """Training-batch reward every `every` updates from the arm's segments: the reward at that update and the mean
    over the window (u - every, u]; missing values are status=unmeasured."""
    per = {}
    for rid, lo, hi in segs:
        for u, v in batch_rewards(root, rid).items():
            if lo < u <= hi:
                per[u] = v
    rows = []
    for u in range(P + every, H + 1, every):
        win = [per[x] for x in range(u - every + 1, u + 1) if x in per]
        rows.append({**label, "update": u, "measure": "training_batch_reward",
                     "reward_at_update": per.get(u), "window_mean": sum(win) / len(win) if win else None,
                     "window_updates_recorded": len(win), "window_updates": every,
                     "status": "measured" if win else "unmeasured",
                     "run_ids": ";".join(s[0] for s in segs)})
    return rows


# ================================================================ collect
def _rid(it):
    return it.get("run_id") or (it.get("task") or {}).get("run_id")


def _vals(items, *, stage, cohort, seeds, arm, tag=None, update=None):
    """{seed: reward} from done eval items (None where not measured)."""
    v = {s: None for s in seeds}
    for it in items:
        if (it["stage"] == stage and it["cohort"] == cohort and it.get("arm") == arm and it.get("seed") in v and
                it.get("lr_tag") == tag and str(it["key"]).endswith(".eval") and it["state"] == "done" and
                (update is None and not it.get("curve") or it.get("update") == update)):
            v[it["seed"]] = it.get("value")
    return v


def tables(tau, items_seeds, items_lr, x1, x5_rows):
    """(results dict, {file name: text}, training-curve rows, held-out rows)."""
    from .collect import NAMES, PREAMBLE, contrast, fmt_delta, fmt_pct, mean, pct
    res, files, train_rows, held_rows = {"seeds": {}, "lr": {}}, {}, [], []
    S = list(env.X23_SEEDS)
    old = [5, 6, 7, 8, 9]

    # ---- x23
    lines = [PREAMBLE, f"% X23-X24 fresh seeds 10--14 (V8 prospective path, Staged = fixed switch at tau0={tau}); "
             "update-275 reward, paired differences in pp [95\\% paired-t CI] (W/T/L). Pooled = seeds 5--14 with the "
             "X1 values of seeds 5--9.",
             "\\begin{tabular}{llll}", "\\toprule", "Cohort & Contrast & Seeds 10--14 & Seeds 5--14 \\\\", "\\midrule"]
    for cohort in env.X23_COHORTS:
        v = {a: _vals(items_seeds, stage=SEEDS_STAGE, cohort=cohort, seeds=S, arm=a)
             for a in ("alignment", "sr", "staged", "random")}
        prior = (x1.get(cohort) or {}).get("per_seed") or {}
        both = {a: {**{s: (prior.get(a) or {}).get(s) for s in old}, **v[a]} for a in v}
        r = {"per_seed": v, "means": {a: mean(v[a].values()) if all(x is not None for x in v[a].values()) else None
                                      for a in v}}
        for name, a, b in (("staged_minus_alignment", "staged", "alignment"), ("staged_minus_sr", "staged", "sr"),
                           ("sr_minus_alignment", "sr", "alignment"), ("staged_minus_random", "staged", "random")):
            r[name] = contrast(v[a], v[b], S, name)
            r[name + "_pooled_5_14"] = contrast(both[a], both[b], old + S, name + " (seeds 5-14)")
            lines.append(f"{NAMES[cohort]} & {name.replace('_minus_', ' $-$ ').replace('_', ' ')} & "
                         f"{fmt_delta(r[name], 'X23-X24')} & {fmt_delta(r[name + '_pooled_5_14'], 'X23-X24')} \\\\")
        res["seeds"][cohort] = r
        for arm, mid in (*SEEDS_ARMS.items(), ("staged", f"fixed_sr_t{tau:03d}")):
            for s in S:
                rid = next((_rid(it) for it in items_seeds if it["cohort"] == cohort and it.get("seed") == s
                            and it.get("arm") == arm and str(it["key"]).endswith(".train") and _rid(it)), None)
                if rid:
                    c = cfg(cohort)
                    train_rows += curve_rows(v9c(cohort), [(rid, c["training"]["prefix_updates"],
                                                           c["training"]["matched_update_endpoint"])],
                                             c["training"]["prefix_updates"], c["training"]["matched_update_endpoint"],
                                             stage=SEEDS_STAGE, cohort=cohort, seed=s, arm=arm, lr="1e-05")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    files["x23_seeds.tex"] = "\n".join(lines)

    # ---- x24
    cohort = env.X24_COHORT
    taus = lr_switch_times(tau)
    arms = ["alignment", "sr"] + [staged_arm(t, tau) for t in taus]
    base = (x1.get(cohort) or {}).get("per_seed") or {}
    lines = [PREAMBLE, f"% X23-X24 learning-rate intervention, {NAMES[cohort]}, seeds 5--9: AdamW lr changed at "
             f"update 25 (shared prefix at 1e-5). Update-275 reward (\\%), paired differences in pp. Base row = X1 "
             f"(lr 1e-5, V8 bank). Interaction = (Staged $-$ Alignment at the rate) $-$ (same at 1e-5), paired by seed.",
             "\\begin{tabular}{lrrrll}", "\\toprule",
             "Rate & Alignment & SR & Staged & Staged$-$Alignment & Staged$-$SR \\\\", "\\midrule"]
    bm = {a: mean(base.get(a, {}).get(s) for s in old) if all(base.get(a, {}).get(s) is not None for s in old)
          else None for a in ("alignment", "sr", "staged")}
    lines.append(f"1e-5 (X1) & {fmt_pct(pct(bm['alignment']), 'X23-X24')} & {fmt_pct(pct(bm['sr']), 'X23-X24')} & "
                 f"{fmt_pct(pct(bm['staged']), 'X23-X24')} & "
                 f"{fmt_delta((x1.get(cohort) or {}).get('staged_minus_alignment'), 'X23-X24')} & "
                 f"{fmt_delta((x1.get(cohort) or {}).get('staged_minus_sr'), 'X23-X24')} \\\\")
    drift_lines = []
    for tag, lr in env.X24_LR:
        v = {a: _vals(items_lr, stage=LR_STAGE, cohort=cohort, seeds=old, arm=a, tag=tag) for a in arms}
        means = {a: mean(v[a].values()) if all(x is not None for x in v[a].values()) else None for a in arms}
        r = {"learning_rate": lr, "per_seed": v, "means": means,
             "staged_minus_alignment": contrast(v["staged"], v["alignment"], old, "Staged - Alignment"),
             "staged_minus_sr": contrast(v["staged"], v["sr"], old, "Staged - SR"),
             "sr_minus_alignment": contrast(v["sr"], v["alignment"], old, "SR - Alignment")}
        d_rate = {s: None if v["staged"][s] is None or v["alignment"][s] is None else v["staged"][s] - v["alignment"][s]
                  for s in old}
        d_base = {s: None if (base.get("staged") or {}).get(s) is None or (base.get("alignment") or {}).get(s) is None
                  else base["staged"][s] - base["alignment"][s] for s in old}
        r["interaction_staged_minus_alignment"] = contrast(d_rate, d_base, old, "rate effect on Staged - Alignment")
        for t in taus:
            a = staged_arm(t, tau)
            r[f"{a}_minus_alignment"] = contrast(v[a], v["alignment"], old, f"Staged({t}) - Alignment")
        # switch-time rule of P0 (earliest switch within 0.5 pp of the best mean) over the Staged branches, update 275
        ms = {t: means[staged_arm(t, tau)] for t in taus}
        if all(m is not None for m in ms.values()):
            top = max(ms.values())
            r["rule_tau_275"] = min(t for t, m in ms.items() if m >= top - env.TAU_TOLERANCE_PP / 100.0)
        else:
            r["rule_tau_275"] = None
        res["lr"][tag] = r
        lines.append(f"{lr:.0e} & {fmt_pct(pct(means['alignment']), 'X23-X24')} & {fmt_pct(pct(means['sr']), 'X23-X24')} & "
                     f"{fmt_pct(pct(means['staged']), 'X23-X24')} & {fmt_delta(r['staged_minus_alignment'], 'X23-X24')} & "
                     f"{fmt_delta(r['staged_minus_sr'], 'X23-X24')} \\\\")
        drift_lines.append(f"% {tag} (lr {lr:.0e}): interaction {fmt_delta(r['interaction_staged_minus_alignment'], 'X23-X24')}; "
                           f"SR - Alignment {fmt_delta(r['sr_minus_alignment'], 'X23-X24')}; rule tau at 275 = "
                           f"{r['rule_tau_275'] if r['rule_tau_275'] is not None else 'pending'}; Staged(t) - Alignment: "
                           + "; ".join(f"t={t} {fmt_delta(r[staged_arm(t, tau) + '_minus_alignment'], 'X23-X24')}"
                                       for t in taus))
        # drift of the rate's Alignment trajectory against the cache policy (X5 summary fields)
        r["drift"] = {}
        for u in env.X24_MEASURE_UPDATES:
            got = [json.loads(Path(it["summary"]).read_text()) for it in items_lr if it.get("measure") and it["state"] == "done"
                   and it.get("lr_tag") == tag and it.get("update") == u and it.get("seed") in old]
            r["drift"][u] = {"n_seeds": len(got), "status": "measured" if len(got) == len(old) else "unmeasured",
                             **{k: (mean([g.get(k) for g in got]) if len(got) == len(old) else None)
                                for k in ("abs_p_shift_mean", "kl_seq_mean", "rho_on_split_half_pearson",
                                          "rho_sr_split_half_pearson", "mean_p_t", "mean_p_beta")}}
            b = [x for x in x5_rows if x.get("cohort") == cohort and x.get("update") == u and x.get("status") == "measured"]
            r["drift"][u]["base_lr_abs_p_shift_mean"] = (mean([x.get("abs_p_shift_mean") for x in b])
                                                         if len(b) == len(old) else None)
            d = r["drift"][u]
            drift_lines.append(f"% {tag} drift u={u}: |p_t-p_beta| {d['abs_p_shift_mean']} (lr 1e-5: "
                               f"{d['base_lr_abs_p_shift_mean']}), KL_seq {d['kl_seq_mean']}, n={d['n_seeds']}")
        # records: training-batch curves and held-out rewards, every arm and seed
        c = cfg(cohort)
        cl_root = v9c(cohort)
        P, H = c["training"]["prefix_updates"], c["training"]["matched_update_endpoint"]
        for s in old:
            run_ids = {it["arm"]: _rid(it) for it in items_lr if it.get("lr_tag") == tag and
                       it.get("seed") == s and str(it["key"]).endswith(".train") and _rid(it)}
            if "alignment" not in run_ids:
                continue
            runs = {a: ({"run_id": run_ids[a]} if a in run_ids else None) for a in arms}
            for a in arms:
                if a == "sr" and runs["sr"] is None:
                    continue
                train_rows += curve_rows(cl_root, segments(a, runs, tau, P, H), P, H, stage=LR_STAGE, cohort=cohort,
                                         seed=s, arm=a, lr=f"{lr:.0e}")
    lines += ["\\bottomrule", "\\end{tabular}", *drift_lines, ""]
    files["x24_lr.tex"] = "\n".join(lines)

    # ---- held-out rewards (eval-final split, 8 responses), every evaluated or planned snapshot
    for it in list(items_seeds) + list(items_lr):
        if not str(it["key"]).endswith(".eval") or it.get("seed") is None:
            continue
        upd = it.get("update") or cfg(it["cohort"])["training"]["matched_update_endpoint"]
        held_rows.append({"stage": it["stage"], "cohort": it["cohort"], "seed": it["seed"], "arm": it.get("arm"),
                          "lr": dict(env.X24_LR).get(it.get("lr_tag"), 1e-5), "update": upd,
                          "measure": "heldout_final_split_reward_8_responses",
                          "reward_fraction": it.get("value") if it["state"] == "done" else None,
                          "status": "measured" if it["state"] == "done" else "unmeasured",
                          "reason": None if it["state"] == "done" else (it.get("reason") or it["state"]),
                          "run_id": it.get("run_id"), "eval_file": it.get("eval_file")})
    return res, files, train_rows, held_rows


TRAIN_FIELDS = ["stage", "cohort", "seed", "arm", "lr", "update", "measure", "reward_at_update", "window_mean",
                "window_updates_recorded", "window_updates", "status", "run_ids"]
HELD_FIELDS = ["stage", "cohort", "seed", "arm", "lr", "update", "measure", "reward_fraction", "status", "reason",
               "run_id", "eval_file"]
