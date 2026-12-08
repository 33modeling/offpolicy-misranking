# switch-v10 design (2026-12-08)

switch-v10 adds two experiments to the ICML 2027 staged-selection study (manuscript: paper repo `v9/`, plan
`v9/PLAN.md`). They run on the switch-v9 infrastructure (`v9/v9lib`, root `$WORK/v9`) as two more stages,
`v10-seeds` and `v10-lr`; code in `v9/v9lib/v10.py`. Nothing in switch-v9 changes meaning: no V8 method hash, no
V9 run id and no V9 table changes.

Cluster command (every 4xH100 node, no arguments):

```sh
git pull --ff-only && sh v10/run.sh
```

`sh v10/run.sh` is the same as `sh v9/run.sh`: the V9 stages (X8-X21) keep priority and switch-v10 tasks start
only on a node that finds no V9 task ready, so the V9 results arrive first and this design can be revised from them before
its GPU hours are spent. `sh v10/run.sh status` shows the usual V9 status screen (V10 stages included); `sh v10/run.sh export` writes the
one-file text export (`sh v9/export_text.sh`). `sh v9/run.sh` also takes switch-v10 tasks after its own stages.
The cluster checkout is `33modeling/offpolicy-misranking` branch `master` (the 2026-11-28 export header shows
`code_root=/user-volume/offpolicy-misranking`, commit ff2e6ec on origin/master; the repository is public, no mirror).

## 1. State of the evidence (what this design starts from)

Measured (paper repo `v9/evidence/`): V8 final bank 2026-11-26, V9 cluster export 2026-11-28 04:00 UTC (X1-X5),
X22 analysis 2026-11-29. Not started or incomplete on that export: X8, X9, X11, X12 (0%), X10 (33/110); X13-X21 were
implemented after that export and have no results. No later export exists in the paper or code repositories.

Weak points of the current claims that switch-v9 does not address:

1. **Seed count outside OLMo-3 MATH.** Every cohort except OLMo-3 MATH has n = 5 seeds. At update 275, OLMo-3 MBPP
   Staged - Alignment is +3.10 [-3.14, +9.34] and Staged - SR +1.48 [-2.73, +5.70]; Qwen3.5 MBPP equal-compute
   Staged - Alignment is +1.30 [-1.43, +4.03] (Holm p = 1.0), the only cohort where the headline equal-compute claim
   is not significant, and at 275 it is -1.77 [-3.12, -0.41]. X4 added seeds 10-14 to OLMo-3 MATH only.
2. **One learning rate.** Every run uses AdamW 1e-5 constant (hard-coded in `srgc_rebuttal/torch_backend.py`). The
   theory says the switch is worth it because cached success rates stay accurate while the policy moves slowly
   (cached-ranking loss linear in the cache error, Lemma drift). The rate at which the policy moves is set by the
   learning rate, so both the result and the mechanism are untested along the one knob that controls drift. X5
   observed drift differences only across cohorts (confounded with model and task); X16-X18 treat the Qwen3.5 MBPP
   loss, but no experiment changes drift while holding model, task, data and seed fixed.

Points left out on purpose (not experiments, or no realistic gain before the deadline): Llama in the Staged
comparison (data exist, a reporting decision), a third task such as Knights-and-Knaves (new data, verifier and cache;
plan X7 on hold), full fine-tuning (about 330 GPU-h per arm set, new runtime), a cheaper Alignment implementation
(partly covered by X8 hold arms and X15 candidate counts).

## 2. v10-seeds: fresh seeds 10-14 in three more cohorts

- **Question.** Do the update-275 and pooled contrasts of X1 keep their sign with twice the seeds?
- **Cohorts, in priority order:** OLMo-3 MBPP, Qwen3.5 MBPP, Qwen3.5 MATH (`env.V10_SEED_COHORTS`). Seeds 10-14
  (`env.V10_SEEDS`, the seed registry's fresh test seeds; the stage blocks if the registry picks other seeds).
- **Arms:** Alignment (`on_continued`), SR (`sr_early`), Staged (`fixed_sr_t{tau0}`, tau0 from `$WORK/v9/frozen/tau.json`,
  no re-tuning) and Random (`uniform_early`, `late`: only when no other task is ready). Same V8 prospective path as X4
  (`prepare-seeds` logic in the V9 locator copy: same split and initial SR cache as seed 5, only the training RNG seed
  changes), 25-update prefix, training to 275, eval-final at 275 (300 questions x 8 responses).
- **Report (fixed now):** per cohort, seeds 10-14 alone and pooled seeds 5-14 (n = 10, X1 values for 5-9):
  Staged - Alignment, Staged - SR, SR - Alignment, Staged - Random; mean, 95% paired-t CI, W/T/L
  (`v10_seeds.tex`, `results.json` key `v10.seeds`). Only the pre-declared contrasts; no new switch time.
- **Reading rule (fixed now):** a claim of the form "Staged >= the weaker selector" for a cohort is kept only if the
  pooled n = 10 mean of Staged minus the weaker single selector (weaker = lower pooled mean of SR and Alignment) is
  >= 0; a sign flip between seeds 5-9 and 10-14 is reported as such.

## 3. v10-lr: learning-rate intervention (OLMo-3 MATH, seeds 5-9)

- **Question.** Is the Staged result robust to the learning rate, and does a faster-moving policy (more cache drift)
  shrink the gain from cached success rates, as the drift bound predicts?
- **Design.** From each seed's shared update-25 prefix (trained at 1e-5, the same state every X1 arm starts from) the
  AdamW learning rate is set to 3e-5 (`lrx3`, run first) or 3e-6 (`lrx03`) for every later update; the base rate 1e-5
  is the existing X1 / V8 bank data of the same seeds. Per rate and seed: one Alignment trajectory to 275 (snapshots
  every 25), SR (`bank_sr_t025`) from the prefix, Staged = SR branches of that trajectory at tau0 and at 100 and 150
  (`env.V10_LR_SWITCH`). Run ids carry the rate in the role (`v10_lrx3`, `v10_lrx03`) and the method record
  (`v10_learning_rate`).
- **Implementation of the rate.** The trainer hard-codes `AdamW(lr=1e-5)`, and a fork or resume restores the saved
  param_groups (lr 1e-5). The V9 child (`v9/child.py::install_lr_override`) patches `torch.optim.AdamW.__init__` and
  `torch.optim.Optimizer.load_state_dict` in that child process only, so every parameter group has the task's rate
  after construction and after every state load; the child prints the applied rate. The trainer builds one AdamW (LoRA
  parameters) and no other optimizer. Everything else (prompts, responses, candidates, refresh interval, cache,
  evaluation) is unchanged.
- **Measurements.** eval-final at 275 for all five arms; held-out curves (same spec as eval-final) at every retained
  snapshot 50..250 for Alignment, SR and Staged(tau0) (`late`); the X5 measurement (|p_t - p_beta|, sequence KL to the
  cache policy, split-half reliability) on each rate's Alignment trajectory at updates 50, 175, 275 (`late`), compared
  with X5 at 1e-5 on the same seeds.
- **Hypotheses and reading rule (fixed now).**
  - H1 (drift): mean |p_t - p_beta| at 175 and 275 orders 3e-6 < 1e-5 < 3e-5.
  - H2 (mechanism): the interaction (Staged - Alignment at the rate) - (Staged - Alignment at 1e-5), paired by seed,
    is negative at 3e-5 and SR - Alignment at 275 is smaller at 3e-5 than at 1e-5.
  - If H1 holds and the 3e-5 interaction is <= -0.5 pp with >= 4/5 seeds negative, the paper may state that faster
    policy movement shrinks the gain from the cached selector (the regime of Qwen3.5 MBPP). If |interaction| < 0.5 pp
    at both rates, the paper may state that the result holds over a 10x range of learning rates. Otherwise values only.
  - Switch-time shift: the P0 rule (earliest switch within 0.5 pp of the best mean, update 275) over {tau0, 100, 150}
    per rate is reported; a later choice at 3e-5 is the direction the theory predicts. Exploratory (n = 5, 3 points).

## 4. Records (every arm, every model)

- Snapshots every 25 updates and `latest.pt` every update (V8 `retain_every` 25, `latest_every` 1), for every run.
- `paper/v10_train_rewards.csv`: training-batch reward (`measure=training_batch_reward`) every 25 updates for every
  arm and seed: the value at that update and the mean over the 25-update window, from `training_stats.jsonl` (finished
  runs) or the attempts' `updates.jsonl` (running runs); Staged curves are stitched from the trajectory before the
  switch and the branch after it; missing windows are `status=unmeasured`.
- `paper/v10_heldout_rewards.csv`: held-out reward (`measure=heldout_final_split_reward_8_responses`) of every
  evaluated or planned snapshot, `status=unmeasured` with the reason where not evaluated. The two files are never
  merged and one is never used in place of the other. Intermediate held-out points exist only for v10-lr (OLMo-3);
  v10-seeds has held-out values at 275 only (Qwen eval-final costs about 15.5 GPU-h per snapshot) and its retained
  checkpoints allow later evaluation.
- Tables: `paper/v10_seeds.tex`, `paper/v10_lr.tex`; numbers in `paper/results.json` under `v10`. A cell is a number
  only when every seed it needs is measured, otherwise `\pending{V10}`.

## 5. Cost estimate (4xH100 device-hours, from measured switch-v9 incremental costs at lr 1e-5)

| Item | Per seed | Seeds | GPU-h |
|---|---|---|---|
| v10-seeds OLMo-3 MBPP: prefix 2.6 + Al 32.9 + SR 17.0 + Staged 18.6 | 71 | 5 | 356 |
| v10-seeds Qwen3.5 MBPP: prefix 11.8 + Al 145.6 + SR 80.0 + Staged 86.2 | 324 | 5 | 1,618 |
| v10-seeds Qwen3.5 MATH: prefix 14.4 + Al 139.4 + SR 89.5 + Staged 94.7 | 338 | 5 | 1,690 |
| v10-seeds Random (late): 17.1 / 85.1 / 79.4 | | 15 | 908 |
| v10-lr per rate: Al 31.7 + SR 16.4 + Staged branches 17.3 + 13.4 + 9.6 | 88 | 5 x 2 rates | 884 |
| v10-lr X5 measurement (about 4 per snapshot) | 12 | 5 x 2 | 120 |
| Evaluation: Qwen eval-final 15.5 x 4 arms x 10 seeds; OLMo evaluations (not recorded) | | | 620 + OLMo |

Core training and measurement about 4,670 GPU-h (about 5,580 with the late Random arms), plus evaluation. Costs at
3e-5 / 3e-6 can differ (response lengths change with the policy). With 50 nodes about 4 days, with 25 nodes about
8 days, after the remaining switch-v9 work when both commands share nodes.

## 6. Literature (arXiv ids checked 2026-12-08)

- Seeds and statistical power in RL: Henderson et al., Deep RL that Matters (1709.06560); Colas et al., How Many Random
  Seeds? (1806.08295); Agarwal et al., Deep RL at the Edge of the Statistical Precipice (2108.13264); Hochlehnert et
  al., A Sober Look at Progress in Language Model Reasoning (2504.07086): reasoning-RL gains of a few points are
  within seed and evaluation variance at small n. Motivates v10-seeds.
- Stale difficulty estimates: GRESO, Act Only When It Pays (2506.02177) skips prompts predicted from earlier epochs;
  MoPPS, Can Prompt Difficulty be Online Predicted (2507.04632) models how success rates move during training;
  Asynchronous RLHF (2410.18252) shows off-policy (stale) data degrades as the policy moves away from the data policy.
  Motivates v10-lr H1/H2: the learning rate controls how fast the cache becomes stale.
- RL-for-LLM conclusions depend on hyperparameters: The Art of Scaling RL Compute (2510.13786); Tricks or Traps? A Deep
  Dive into RL for LLM Reasoning (2508.08221). Motivates the learning-rate robustness reading.
- Selection by success rate / learnability: Learning to Reason at the Frontier of Learnability (2502.12272); DAPO
  (2503.14476) dynamic sampling (switch-v9 X11).

## 7. Verification (software only, not paper data)

- `CUDA_VISIBLE_DEVICES= python -m pytest v9/tests` (includes `v9/tests/test_v10.py`: the rate survives optimizer
  construction and state load and the first AdamW step moves by the new rate; run ids differ by rate; training-batch
  curves every 25 updates with unmeasured windows left empty; held-out rows separate; tables pending until every seed).
- `sh v9/fake/e2e_cpu.sh`: fake `$WORK` with V8 outputs, full `sh v9/run.sh` (V10 stages included), rerun, status.
- GPU-only checks on the first tasks: the child log line `V10 child: AdamW learning rate set to 3e-05` for v10-lr
  tasks; Qwen fresh-seed preparation (`prepare-seeds` for qwen cohorts has not run on the cluster before).
