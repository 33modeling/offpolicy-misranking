# switch-v11: the experiments of the 2026-12-27 plan

Same commands, queue, status screen and report as V9 and V10: `bash scripts/run.sh [status|report|retry-failed]`. The
stages `f1` to `f19` run after `x28`. Results: `$WORK/v9/paper/v11_report.txt`, record files in `$WORK/v9/paper/v11/`.
Settings that define a run are in `v11/frozen/spec.json` (f1 to f14), `v11/frozen/added.json` (f15, f16) and `v11/frozen/added2.json` (f17 to f19); `v10/frozen/rule.json` and `srgc_rebuttal/` are not changed.

## Names

| Name | Policy |
|---|---|
| A, C, R | Alignment, Cached, Random for the whole run |
| F50 | Alignment to update 50, then Cached |
| T19 | the trainer's own rule on eq. 19 (`srgc_current`) |
| S3 | the main rule on eq. 3 (`seq` of V10) |
| T3, N3 | eq. 3 with two negatives or the [-,+,-] exception (T), or strictly two negatives (N) |
| B3 | S3 with every D replaced by D - lambda, lambda from a cost ratio fixed before the run |
| REV | S3, then one return to Alignment after two checks in a row with D > 0 |
| REF | S3, then one rebuild of the success-rate cache when the rates have drifted for two blocks |

Sets: DEV = OLMo and Qwen, seeds 5-9. CONF-S = the same settings, seeds 10-14. CONF-M = Llama and Gemma, seeds 5-9.

## Stages

GPU-hours are planned values from the manuscript's cost table, without evaluations and without Gemma (not measured yet).

| Stage | What runs | Plan item | GPU-h |
|---|---|---|---|
| f1 | T19, T3, N3 and F50 on CONF-S and CONF-M | E04, E05 | 5,900 |
| f2 | per-response gradients on DEV states 25, 125, 250 (seeds 5, 6 with 80 candidates and three projection sizes) | E02, E03, E15, theorems 4.4, 4.5 | 1,300 |
| f3 | A and C from the same state at 25, 75, 125, 175, 225, evaluated after 1 and 25 updates on validation prompts no pass uses | E06 | 400 |
| f4 | D and current success rates on the saved states of S3 after its switch; a second cache of the initial model | E10, E11 | 900 |
| f5 | branches of S3: REV, REF; on DEV also refresh at the switch, F50 with a refresh at 100, a mixed-difficulty cached selector | E10, E11, related work | up to 4,400 |
| f6 | B3 on all sets | E08 | 2,800 |
| f7 | extensions up to update 400 and evaluations for 0.75, 1 and 1.25 times the budget | E07 | 3,300 |
| f8 | C and R holding their 4 prompts for 25 updates (Qwen; X8 has OLMo); Alignment rescored every 5 or 50 updates | E09 | 1,900 |
| f9 | C and R from the initial model; three low-cost baselines tuned on OLMo MATH seeds 5, 6 | E12 | 2,900 |
| f10 | benchmarks for S3, and HumanEval with added tests for A, C, F50, R and S3 | E13 | evaluations |
| f11 | new MATH pool, MATH-500 as the test set, A, C, F50, S3 | E13 | 450 |
| f12 | RLOO and GRPO with the same learning-rate search, then A, C, F50, S3 | E14 | 1,300 |
| f13 | harder or easier candidates between updates 125 and 200: S3, C, REV, REF | E16 | 800 |
| f14 | seeds 15-19; closed until `fresh.open` is true in the spec | FRESH | not counted |
| f15 | A, C, F50 and S3 from update 275 to 525 on OLMo MATH and OLMo MBPP, seeds 5-9; S3 keeps checking | E17 | not measured |
| f16 | S3 at learning rates 3e-5 and 3e-6 on OLMo MATH, seeds 5-9; controls are the X24 runs | E18 | not measured |
| f17 | Cached with rates that follow its own training rewards, from update 25 (O) and after the switch of S3 (S3O); OLMo MATH and MBPP, seeds 5-9 | E19 | up to 340 |
| f18 | Alignment that draws 4 of its 12 best prompts at every update (A12); OLMo MATH and MBPP, seeds 5-9 | E20 | 320 |
| f19 | knights-and-knaves puzzles, 400 candidates, 300 test puzzles, A, C, S3, F50, R; OLMo, seeds 5-9 | E21 | up to 570 |

f15 and f16 were added on 2026-12-29, before any of their runs. They are exploratory and have no part in the decision.

- **f15.** The theory says that the regret of S3 stays bounded as training gets longer and that of a fixed time does not. f7 stops at
  update 400 and continues without checks, so it cannot test this. The report gives the deficit to the better of A and C at 275 and at 525.
  An S3 run that has not switched continues with its accumulated sum (engine key `keep_sum`); it equals an uninterrupted run
  (`test_longer_training_is_the_uninterrupted_main_rule`).
- **f16.** The cached rates describe the initial model, and the learning rate sets how fast the policy leaves it. X24 has A, C and fixed
  times at both rates, but not S3.

f17 to f19 were added on 2027-01-02, before any of their runs. They are exploratory as well. Their GPU-hours are the cost table's
values per run times the number of runs; puzzle responses may be longer or shorter than MATH responses.

- **f17.** Answers "Cached wins only because its rates are never updated, or Alignment loses only to old rates". Needs the rate f9 chooses.
- **f18.** Answers "Alignment is worse late only because it repeats 4 prompts for 25 updates". f8 tests the reverse (Cached held for 25 updates).
- **f19.** Answers "only mathematics and short Python functions". The puzzles are made by `v11lib/knights.py`, each with exactly one answer. The
  runs start only if at least 80 of the 400 candidates have a success rate between 0 and 1 under the initial model; otherwise the stage closes.

E22 is a replay without GPU: S3 deciding at every second check, and S3 with the switch times of the other seeds.

CPU only, in the report: E00, E01, E02, E05 (replays), the theorem simulations, the registered decision and sample sizes.

## How runs are saved GPU time

A policy that differs from S3 only after its switch is trained as a branch from the state S3 saved. The branch gets the model,
optimizer, draws and seeds that an uninterrupted run has (`test_branches_after_the_switch_are_the_uninterrupted_policy`).
`v11/v11lib/runs.py` lists the segments of each policy and adds the cost of the extra measurements. `not needed` in the status
means that the condition of a branch never occurred: the policy is then the S3 run plus its measurements.

## Values written once

| File | Content | Written when |
|---|---|---|
| `<cohort>/frozen/v11_budget_<set>.json` | equal-time budget: mean cost of T19 at 275 | all T19 runs of the set are finished; reads costs only |
| `frozen/v11/refresh.json` | drift threshold, 75th percentile of the DEV blocks | all DEV rates of f4 are measured |
| `<cohort>/frozen/v11_kappa.json` | pass cost / Cached update cost (Gemma; the other cohorts use the table in the spec) | the Gemma A and C runs are finished |
| `frozen/v11/cheap_<kind>.json`, `<cohort>/frozen/v11_rate_<objective>.json` | settings chosen on validation prompts | their tuning runs are evaluated |

## Differences from the plan

- E06 asks for a continuous validation loss. The prompts have no reference solutions, so each branch is evaluated with 32 responses per prompt.
- E13: the MATH problems stored outside MATH-500 are 500. All are used: 400 candidates, 100 validation.
- The added HumanEval tests are those that compare with a literal, at most 60 per problem.
- `eval.csv.gz` replaces `eval.parquet` (no parquet writer on the nodes). A stored evaluation holds the number of correct responses per question, not each response.
- The queue takes tasks in a fixed order; the plan's random order within blocks is not implemented.

## Code

| Part | File | Test |
|---|---|---|
| settings, stopping rules | `v11lib/spec.py`, `rules.py` | `tests/test_v11_rules.py` |
| training arms | `engine.py`, `tasks.py` | `tests/test_v11_engine.py` |
| measurements | `measure.py`, `split.py` | `tests/test_v11_measure.py` |
| policies, costs, branches after the switch | `runs.py`, `after.py` | `tests/test_v11_stages.py` |
| queue | `stages.py`, `added.py` (f15, f16), `added2.py` and `knights.py` (f17 to f19) | `tests/test_v11_stages.py`, `tests/test_v11_added2.py` |
| decision, simulations | `decision.py`, `simulate.py` | `tests/test_v11_decision.py` |
| report, record files | `analysis.py`, `outputs.py`, `report.py` | `tests/test_v11_stages.py` |
