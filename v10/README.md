# switch-v10: a sequential rule for when to stop paying for Alignment

Alignment scores 40 candidates with fresh responses every 25 updates and trains on the best 4. Cached ranks the
same candidates by success rates measured once with the initial model and costs nothing afterwards. `seq` starts
with Alignment and decides at every scoring pass, from values that pass already computed, whether to hand over to
Cached for good.

## Commands (unchanged)

    bash scripts/run.sh                 # every node: the V9 queue with the V10 stages e1 e2 e3 e5 e4 after x1
    bash scripts/run.sh status          # same screen; five more stage rows (E1 .. E4)
    bash scripts/run.sh report          # one text file; its section FILE paper/v10_report.txt is V10
    bash scripts/run.sh retry-failed

`bash scripts/run.sh e2` (or e1, e3, e5, e4) runs one V10 stage. Runs are written under `$V9_ROOT/<cohort>/` next
to the V9 runs they are compared with. Nothing in `srgc_rebuttal/` is changed.

## The statistic

At a check (updates 25, 50, ..., 250) the pass scores n = 40 candidates with R = 8 responses each, and the validation
prompts with 8 responses each. Two fixed splits:

- candidate halves h in {A, B}: responses 0-3 and 4-7. The scorer forms leave-one-out groups of 4 by response index
  (`loo_advantages(rewards, 4)`, `Config.candidate_group_size`), so these are its two groups and an advantage in one
  half uses no reward of the other half;
- validation halves w in {1, 2}: the validation prompts at even and at odd positions of the engine's validation list.

`pbar_j^h` is the mean projected gradient of candidate j over the responses of half h, `vbar^w` the mean validation
gradient over the prompts of half w. The vectors Alignment uses are unchanged: `p_j = (pbar_j^A + pbar_j^B) / 2`, and
the validation vector is the mean over all validation prompts. Per (h, w):

    m_j^{h,w} = <vbar^w, pbar_j^h>
    s_j^{h,w} = cosine_scores(pbar_j^h, vbar^w)        # the engine's own ranking score
    mbar_j    = mean of the four m_j^{h,w}
    q_j       = -|p0_j - 1/2|      # Cached's key (p0_j its cached success rate); rank form recorded as q_rank

    D = 1/4 * sum over (h, w) of Cov_j( z(s^{h,w}), m^{h',w'} )  -  Cov_j( z(q), mbar )

h', w' are the other halves; Cov and the standardization z over the n candidates use the divisor n - 1; a term whose
sd is 0 is 0. The first term ranks with one half of a candidate's responses and one half of the validation prompts
and measures with the other halves, so neither the candidate's own response noise nor the noise of the validation
gradient is on both sides. The second term needs no split: q does not depend on the current responses.
D > 0: Alignment's ranking carries more first-order gain than Cached's among the same candidates. D < 0: Cached's.

Simulation in `v10/tests/test_rule.py` (candidates with identical true gradients, noisy response halves, noisy
validation halves, 6,000 checks): mean of the first term 0.024 with standard error 0.027; the same covariance without
any split (rank and measure with the full vectors) 9.33 with standard error 0.02; mean D 0.009 with standard error
0.034. With 10 checks of such null values the rule switches before the end in 46% of runs.

Recorded with every check and not used for the decision: the four `m` and `s` lists, the norms of `vbar^1`, `vbar^2`,
the cosine scores Alignment ranked by, and the earlier forms computed with the whole validation vector
(`a_j^h = <v, p_j^h>` for the half sums): the inner-product form `Cov_j(a^A, a^B) / sd_j(a/2) - Cov_j(z(q), a/2)`
(its null mean is slightly negative, -0.02 in units of the half-score sd, because the divisor grows with the same
covariance), the half-selector form, the cross-fitted top-k contrast (k = 4), `rho_hat = Corr_j(a^A, a^B)`,
`r_c_hat = Corr_j(q, a)`. The online control `budget_v1` applies `D - lambda`. E6 separately replays this adjustment offline.

    lambda = (kappa / I) * ( mean_j(mbar_j) / c_kn + Cov_j(z(q), mbar) )
    kappa  = GPU-seconds of this pass / mean training GPU-seconds per update of the run so far
    I = 25 (check interval), c_kn = 1.694 for k = 4 of n = 40

The original Seq run records the adjustment after each update. The budget control computes it before training. An e1 scoring task loads its state as a fork and holds no update records, so the report
completes the value for the e1 checks: the recorded pass GPU-seconds, `mean_mbar` and Cached term, divided by the
mean training GPU-seconds per update of the run that made the state, up to that state (that run's ledger; for the
update-25 state the update records inside the prefix checkpoint). A check it cannot complete is named in E6.

## The rule

    S_n = D_1 + ... + D_n        V_n = sqrt(D_1^2 + ... + D_n^2)
    switch to Cached at the first check n with S_n < -V_n; otherwise keep Alignment

One check never fires. At n = 2 it fires exactly when both values are negative. For n >= 2 it is the event
"one-sample t of D_1..D_n below -1" (`test_rule.py` checks both). Never switching is allowed. After the switch the
run is what a `bank_sr_t<update>` branch is: Cached every update with the same draws, model and optimizer kept, no
scoring pass (`test_engine_toy.py` compares the two runs update by update and the final weights).

Everything above is in `v10/frozen/rule.json`. The file is read at run time; its SHA-256 is in the method block of
every V10 task and in `manifest.json`, `summary.json` and every check record. The config hash does not cover it, so a
result of another rule file is recognised by that recorded value: it stays on disk under its name, is listed in the
report (`Results of an older rule file`) and in `status --full`, and enters no table or gate; the current rule file gets
its own run id or `e1` folder (suffix `-r<sha256, first 8>`). A node with another rule file refuses the
task. `v10lib/rule.py` implements it with the standard library only.

Arms (same rule file):

| Arm | After the switch |
|---|---|
| `seq` | Cached to the end |
| `seq_refresh` | every 25 updates: mean over the updates since the switch of abs(training-batch success rate - mean cached rate of the batch prompts); above 0.15 the cache is rebuilt once from the current model (pool x 8 responses, the X16 code path, meter phase `cache_refresh`, charged to the run) |
| `seq2` | every 50 updates one scoring pass as a probe (charged); with the probe values since the switch, `S_n > V_n` returns to Alignment and the forward rule starts again from that check |

## Where the half sums come from

The validation halves cost nothing: the scorer already returns one vector per validation prompt, and the engine
averages them per half. The candidate halves are taken inside the scoring pass:

`v10lib/halves.py` wraps the backend class the same way `cluster_child.protected_backend_class` is wrapped by the V9
resume classes. The scorer of `srgc_rebuttal` runs unchanged and returns the same vectors bit for bit. Per prompt:

- no response of half A (or none of half B) has a nonzero advantage: the half is 0 (or the whole vector); nothing is computed;
- otherwise the gradients of the half-A micro-batches are read from the scorer's own `torch.autograd.grad` results and
  summed on the host, then projected during the scorer's projection of each parameter with the same bucket and sign
  draws. No extra backward pass. The first projection of a process is compared with a separate projection; on any
  difference the process projects half A separately from then on;
- a micro-batch that holds responses of both halves costs one extra backward pass for its half-A part. With the
  plans' micro-batch sizes (1 or 2) and leave-one-out groups of 4 this cannot happen; it is counted when it does.

Every check records the split's extra host seconds and extra backward count (`half_split` in `seq_checks.jsonl`).
Measured on this PC only: ToyBackend 0.0015 s of 0.022 s per pass (it recomputes its rollout); the random 4-layer
torch model 0.533 s against 0.517 s per scoring call (+3%), 0 extra backward passes. The cost on the real models is
measured by the runs themselves.

With the V9 step-resume class above it, a prompt that a killed attempt finished is not scored again; its half is
read from `partial-updates/<run>/v10-half-rank<r>of<w>.jsonl`, written before the prompt's vector can be saved.

## Records

`runs/<run_id>/seq_checks.jsonl`, one line per check: update, kind (forward / probe), candidate ids, `m`, `s`
(four lists each), `a_a`, `a_b`, `a`, cosine, `q`, the initial cached rate of each candidate, the 4 Alignment selected, the 4 Cached takes from the
same candidates, D and the secondary values, n, S, V, t, decision, validation-gradient norm, GPU-seconds of the pass,
split cost, rule SHA-256. The same list is in the engine state (`latest.pt` and every snapshot), so a resumed run
continues with the same history; the file is rewritten from the state. `rule.replay` reproduces a run's decisions
from the file. Training-batch rewards are in the run's `updates.jsonl` (every update). Held-out rewards are the
evaluation records: update 275 for every run; for Seq and its two online controls in E2 / E3 and Gemma baselines also every other retained
state (50, 75, ..., 250), queued last (taken only when no other task is ready), because one evaluation costs as much
as several scoring passes. `seq_refresh` and `seq2` are evaluated at update 275 only.

The plain Alignment runs of the Llama and Gemma cohorts (`on_continued`) also write `seq_checks.jsonl`
(decision `record_only`); their task, run id and trajectory are unchanged.

## Stages

| Stage | What | New GPU work |
|---|---|---|
| e1 | one scoring pass per saved state: the Alignment trajectory at 25..250 and the Cached run at 75, 125, 175, 225 (reverse probe), seeds 5-9. OLMo-3 / Qwen3.5: V8 bank runs. Llama: X1 runs (Alignment states only if that run did not record the statistic). Gemma: reverse probe on the e2 Cached baseline. A state that is not there is one status line "skipped so far". | passes only |
| e2 | `seq`, `three_v1`, `budget_v1`, eight cohorts, seeds 5-9. Gemma: also Alignment, Cached, Random | 120 runs + 30 Gemma baselines |
| e3 | `seq`, `three_v1`, `budget_v1`, seeds 10-14, OLMo-3 / Qwen3.5 (prefixes and baselines: X4, X23) | 60 runs |
| e5 | `seq_refresh`, eight cohorts, seeds 5-9 | 40 runs |
| e4 | `seq2`, only in a cohort whose reverse probe fires the mirrored rule in some seed; otherwise status shows "not needed" and why | gated |

Baselines for OLMo-3, Qwen3.5 and Llama are the X1 items of the same queue. The earlier Gemma results were made by
`srgc_rebuttal.run_experiment` (base engine, its own evaluation and cost files); they have no V8 run records,
evaluation identity or retained states, so e2 trains the three Gemma baselines under the same runner from the same
prefixes. Fixed switch and SR-GC do not exist for Gemma and are not added.

The report section also replays rule controls offline (fixed times, the V8 SR-GC and plateau rows, two negative in
a row, one-shot sign, t thresholds 0.5 / 1.5 / 2) on the recorded SR-GC contrast and on D of e1, against the
existing branches.

## Online comparison protocol (2027-01-02)

The two versioned controls add 80 E2 and 40 E3 training jobs if none have run.
They inherit the frozen measurement, start from the same prefix as Seq and have
separate run IDs. Existing Seq checkpoints and the frozen rule file stay intact.
The controls test whether using magnitudes or charging for ranking improves
held-out accuracy over waiting for three negative signs.

* `three_v1` requires three successive strictly negative D values. Zero breaks a streak.
* `budget_v1` uses the same stopping inequality on D minus lambda. Use the current
  scoring time and mean time per completed training update since the fork, using
  the prefix history for the first decision. Rank zero supplies the timing adjustment.
  The state saves adjusted history. New timings after a restart may differ.
* E1 pairs D and measured d by update. Only complete trajectories count toward
  agreement of stopping times. Both methods continuing through 250 counts as agreement.
* E2 and E3 compare at update 275 and under a common GPU-time cap. For each seed
  take the least continuation cost through 275 across the three rules, Alignment
  and Cached. For each run use the latest 25-update boundary from 50 to 275
  under that cap. Report actual spend and update, with no interpolation. This is a
  separate comparison from the fixed replay budgets. The final split is required.
  Missing measurements leave the affected comparison open. Training rewards never
  substitute for evaluation. E3 and E2 Llama/Gemma are confirmation cohorts.

The existing report writes `paper/v10_report.json` (online audit, run IDs,
per-seed scores and differences), `paper/v10_report.txt` and `paper/v10_checks.csv`.
Per-run sources are `runs/<run_id>/seq_checks.jsonl`, training logs, ledger
and retained checkpoints every 25 updates. No H100 results were collected
when these controls were added.

## What the cohorts need on the cluster

- OLMo-3, Qwen3.5 seeds 5-9: `$V8_ROOT/<cohort>/locator.json` (prefix, plan, input bundle per seed), as X1.
  e1 additionally reads the V8 trajectory and `bank_sr_t025` snapshots.
- OLMo-3, Qwen3.5 seeds 10-14: the `test` role prefixes that X4 / X23 train (e3 offers the same prefix task).
- Llama: the original seed 5-9 runs under the Llama root (`v9lib/llama.py`).
- Gemma: plan `$WORK/srgc-rebuttal/<extension>/experiments/gemma4-12b-it-{math,mbpp}.json`, per seed
  `prefix.pt`, `prefix-ready.json`, `run.json` whose implementation hash equals this checkout's
  `srgc_rebuttal` + Gemma adapter digest, the input bundles, the local model snapshot, and the pinned package
  overlay (installed once under a lease by the first Gemma task). Interpreter: `GEMMA_PYTHON`, else `LLAMA_PYTHON`.
  A missing piece is one status line naming it. The Gemma child (`v10lib/gemma_child.py`) is the Llama child with
  the Gemma adapter and has not been run: there are no Gemma weights on the PC. An inherited
  `PYTORCH_CUDA_ALLOC_CONF` keeps its options and gets `expandable_segments:True` (`tests/test_gemma_entry.py`).

## Tests

    python -m pytest v10/tests          # rule, toy engine, real scorer on a random 4-layer model, planners, report
    TORCH_PY=<cpu python> sh v9/fake/e2e_cpu.sh <dir>     # the real commands on a fake work tree

CPU results are software checks, never measurements.
