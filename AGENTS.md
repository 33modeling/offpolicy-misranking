# Repository Instructions

- Use `master` for code, experiment runners, tests and current execution guides.
  Do not create or switch to a separate work branch unless the user explicitly
  requests one. Verify changes and publish them to `origin/master`.
- Preserve historical commit pins and frozen runtime snapshots used to reproduce
  existing experiments. Publishing current code on master does not authorize
  changing the code, inputs or results of an in-flight or archived experiment.
- Keep executable experiment code in this repository, not the manuscript repository.
- Keep experiment-code bug reports, fixes, failures and verification in the permanent
  `research-bug-board` ledger published at `77modeling.pages.dev/paper-code-bugs/`.
  Preserve existing incidents and events; append corrections and status changes.
  Include original user reports and old commits. Never equate CPU tests with actual
  remote model performance or completion. Verify retention with
  `scripts/record_paper_bugs.py --through <audited-code-commit> --check` before publication.

- A GPU task that can run longer than 30 minutes must save what it has finished and continue from there after a kill
  (training: `latest.pt`; measurement: rows per chunk; evaluation: rewards per question, `v9/v9lib/eval_resume.py`; scoring and cache
  blocks inside an update, `v9/v9lib/step_resume.py`). Evaluations and these blocks save once an hour
  (`V9_SAVE_SECONDS`) and at a stop signal; nodes live 3 to 9 hours, so plan for 3.
  Each such task needs a test that stops it part-way and compares the resumed result with an uninterrupted one. Nodes are stopped
  at any time; a task without a save point is started over on every node (V9-003: 30 starts, 0 finished, 11 days).
- The status screen must show a number that moves whenever work is done, and must name a task that is started again
  without finishing (`never finishes`, V9-004). A new stage or task kind is not finished until both hold for it.

# Operator Guide: V9 Experiment (current generation)

For an agent that watches `sh v9/run.sh status` in this checkout and acts on it. Read this section instead of the code. Older generations: V8 is
`v8/experiments/` + `scripts/run_v8_nodes.sh` (`docs/V8_MULTINODE_H100.md`), V7 and earlier are `v7/`, `scripts/run_srgc*.sh` and
`docs/CURRENT_EXPERIMENTS.md`; do not operate them from this guide.

## 1. What the experiment is

- **Training.** A language model with a LoRA adapter (small trainable add-on weights) is trained by GRPO (the repo's reinforcement-learning trainer,
  `srgc_rebuttal/`) with a verifier reward (a checker marks each response right or wrong). Every run trains to update 275, starting from a shared
  25-update prefix checkpoint per seed.
- **What is compared: the prompt selector**, i.e. which candidate prompts each update trains on. Four arms:
  - **Alignment** (also "On", `on_continued`): on-policy gradient-alignment selector.
  - **SR** (`sr_early`, `bank_sr_t025`): ranks prompts by success rates (SR) cached from the initial model.
  - **Staged** (`fixed_sr_t<tau>`, `bank_sr_t<tau>`): Alignment until switch update tau0, then SR.
  - **Random** (`uniform_early`): 4 of 40 fresh candidates chosen uniformly every update.
- **Question.** Is Staged at least as good as the single selectors at update 275 and at equal GPU budget, and does that hold on other models, tasks,
  fresh seeds, a longer horizon and a different learning rate?
- **tau0** is chosen once by the `freeze-tau` step from the V8 OLMo MATH results of seeds 5-9 (earliest switch time within 0.5 pp of the best mean)
  and written once to `$WORK/v9/frozen/tau.json`. No stage re-tunes it.
- **Cohorts** (model x dataset): `olmo_math`, `olmo_mbpp` (OLMo-3 7B, `allenai/Olmo-3-1025-7B`), `qwen_math`, `qwen_mbpp` (`Qwen/Qwen3.5-9B`),
  `llama_math`, `llama_mbpp` (`meta-llama/Llama-3.1-8B-Instruct`). Datasets: MATH (math problems) and MBPP (coding problems).
- **Seeds.** 5-9 are the main seeds; 10-14 are fresh test seeds (X4, X23); X17 uses 6-9.
- **Stages**, in the worker's priority order (each stage is a set of tasks: train, evaluate or measure): `x1` Staged vs SR vs Alignment (+Random) at
  275 on all six cohorts · `x2` equal GPU budget · `x5` drift and reliability measurements (no training) · `x3` horizon 400 · `x4` fresh seeds 10-14
  on OLMo MATH · `x8` hold arms (refresh-frequency control) · `x9` online SR baseline · `x10` budget sensitivity of the tau rule · `x11`
  dynamic-sampling baseline · `x12` public benchmarks (`v9/bench_data/`) · `x13` Random then SR · `x14` SR then Alignment · `x15` 16 prompts per
  update · `x16` Staged with the SR cache rebuilt at the switch · `x17` drift measurement · `x21` Random-hold then SR · `x19` held-out reward curves
  every 25 updates · `x20` update-275 states re-scored with 32 responses · `x23` fresh seeds 10-14 on OLMo MBPP, Qwen MBPP, Qwen MATH · `x24` learning
  rate 3e-5 and 3e-6 instead of 1e-5 on OLMo MATH · `x25` MATH benchmark outside the training pool · `x26` equal compute with Staged continued to B and
  with the cache cost inside B · `x27` phase controls from the initial model · `x28` DAPO with reused rollouts and MoPPS. Design of x23-x24:
  `docs/SWITCH_V9_X23_X24_DESIGN.md`; of x25-x28: `v9/DESIGN-REVISION-2026-12-16.md` (audit: `v9/AUDIT-2026-12-16.md`). Per-stage detail: `v9/README.md`.
- **Result.** The final evaluation of a run is the held-out reward at update 275 (300 questions x 8 responses), a fraction in [0,1]. `collect` turns
  the evaluation files into tables under `$WORK/v9/paper/` (`results.json`, `*.tex`, `*.csv`, `*.dat`): arm means and paired differences in percentage
  points (pp). A table cell is a number only when every seed it needs is measured; otherwise it is `\pending{...}`. That folder is the result; a
  status count is not a result.

## 2. Commands

Run from the repository root. `$WORK` is `$OM_WORK`, else `${GROUP_VOLUME:-/group-volume}/<user>/offpolicy-misranking` (the default user is written in
`v9/run.sh`). V9 writes only below `$WORK/v9`; `$WORK/v8` is only read.

| Command | What it does |
|---|---|
| `sh v9/run.sh` | The worker. Same line on every 4xH100 node, no arguments. Takes one ready task at a time (4 GPUs), in stage order; after each task it starts again from the first stage. Stays in the foreground and prints its log. Exits when nothing can start any more (then runs `collect` and prints the status). Exit code 0 = fine, 1 = some task or stage failed in this run, 75 = stopped by a signal (resumable). |
| `sh v9/run.sh status` | The status screen (section 3). CPU only, starts nothing. `--full` adds every detail section; `--watch [SECONDS]` redraws (default 3 s) until Ctrl-C. |
| `sh v9/run.sh collect` | Rewrites the result files in `$WORK/v9/paper/` from what is measured so far. CPU only. |
| `sh v9/export_text.sh` | Runs `collect`, then writes one text file with the status screen and every `paper/` file: `$WORK/v9-export/v9-results-<node>-<time>.txt` (+ `.sha256`). |
| `sh v9/export.sh` | Runs `collect` and `status`, then packs every V9 file up to 50 MB (no checkpoints or weights) into `$WORK/v9-export/v9-export-<node>-<time>.tar.gz`. |
| `sh v9/run.sh retry-failed` | Sets the failure count of every failed task back to 0 (history kept). Only after the cause is fixed; see section 5. |

`sh v9/run.sh <stage>` (`freeze-tau`, `x1` ... `x28`, `collect`) runs one stage only; the operator normally does not need it. `sh v9/run.sh --help`
lists the words.

## 3. The status screen

Default screen (numbers and task names below are an illustration; the layout is fixed):

```
offpolicy-misranking V9 status · code 380e2f0 · 2026-12-15 14:02 KST
counts: one = one experiment run

 needs attention (3 tasks)
   OLMo MBPP s7.sr.train · - · STOPPED · RuntimeError: <last error line>
   Qwen MATH s11.on.train · - · restarts by itself · exit code 139: a GPU process crashed with SIGSEGV; ...
   OLMo MATH s6.on.train · n07 · hung · no output > 30 min (a free node takes it again)

 nodes 24 working · 1 idle (n31) · 1 silent >30 min (n07)
   n01   1 task running: X23 (Qwen MBPP s10.on.train)
   ...
   +4 more nodes (status --full)

 experiments                       done/total   running    left  failed   finish (KST)
 finished (18 stages)               1352/1352         0       0       0   done
 X23 fresh seeds 10-14 (OLMo MBP…       0/200        20     200       2   12-16 01:10–03:40
 X24 learning-rate intervention …       0/112         4     112       0   unknown
 total                              1352/1664        24     312       2   unknown

┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 2   WAITING 286
┃ finish unknown (no measured run yet for X24) · 24 nodes, 96 GPUs working
```

Read it from the bottom; the last two lines (the box) are the summary.

- **Title**: repo, the git commit of this checkout, time in KST (Korea time). `--full` adds the `$WORK/v9` path.
- **counts**: one count = one task of stages x1-x28 (one training, evaluation or measurement run).
- **Box line 1.** `LEFT` = total - DONE. `RUNNING` = tasks a live worker holds now. `DONE` = finished. `FAILED` = tasks that failed at least once and
  are not finished: both those that restart by themselves and those that are stopped. `WAITING` = LEFT - RUNNING - FAILED: can start now, or blocked
  on an earlier step or on a V8 result. Always LEFT = RUNNING + FAILED + WAITING.
- **Box line 2** is one of: `finish <from>–<to> KST (in N h) · N nodes, M GPUs working` (estimate from the wall time of finished tasks; earlier end =
  all working nodes, later end = one node) · `finish unknown (no measured run yet ...)` (no finished task to estimate from; not an error) · `no node
  is working · start: sh v9/run.sh on every 4xH100 node` · `no task found (queue empty or not readable here) ...` · `ALL DONE N of N · last task
  finished ... · results: sh v9/run.sh collect`.
- **Stage table**: one row per stage with the same counts; finished stages are folded into `finished (N stages)`; a row with failures is red. A row
  `other code version (git pull)` counts live workers that run a task this checkout does not plan (that node runs a different commit).
- **nodes line**: `working` = hosts running a task; `idle` = hosts with a live worker and no task (choosing or waiting; the reason is in `--full`);
  `silent >30 min` = hosts whose task wrote no log output for 30 minutes. One line per working node follows (at most 20).
- **needs attention** appears only when something is wrong. Line: `<cohort> <key> · <node or -> · <kind> · <error>`; equal errors are grouped as `N
  tasks <kind> · <error> · <nodes>`. Key: `s5.on.train` = seed 5, arm, step. Kinds:
  - `restarts by itself`: failed once (the next free node retries it from its checkpoint) or failed twice (workers restart it when no other V9 work is
    left, at most 3 automatic restarts per task).
  - `STOPPED`: failed twice and the 3 automatic restarts are used up. Nothing restarts it. Needs the human.
  - `hung`: a running record with no output for more than 30 minutes; a free node takes the task again and resumes from `latest.pt`. Records silent
    for more than 3 hours are dropped from the screen (node gone); the task is then plain WAITING.
  - `never finishes`: an unfinished task that workers started 3 times or more (`$WORK/v9/.state/starts/<task id>.jsonl`, counted since
    2026-12-16): nodes stop before the task ends. A training continues from its last saved update and an evaluation from its saved questions
    (`<cohort>/evaluations/partial/`), so the task still advances; report the task, its count and the nodes.
  - `continues` (attention): an evaluation started 3 times or more that has saved questions, with their number (`120 of 300 (40%)`). Saved
    about once an hour. Normal while the number grows between two checks hours apart; the same number after two node changes is a finding.
  - A line starting with `✗` is a real problem: `planning error` (a stage could not be planned), `screen counts disagree` or `summary does not add up`
    (the screen contradicts itself). Do not trust the counts; report it.
- **`--full` words**: per cohort `done N of M`, `running`, `can start` (ready), `restart by themselves`, `waiting` (blocked, with the reason, e.g.
  `waiting for V8 eval-final`, `tau is not frozen yet`), `STOPPED`. Grid cells: `✓` done, `187▶` running at update 187, `36%▶` evaluation progress,
  `ready`, `wait`, `retry`, `FAIL` (stopped), `-` no such task. `this node (<host>): ... · GPU 98% 97% 0% 0%` is this node's task and GPU utilisation.
  `tau · NOT FROZEN` means x1-x4 and the result files wait for `freeze-tau`, which the first worker does itself.

## 4. Where things are (`$WORK/v9/`)

| Path | Content |
|---|---|
| `logs/worker-<host>-<time>-<pid>.log` | One log per worker start: its `[v9]` lines and the full output of every task it ran. A task starts at `[v9] <time> <host> stage=<s> cohort=<c> task=<task id>` and a failure is `[v9] <stage>: task <task id> FAILED rc=<n> ...`. |
| `.state/workers/<host>-<pid>.json` | Heartbeat of a live worker, rewritten every minute (state `working` / `waiting` / `choosing`, what it does, its log path). Older than 5 minutes = not live. |
| `.state/running/<task id>.json` | Which host and pid run the task, and the log path. |
| `.state/failures/<task id>.json` | Failure count, every error with time and host, automatic restarts granted. |
| `.state/stage-failures.jsonl` | Errors of a whole stage (planning, freeze-tau, collect). |
| `.state/done-times/`, `.state/progress/<task id>/` | Wall time of finished tasks; crash dumps `native-fault-rank-*.log`. |
| `<cohort>/leases/<task id>.lock`, `<cohort>/matrix/<stage>/<task id>.json` | Lease (file lock) and task definition. |
| `<cohort>/runs/<run id>/`, `<cohort>/evaluations/*.json`, `<cohort>/bench/results/` | Run records and checkpoints, evaluation results, benchmark results. |
| `<cohort>/evaluations/partial/<snapshot>__<spec>/rank<r>of<w>.jsonl` (`bench-<task id>/` for a benchmark) | Finished questions of an evaluation that has not ended: one line per question. Removed by the task when its result is written. |
| `<cohort>/partial-updates/<run id>/rank<r>of<w>.jsonl` | Finished prompts of a long scoring or SR-cache block inside one training update. |
| `.state/starts/<task id>.jsonl` | One line per start of a task (time, host). The source of `never finishes` and `continues`. |
| `frozen/tau.json`, `<cohort>/frozen/*.json`, `<cohort>/locator.json` | Frozen choices (write-once) and the copied V8 locator. |
| `paper/` | Result tables written by `collect`. `$WORK/v9-export/` holds the export files. |

Safe to read: every text file above (`.json`, `.jsonl`, `.log`, `.tex`, `.csv`, `.dat`, `.txt`). Do not open checkpoints or weights (`*.pt`,
`*.safetensors`, `*.bin`, `*.pth`, `*.ckpt`). Write nothing below `$WORK` by hand.

## 5. What you may do, and what you must never do

You may, without asking:
- Run `sh v9/run.sh status` (also with `--full`) and read the files of section 4. Do not use `--watch` yourself: it redraws until Ctrl-C and never
  returns, so your session would hang.
- Run `sh v9/run.sh collect` or `sh v9/export_text.sh` when a report with numbers is wanted.
- Start the worker `sh v9/run.sh` on the node you are on, only when all three hold: the status shows no live worker on this host, the screen shows
  tasks that are not finished, and no process is on this node's GPUs (`nvidia-smi` shows none). The worker puts its task on GPUs 0-3 of the node.
  The worker stays in the foreground for hours or days and holds the shell it was started in: start it only in a terminal the human gave you for
  that (for example a tmux window), never in the shell you need for your next command. Starting it is safe to repeat:
  finished tasks are skipped, a task is leased so two nodes never run it together, and a stopped task continues from
  what it saved (section 8.1).

The restartable cases (the worker handles all of them; your part is only to make sure a worker is running):
1. A worker or node stopped by SIGTERM, SIGINT or SIGHUP (pod shutdown, Ctrl-C): no failure is counted; the next `sh v9/run.sh` resumes the task from
   its last saved update (training), from the prompts it had finished inside a long update (scoring and SR-cache
   blocks) or from the questions it had finished (evaluation, benchmark). Section 8.1 lists what is saved and where.
2. A task failed once (`restarts by itself`): the next free worker retries it.
3. A task failed twice (`restarts by itself`): a worker restarts it when nothing else is ready or running anywhere, at most 3 times per task.
4. `hung` / `silent`: a free worker takes the task again.

Never:
- Run `sh v9/run.sh retry-failed` on your own. It is for `STOPPED` tasks after a human fixed the cause.
- Delete, move, rename or edit anything below `$WORK` (runs, checkpoints, evaluations, `.state/`, leases, `frozen/`, `locator.json`, `paper/`), or
  anything below `$WORK/v8`. Never create or edit a state, failure, done-time or evaluation file to make a task look done, failed or retried.
- Change seeds, tau, budgets, thresholds, learning rates, cohort configs (`v8/experiments/configs/`), or the code in `v9/`, `v8/`, `srgc_rebuttal/`,
  `scripts/` to change an outcome or to get past an error. No commits, no branch switches, no `git pull` unless the human asked.
- Kill a worker or a GPU process, or start anything on GPUs that another process holds.
- Set `V9_AUTO_RETRIES`, `V9_WAIT_SECONDS`, `V9_ALLOW_FAKE`, `V9_ROOT` or `V8_ROOT` to get a different behaviour.
- State a number (reward, count, time, error) that you did not read from the status screen or a file in this session. Do not estimate, round up to
  "done", or fill a `\pending` cell.
- Act on a failure that is not one of the four restartable cases. Stop and report it.

## 6. When the status shows X, do Y

| Status shows | Do |
|---|---|
| `finish ... · N nodes, M GPUs working`, no `needs attention` | Nothing. Report the counts if asked. |
| `finish unknown (no measured run yet ...)` | Nothing; no task of that stage has finished yet. |
| `restarts by itself` | Nothing while workers are live. Note the task and error for the report. |
| `never finishes` | Nothing to restart; the task continues from what it saved. Report it: the nodes live shorter than the task takes. |
| `continues` with a growing number of saved questions | Nothing; nodes stop before the task ends and each start goes on. |
| `hung` or `silent >30 min` on another node | Nothing; a free worker takes it. Report the node name. |
| `hung` on this node and no worker process of this host is live | Check section 5, then start `sh v9/run.sh` here. |
| `no node is working` and LEFT > 0 | Check section 5, then start `sh v9/run.sh` on this node. Report that other nodes have no worker. |
| `STOPPED` | Do not retry. Report the task, the error and the log path. The human fixes the cause and runs `retry-failed`. |
| `✗` line (`planning error`, `screen counts disagree`, `summary does not add up`) | Report the exact line. Change nothing. |
| Row `other code version (git pull)` | Report which nodes; they run a different commit than this checkout. |
| WAITING stays and `--full` says `waiting for V8 ...` | Nothing in V9 can start those; the V8 queue produces them. Report the reason text. |
| `--full` says `Llama runtime not runnable: ...` or `V8 locator seed ... changed ...` | Report the exact text. Do not move or edit files. |
| `tau · NOT FROZEN` | Nothing if a worker is live (it freezes tau first). If `cannot be frozen yet: <reason>`, report the reason. |
| `no task found (queue empty or not readable here)` | `$WORK` is not visible from this node or the path is wrong. Report; start nothing. |
| `ALL DONE` | Run `sh v9/export_text.sh` and report the file path it prints. |
| The worker you started exits with code 1 | Read its last `[v9]` lines (`failures this run: [...]`) and report them. |

## 7. Report to the human

Keep it short and copy, do not paraphrase numbers:
1. Time (KST), the `code` commit from the title, and the two box lines exactly as printed.
2. Stage table rows that have `running` or `failed` above 0.
3. Every `needs attention` line as printed. For each `STOPPED` or `✗` item add the last error (the last entry of `errors` in `.state/failures/<task
   id>.json`, or the `FAILED rc=` line and the error lines above it in the worker log) and the full log path.
4. The nodes line (working / idle / silent host names).
5. What you did: each command, on which node, when, and what it printed first. If you did nothing, say so.
6. What you did not do and why (for example "STOPPED task left for you").

## 8. Watching over hours (a monitor that checks again and again)

Live workers and `RUNNING > 0` do not mean the run advances. On 12-16 seven workers ran for 21 hours and finished
nothing while the monitor reported "normal": a 4.2-hour evaluation had no save point and every node stopped before
it ended, so it was started 30 times (bug board V9-003, V9-004, V9-005). Since commit `e717cb9` (2026-12-17) every
long task saves what it finished and the next start continues (8.1). The rules of 8.2 to 8.5 stay in force: they are
how the next case of this kind is caught on the first day.

### 8.1 What continues after a node stops

| Task | What is saved, and when | Where (below `$WORK/v9/<cohort>/`) | Lost at a stop |
|---|---|---|---|
| training | the state after every update | `runs/<run id>/latest.pt` | the update that was running |
| long block inside one update: SR-cache rebuild (X16, Qwen about 4.5 h), On selection scoring (Qwen about 1.4 h) | every finished prompt, about once an hour and at once on SIGTERM/SIGINT | `partial-updates/<run id>/rank<r>of<w>.jsonl` | nothing on a stop signal; up to one hour on a hard kill |
| evaluation (the final evaluation of every run, X19 curves, X20 re-scoring) and benchmark (X12, X25) | every finished question, same rhythm | `evaluations/partial/<snapshot>__<spec>/`, `evaluations/partial/bench-<task id>/` | the same |
| measurement (X5, X17) | every finished chunk of 40 candidates | `rows.jsonl` of the task | the chunk that was running |

How it looks in the worker log (`$WORK/v9/logs/worker-<host>-*.log`):
- a start that continues: `V9 evaluation resumes: rank R reuses N of M finished question(s) from <path>` or
  `V9 update resumes: rank R reuses N of M finished prompt(s) of this <kind> block from <path>`;
- while it runs: `question N of M (rank 0; evaluation, saved about once an hour)` and
  `<kind> block: N / M on rank 0 (saved about once an hour)`.

The save is hourly, so the number of saved questions in a `continues` line can stand still for up to an hour while
the task works. The `question N of M` text in `--full` and in the log moves in between. A block of fewer than
12 prompts and the training step itself are not saved in parts; they are short.

### 8.2 Before the first check

1. `git merge-base --is-ancestor e717cb9 HEAD; echo $?` in the checkout prints `0` when this code has the
   continue-after-stop change. Any other number: report "this checkout is older than e717cb9"; do not pull.
2. A stage-table row `other code version (git pull)` names nodes on another commit. A node on code older than
   `e717cb9` starts every long evaluation and block from its first question again. Report those nodes at once; the
   human updates them (`git pull` and a worker restart are not yours to do).

### 8.3 At every check

Check every 30 to 60 minutes. Use `sh v9/run.sh status` and `status --full`; never `--watch` (it does not return).
Read logs with `tail -n 50` or `grep`, never whole.

1. Write down the time, the box numbers (DONE, RUNNING, FAILED, WAITING) and every `never finishes` and `continues`
   line with its start count and saved questions. Compare them with the previous check.
2. Read `needs attention` every time and copy every line, also when nothing failed.
3. DONE did not rise for 2 hours while RUNNING > 0: run `sh v9/run.sh status --full`, read the progress text of
   the running tasks (`update N of M`, `question N of M`) and the last 50 lines of one running node's worker log.
   Rising progress text: verdict `slow`, say how far. The same task after `stage=... task=<same id>` again:
   verdict `restarting`, with the task id and the count.
4. A `continues` line is normal only while its saved questions grow. The same saved number at two checks 2 hours
   or more apart, or after the start count rose by 2: the task does not keep its work. Report it as a finding with
   the task, both numbers, and whether the log has a `V9 evaluation resumes` line for it.
5. A `never finishes` line on a training is normal when its `update N` rises between checks (nodes are short-lived).
   The same update after two more starts: finding.
6. A report says what changed since the previous check, not only what the screen shows now.

### 8.4 The verdict of a check: one word, with its evidence

| Verdict | Evidence you must have read in this session |
|---|---|
| `advancing` | DONE (or the saved questions of every restarted task) is higher than at the previous check |
| `slow` | DONE is the same for 2 hours or more, and the progress text of a running task rose; say from what to what |
| `restarting` | the same task id started again since the previous check; say how often and whether its saved amount rose |
| `stopped` | no node is working, or everything left is STOPPED or waits for a STOPPED task |
| `not checked` | you could not read the screen, the log or the file; say which |

Never write "normal", "fine" or "no problem" without the numbers of two checks next to it. One screen alone proves
nothing: the 12-16 screen looked the same at every check.

### 8.5 What a check report looks like

```
check <n> · <time KST> · code <commit> · previous check <time KST>
box now:      <first box line as printed>
box before:   DONE <n> RUNNING <n> FAILED <n>
verdict:      <one word of 8.4> · <the evidence, with numbers>
attention:    <every line as printed, or "none">
restarts:     <task id · starts since the previous check · saved before -> now, or "none">
nodes:        <working / idle / silent names; nodes on another code version>
done by me:   <command, node, time; or "nothing">
for you:      <what needs a human, one line each; or "nothing">
```

Keep your own table of checks (time and box numbers) in your notes or in the reports themselves, never in a file
below the work directory.

## 9. Results report (you run it and send the numbers)

The human does not log in to read results. Producing the result files and sending their content is your task.

When:
- whenever the human asks for results or numbers;
- at a check where a stage moved into `finished (N stages)` since your last results report, at most once every
  6 hours;
- at `ALL DONE`, once.

How (CPU only, a few minutes, starts nothing on GPUs, safe to repeat; never two at the same time):
1. `sh v9/export_text.sh`. It runs `collect` (rewrites `$WORK/v9/paper/`: `results.json`, `*.tex`, `*.csv`, `*.dat`)
   and writes one text file `$WORK/v9-export/v9-results-<node>-<time>.txt` with the status screen and every
   `paper/` file, plus its `.sha256`. Copy the path it prints.
2. List what the file holds: `grep -n "^===== " <file>` (first lines: host, time, code and `collect_exit`; then
   `COLLECT LOG`, `STATUS`, one `FILE paper/<name>` part per result file, `END`). `collect_exit` other than 0 means
   the tables are those of the previous collect: say so and copy the collect log part. Read the parts you send with
   `sed -n '<from>,<to>p' <file>`; do not print the whole file.
3. Send, in this order: the file path and its sha256 line; the two box lines of the status part; for every finished
   stage the arm means and the paired differences in percentage points as the tables print them; the list of cells
   still printed as `\pending{...}`, by table.

Rules for the results you send:
- Copy numbers, test lines and verdict words exactly as the file prints them, with the file path next to them. Never
  compute a mean, a difference or a percentage yourself, and never round.
- A value the file prints as missing stays missing: write the word it prints (`\\pending{...}`). Do not fill it from the
  status screen, from an older report or from a log.
- Do not judge the outcome ("the method works", "the hypothesis failed"). The file states each registered test and
  its verdict; you pass them on.
- Lines the file marks `recorded`, `unadjusted`, `exploratory` or `no test` have no verdict. Send them under that
  word, after the hypothesis lines, and never write `supported` or `not supported` next to them.
- Say which runs the numbers cover: copy the done/total counts from the title or status part of the same file. A
  table from a half-finished stage is labelled as such.
- If the command fails or the file lacks the results part, copy the error lines and the command's last 20 lines.
  Do not rerun it more than once, and change nothing to make it pass.

What a results report looks like:

```
results <time KST> · code <commit> · file <path> · sha256 <first 12 characters>
covers:   <first box line as printed>
<stage>:  <table rows as printed, one per arm or comparison>
...
pending:  <table: cells still pending, or "none">
errors:   <lines of a failed collect or export, or "none">
```

<!-- repo-navigation:begin -->
## 에이전트 작업 가이드 · offpolicy-misranking

Off-policy Misranking RLVR Experiments.

- 위의 프로젝트별 규칙을 먼저 따른다. 아래 내용은 코드 탐색과 변경 검증을 위한 보충 지침이다.
- 작업 전 읽을 문서 · `README.md`, `docs/ARCHITECTURE.md`, `docs/CODE_MAP_2026-09-17.md`, `docs/SWITCH_V9_X23_X24_DESIGN.md`.

### 변경 지점 찾기

- 환경·빌드 설정 · `requirements.txt`, `srgc_rebuttal/requirements.txt`, `configs/srgc_qwen35/requirements.txt`. 버전과 작업 디렉터리를 확인하고 기존 잠금 파일을 유지한다.
- `v9/run.sh`
- 명령 진입 — `srgc_research/cli.py` · `run_queue`, `main`, `dependencies`, `launch_current` · `argparse`, `torch`, `json.dump`
- 진입 후보 — `research-bug-board/app.js` · `render`, `renderChanges`, `status`, `day` · `localStorage`, `fetch`, `URL.createObjectURL`
- 데이터 — `src/data.py` · `_load_rows_first`, `_run_untrusted_python`, `_parse_math_expression`, `_load_rows_any` · `subprocess`, `json.dump`, `read_text`
- `src/model_matrix.py` · `_check_snapshot`, `_load_config`, `_load_specs`, `_require_runtime` · `argparse`, `json.dump`, `write_text`
- 평가 — `src/benchmark_eval.py` · `fetch`, `load_set`, `evaluate`, `main` · `fetch`, `argparse`, `json.dump`
- 핵심 로직 — `src/score_artifacts.py` · `ScoreArtifactError`, `_load_object`, `_score_map`, `ScoreArtifacts` · `read_text`
- `src/fresh_validation.py` · `validation_layout` · `json.dump`, `write_text`, `read_text`

### 함께 추적할 참조

- `srgc_research/cli.py`에서 참조하는 경로 · `srgc_research/rank.py`, `srgc_research/launch.py`, `srgc_rebuttal/runtime.py`, `srgc_research/design.py`.
- `research-bug-board/app.js`에서 참조하는 경로 · `research-bug-board/analysis.mjs`, `research-bug-board/data.json`, `research-bug-board/commits.json`, `research-bug-board/model-analysis.json`.
- `src/data.py`에서 참조하는 경로 · `src/code_sandbox.py`.
- `src/benchmark_eval.py`에서 참조하는 경로 · `src/evidence_downstream.py`, `src/rollout.py`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `v8/experiments/switching/runner.py`, `v8/experiments/tests/test_budget_extension_runner.py`, `v9/export.sh`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

### 작업 순서와 회귀 기준

- `srgc_research/cli.py`의 `main` 본문에서 `run_queue`, `status`, `prepare_datasets` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `research-bug-board/app.js` · `render` 정의 부근의 `writeUrl`, `openHash` 호출을 대조한다. 입력 가공과 결과 반영 중 어느 단계에서 값이 달라지는지 나눠 본다.
- `src/data.py`의 `load_prompts` 본문에서 `_split`, `_require_online`, `_candidate_roots`, `_load_rows_first` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `research-bug-board/app.js` · `click`, `input`, `change`, `hashchange` 이벤트 등록 지점을 찾는다. 동일 동작에서 핸들러가 두 번 불리거나 화면 전환 후 남는지 확인한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `research-bug-board/app.js` · 빈 저장소와 이전 버전 데이터로 각각 시작한다. 읽기 실패가 정상 데이터 덮어쓰기로 이어지지 않는지 확인한다.
- `research-bug-board/app.js` · 느린 응답, 실패 응답, 이전 요청이 나중에 도착한 경우를 대역으로 확인한다. 외부 연결 없이 재현 가능하게 한다.
- `srgc_research/cli.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.

### 검증과 인계

- `tests/test_benchmark_eval.py`에서 `src/benchmark_eval.py` 참조를 확인한다. 검토할 사례 · `test_conversions_extract_gold_answers`, `test_bindings_results_and_status`.
- `tests/test_v8_status_model.py` 검토할 사례 · `test_random_queues_keep_every_invariant`, `test_every_view_prints_the_same_numbers`.
- 빠른 구문 검사 · `python3 -m py_compile srgc_research/cli.py`, `python3 -m py_compile src/data.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 검사 후보 · `src/validate_v4_27b.py` — `validate_run`, `validate_matrix`.
- 검사 후보 · `scripts/check_data.sh`.
- 검사 후보 · `tests/fake_trainer.py` — `parse`, `main`.
- 검사 후보 · `tests/test_v8_export.py` — `run`, `make_checkout`.
- 좁은 범위로 재현할 때는 테스트의 사전 조건과 외부 의존성을 먼저 읽고 `python3 -m pytest -q tests/test_model_matrix.py` 중 해당하는 명령을 선택한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
