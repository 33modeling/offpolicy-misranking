# 사용자가 이렇게 말하면 바로 이렇게 한다

이 표에 있는 요청은 되묻지 말고 아래 명령을 바로 실행한다. 아래쪽 영어 안내와 다르면 이 부분이 우선한다. 명령은 저장소 맨 위 폴더에서 실행한다.

| 사용자의 말 | 할 일 |
|---|---|
| "report txt 줘", "report 뽑아", "결과 줘", "보고서 저장해" | 아래 **report 순서** 1~5 |
| "진행률", "몇 개 했어", "현황", "status" | `git pull --ff-only` → `bash scripts/run.sh status` → 아래 **진행률 쓰는 법** |

**report 순서**

1. `git pull --ff-only`
2. `bash scripts/run.sh report` (몇 분 걸린다. 명령 제한 시간은 10분 이상으로 둔다. 파일은 명령이 알아서 새로 저장한다.)
3. 출력에서 `-short.txt`로 끝나는 경로를 찾는다. 이것이 사용자가 달라는 report txt다. 저장 위치: `$WORK/v9-export/v9-results-<노드>-<시각>-short.txt`
4. `grep '┃' <그 경로>`로 진행률 줄을 읽는다.
5. 아래 모양 그대로 답한다. 파일 내용은 옮겨 적거나 요약하지 않는다.

```
진행률: 완료/전체 (퍼센트) · 실행 중 N · 실패 N
report: <-short.txt 전체 경로>
```

**진행률 쓰는 법**: `┃`로 시작하는 줄을 읽는다(status는 화면 맨 아래, report는 위 4번). `LEFT 97 of 100   RUNNING 2   DONE 3   FAILED 0`이면 전체는 `of` 뒤의 100, 완료는 `DONE` 뒤의 3이므로 `진행률: 3/100 (3%) · 실행 중 2 · 실패 0`이라고 쓴다. `ALL DONE 100 of 100`이면 `100/100 (100%)`이다. 이 줄이 없으면 숫자를 지어내지 말고 없다고 쓴다.

**`git pull`**: 위 요청을 받을 때마다 먼저 하고, 오래 지켜보는 동안에는 한 시간에 한 번 한다. 실패하면 오류 한 줄을 알리고 지금 있는 코드로 다음 단계를 계속한다. `git reset`, `git stash`, `git checkout`으로 억지로 맞추지 않는다.

**클러스터 노드가 아닌 곳**(`/group-volume`이 없음)에서는 새 report를 만들 수 없다. 그렇게 말하고, 진행률은 `PROGRESS.md`에 적힌 숫자와 그 기록 시각을 함께 알린다.

---

# Repository Instructions

> **Before editing** · Read this guide and the [project overview](./README.md). Follow any more specific instructions along the path to each target file. Check the working tree for existing edits and identify the relevant tests before making changes.
>
> Changing code: section 10 names the file and the test for each part.

- Use `master` for code, experiment runners, tests and current execution guides.
  Do not create or switch to a separate work branch unless the user explicitly
  requests one. Verify changes and publish them to `origin/master`.
- Preserve historical commit pins and frozen runtime snapshots used to reproduce
  existing experiments. Publishing current code on master does not authorize
  changing the code, inputs or results of an in-flight or archived experiment.
- Keep executable experiment code in this repository, not the manuscript repository.
- Keep experiment-code bug reports, fixes, failures and verification in the permanent
  `research-bug-board` ledger published at `33modeling.pages.dev/paper-code-bugs/`.
  Preserve existing incidents and events; append corrections and status changes.
  Include original user reports and old commits. Never equate CPU tests with actual
  remote model performance or completion. Verify retention with
  `scripts/record_paper_bugs.py --through <audited-code-commit> --check` before publication.

- A GPU task that can run longer than 30 minutes must save what it has finished and continue from there after a kill
  (training: `latest.pt`; measurement: rows per chunk; evaluation: rewards per question, `v9/v9lib/eval_resume.py`; scoring and cache
  blocks inside an update, `v9/v9lib/step_resume.py`). Evaluations and these blocks save before gathering ranks,
  on a handled stop and after the adaptive interval in section 8.1.
  Each such task needs a test that stops it part-way and compares the resumed result with an uninterrupted one. Nodes are stopped
  at any time; a task without a save point is started over on every node (V9-003: 30 starts, 0 finished, 11 days).
- The status screen must show a number that moves whenever work is done, and must name a task that is started again
  without finishing (`never finishes`, V9-004). A new stage or task kind is not finished until both hold for it.

# Progress Record: how many experiments are done and how many are left

User rule (2026-12-28): every push records the state of the experiments, so that an agent can answer "how far are we".

**Answering the human** ("현황", "몇 개 남았어"):
- On a cluster node: run `bash scripts/run.sh status`, then read `$WORK/v9/progress/LIVE.md` (rewritten by every `status` and `report`:
  done, left, running and failed counts per stage, stopped tasks, difference to 1, 6 and 24 hours earlier).
  `history.jsonl` in the same folder keeps the older counts.
- Without the cluster: read `PROGRESS.md`. Give the time of the report its done counts come from.
- Say, in this order: total, done, left, failed; which stages are running or left; what is stopped and what it needs;
  what changed since the last record; the time of the numbers. Counts are those of `status`; the total can grow when an earlier stage finishes, because later tasks depend on its result. `?` means not known: never write 0 for it.

**Every push** (the hook `.githooks/pre-push` refuses a push without it):
1. A new cluster report arrived: `python3 scripts/progress.py import <report.txt>` (full file or short copy).
2. `python3 scripts/progress.py update --note "<what this push changes>"`, as the last step before the commit. Commit
   `PROGRESS.md` and `docs/progress/` together with the change. Do not edit these files by hand, except `todo` in
   `docs/progress/cluster.json` (what a human has to do next; an import clears it).
3. In a new clone turn the hook on once: `python3 scripts/progress.py hook`. Never push with `--no-verify`.
4. A new stage needs one line in `GROUPS` of `scripts/progress_plan.py`. `scripts/progress.py` is the same file in opd-multilingual,
   offpolicy-misranking and tailsft-rebuttal: change all three together. Test: `test_progress.py`.

# Operator Guide: V9 and V10 Experiments (current generation, one queue)

For an agent that watches `bash scripts/run.sh status` in this checkout and acts on it. Read this section instead of the code. Older generations: V8 is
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

### 1.1 V10: the switch rule `seq` (stages `e1` to `e5` of the same queue)

- **Operation.** V10 has no command, worker or status screen of its own: every command, rule and verdict of this guide holds for it. The worker
  takes `e1`, `e2`, `e3`, `e5`, `e4` in this order after `x1` and before `x2`; runs lie under `$WORK/v9/<cohort>/`.
- **Question.** Alignment pays for a scoring pass every 25 updates. `seq` starts with Alignment and at every pass (updates 25 to 250) computes a
  statistic D from values the pass already has; when the accumulated D says Cached (the SR selector) ranks better, it switches to Cached for good.
  It may also never switch. The code decides by `v10/frozen/rule.json`; you only read the outcome.

| Stage (row on the screen) | What runs |
|---|---|
| `e1` (`E1 V10 statistic on saved states`) | one scoring pass per saved state of existing runs, minutes each, no training |
| `e2` (`E2 V10 seq, seeds 5-9`) | arm `seq` in eight cohorts: the six of section 1 plus `gemma_math`, `gemma_mbpp` (`Gemma MATH`, `Gemma MBPP`); for Gemma also Alignment, Cached and Random |
| `e3` (`E3 V10 seq, fresh seeds 10-14`) | arm `seq` on seeds 10-14 of the OLMo and Qwen cohorts |
| `e5` (`E5 V10 seq with one cache rebuild`) | arm `seq_refresh`: after the switch the success-rate cache is rebuilt once if the rates drifted |
| `e4` (`E4 V10 two-way arm (gated)`) | arm `seq2`, which may return to Alignment; runs only in a cohort where the `e1` probes open its gate |

- **Order inside e2 and e3.** The evaluation at update 275 comes first. The evaluations at updates 50 to 250 (keys `...curve050` and so on) are
  taken only when no other stage has a ready task; `--full` counts them among the `Random task(s)` that wait.
- **Design and definitions**: `v10/README.md`.

### 1.2 V11: the experiments of the 2026-12-27 plan (stages `f1` to `f16` of the same queue)

- **Operation.** As for V10: no command, worker or screen of its own. The worker takes `f1` to `f16` after `x28`.
- **What runs.** New arms next to `seq` (`T3`, `N3`, `B3`, `REV`, `REF`, ...), measurements on saved states (`f2`, `f4`), short branches (`f3`), equal
  GPU time up to update 400 (`f7`), other baselines, test sets, optimizer and prompt mixes (`f8` to `f13`),
  update 525 (`f15`), other learning rates for S3 (`f16`). Names, stage table and planned
  GPU-hours: `v11/README.md`; read it before you report a V11 number.
- `f14` (fresh seeds) stays closed until a human opens it in `v11/frozen/spec.json`.

## 2. Commands

Run from the repository root. `$WORK` is `$OM_WORK`, else `${GROUP_VOLUME:-/group-volume}/<user>/offpolicy-misranking` (the default user is written in
`v9/run.sh`). V9 writes only below `$WORK/v9`; `$WORK/v8` is only read.

| Command | What it does |
|---|---|
| `bash scripts/run.sh` | The worker. Same line on every 4xH100 node, no arguments. Takes one ready task at a time (4 GPUs), in stage order; after each task it starts again from the first stage. Stays in the foreground and shows the worker's log file. Ctrl-C stops the worker (it saves first); a closed terminal does not. On a node whose worker still runs, the same command shows that worker and starts no second one. Exits when nothing can start any more (then runs `collect` and prints the status). Exit code 0 = fine, 1 = some task or stage failed in this run, 2 = nothing was started: no Python here can run a task, or a folder named in the shell (`OM_USER`, `OM_WORK`, `V8_ROOT`, `V9_ROOT`) does not exist, 3 = unfinished work that cannot start, 5 = a GPU of this node is broken or held by another program (last line `NODE BROKEN` or `NODE STOPPED`; use another node), 75 = stopped by a signal (resumable). |
| `bash scripts/run.sh status` | The status screen (section 3). CPU only, starts nothing. `--full` adds every detail section; `--watch [SECONDS]` redraws (default 3 s) until Ctrl-C. |
| `bash scripts/run.sh collect` | Rewrites the result files in `$WORK/v9/paper/` from what is measured so far. CPU only. |
| `bash scripts/run.sh report` | Runs `collect`, then writes one text file with the status screen, every unfinished task (start count, saved update, the update each attempt started from, failure record, last 50 lines of its worker log, end of its rank stack dumps; 30 tasks in full, the rest one line each) and every `paper/` file: `$WORK/v9-export/v9-results-<node>-<time>.txt` (+ `.sha256`). |
| `sh v9/export.sh` | Runs `collect` and `status`, then packs every V9 file up to 50 MB (no checkpoints or weights) into `$WORK/v9-export/v9-export-<node>-<time>.tar.gz`. |
| `bash scripts/run.sh retry-failed` | Sets the failure count of every failed task back to 0 (history kept). Not part of normal operation: a new commit counts from 0, so after a fix `bash scripts/run.sh` on a new node is enough. Never tell the user to run it. |

`bash scripts/run.sh <stage>` (`freeze-tau`, `x1` ... `x28`, `e1` ... `e5`, `f1` ... `f16`, `collect`) runs one stage only; the operator normally does not need it. `bash scripts/run.sh --help`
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
- **counts**: one count = one task of stages x1-x28, e1-e5 and f1-f16 (one training, evaluation or measurement run).
- **Box line 1.** `LEFT` = total - DONE. `RUNNING` = tasks a live worker holds now. `DONE` = finished. `FAILED` = tasks that failed at least once and
  are not finished: both those that restart by themselves and those that are stopped. `WAITING` = LEFT - RUNNING - FAILED: can start now, or blocked
  on an earlier step or on a V8 result. Always LEFT = RUNNING + FAILED + WAITING.
- **Box line 2** is one of: `finish <from>–<to> KST (in N h) · N nodes, M GPUs working` (estimate from the wall time of finished tasks; earlier end =
  all working nodes, later end = one node) · `finish unknown (no measured run yet ...)` (no finished task to estimate from; not an error) · `no node
  is working · start: bash scripts/run.sh on every 4xH100 node` · `no task found (queue empty or not readable here) ...` · `ALL DONE N of N · last task
  finished ... · results: bash scripts/run.sh collect`.
- **Stage table**: one row per stage with the same counts; finished stages are folded into `finished (N stages)`; a row with failures is red. A row
  `other code version (git pull)` counts live workers that run a task this checkout does not plan (that node runs a different commit).
- **nodes line**: `working` = hosts running a task; `idle` = hosts with a live worker and no task (choosing or waiting; the reason is in `--full`);
  `silent >30 min` = hosts whose task wrote no log output for 30 minutes. One line per working node follows (at most 20).
- **needs attention** appears only when something is wrong. Line: `<cohort> <key> · <node or -> · <kind> · <error>`; equal errors are grouped as `N
  tasks <kind> · <error> · <nodes>`. Key: `s5.on.train` = seed 5, arm, step. Kinds:
  - `restarts by itself`: failed once or twice; a worker starts it again (section 5.1).
  - `NODE STOPPED`: that node's worker ended because its tasks failed in a row or its GPU check failed (`GPU fault: ...`) (section 5.1); shown for 24 h.
  - `STOPPED`: failed twice and the 3 automatic restarts are used up. Nothing restarts it under this code. Needs the human. The limit is per
    (task, code commit): a worker started from a newer commit counts from 0 again, so a pulled fix is tried without `retry-failed`.
    Each commit has its own count (`by_code` in the failure record), so nodes on two commits do not reset each other's.
  - `hung`: a running record with no output for more than 30 minutes (section 5.1). Records silent
    for more than 3 hours are dropped from the screen (node gone); the task is then plain WAITING.
  - `never finishes`: an unfinished task that workers started 3 times or more (`$WORK/v9/.state/starts/<task id>.jsonl`, counted since
    2026-12-16): nodes stop before the task ends. A training continues from its last saved update and an evaluation from its saved questions
    (`<cohort>/evaluations/partial/`), so the task still advances; report the task, its count and the nodes.
  - `continues` (attention): an evaluation started 3 times or more that has saved questions, with their number (`120 of 300 (40%)`). Check
    how many survived each restart (section 8.1). Normal while the number grows between two checks hours apart; the same number after two node changes is a finding.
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
| `.state/failures/<task id>.json` | Failure count and the commit it was counted under (`code`), every error with time and host, automatic restarts granted. |
| `.state/stage-failures.jsonl` | Errors of a whole stage (planning, freeze-tau, collect). |
| `.state/done-times/`, `.state/progress/<task id>/` | Wall time of finished tasks; crash dumps `native-fault-rank-*.log`. |
| `<cohort>/.multi-node/stacks/<task id>-rank<r>.txt` | Python stacks of a rank. The worker asks for them (SIGUSR1) when a task printed nothing for 2 hours (`V9_SILENT_DUMP_SECONDS`) and at a collective timeout. After 3 silent hours the worker ends the task (section 5.1). |
| `<cohort>/leases/<task id>.lock`, `<cohort>/matrix/<stage>/<task id>.json` | Lease (file lock) and task definition. |
| `<cohort>/runs/<run id>/`, `<cohort>/evaluations/*.json`, `<cohort>/bench/results/` | Run records and checkpoints, evaluation results, benchmark results. Qwen and Llama hold two sets since 2026-12-25: spec `x12-public-bench-v2` (chat format of training, the one in the tables) and the earlier `v1` files (kept, in no table). |
| `<cohort>/evaluations/partial/<snapshot>__<spec>/rank<r>of<w>.jsonl` (`bench-<task id>/` for a benchmark) | Finished questions of an evaluation that has not ended: one line per question. Removed by the task when its result is written. |
| `<cohort>/partial-updates/<run id>/rank<r>of<w>.jsonl` | Finished prompts of a long scoring or SR-cache block inside one training update. |
| `.state/starts/<task id>.jsonl` | One line per start of a task (time, host). The source of `never finishes` and `continues`. |
| `<cohort>/runs/<run id>/seq_checks.jsonl` | V10: one line per check of a `seq` run: `update`, `D`, `S`, `V`, `decision`. |
| `<cohort>/v10/e1/s<seed>/<alignment or cached>-u<update>/summary.json` | V10: result of one `e1` scoring pass. A name ending in `-r<8 hex digits>` (also of a run) belongs to that rule file; the one without it was made with an older rule file, is kept and is in no table. |
| `<cohort>/v11/<measurement>/...` | V11: `summary.json` of a finished measurement; `rows.jsonl` or `parts/` while it runs. |
| `<cohort>/rescore/parent-checked-values-v4/`, `paper/code_rescore.txt` | Count of saved MBPP answers that code verifier v4 would score differently (`collect` writes it, at most 5 minutes per call). No reward or table uses v4. |
| `frozen/tau.json`, `<cohort>/frozen/*.json`, `<cohort>/locator.json` | Frozen choices (write-once) and the copied V8 locator. |
| `paper/` | Result tables written by `collect`. `$WORK/v9-export/` holds the export files. |

Safe to read: every text file above (`.json`, `.jsonl`, `.log`, `.tex`, `.csv`, `.dat`, `.txt`). Do not open checkpoints or weights (`*.pt`,
`*.safetensors`, `*.bin`, `*.pth`, `*.ckpt`). Write nothing below `$WORK` by hand.

## 5. What you may do, and what you must never do

You may, without asking:
- Run `bash scripts/run.sh status` (also with `--full`) and read the files of section 4. Do not use `--watch` yourself: it redraws until Ctrl-C and never
  returns, so your session would hang.
- Run `bash scripts/run.sh collect` or `bash scripts/run.sh report` when a report with numbers is wanted.
- Start the worker `bash scripts/run.sh` on the node you are on, only when all three hold: the status shows no live worker on this host, the screen shows
  tasks that are not finished and the box does not say `nothing can start now`, and no process is on this node's GPUs (`nvidia-smi` shows none). The worker puts its task on GPUs 0-3 of the node.
  The worker stays in the foreground for hours or days and holds the shell it was started in: start it only in a terminal the human gave you for
  that (for example a tmux window), never in the shell you need for your next command. Starting it is safe to repeat:
  finished tasks are skipped, a task is leased so two nodes never run it together, and a stopped task continues from
  what it saved (section 8.1).

Never:
- Run `bash scripts/run.sh retry-failed`, or ask the user to. After a fix is pushed, `bash scripts/run.sh` on a new node tries the `STOPPED` tasks again.
- Delete, move, rename or edit anything below `$WORK` (runs, checkpoints, evaluations, `.state/`, leases, `frozen/`, `locator.json`, `paper/`), or
  anything below `$WORK/v8`. Never create or edit a state, failure, done-time or evaluation file to make a task look done, failed or retried.
- Change seeds, tau, budgets, thresholds, learning rates, cohort configs (`v8/experiments/configs/`), `v10/frozen/rule.json`, `v11/frozen/spec.json`, or the code in `v9/`, `v10/`, `v11/`, `v8/`, `srgc_rebuttal/`,
  `scripts/` to change an outcome or to get past an error. No commits, no branch switches. `git pull --ff-only` is allowed (top of this guide).
- Kill a worker or a GPU process, or start anything on GPUs that another process holds.
- Set `V9_AUTO_RETRIES`, `V9_WAIT_SECONDS`, `V9_ALLOW_FAKE`, `V9_ROOT` or `V8_ROOT` to get a different behaviour.
- State a number (reward, count, time, error) that you did not read from the status screen or a file in this session. Do not estimate, round up to
  "done", or fill a `\pending` cell.
- Act on a failure that section 5.1 does not list. Stop and report it.

### 5.1 What the workers handle by themselves

Your part is only to make sure a worker is running.

| What happens | What the workers do |
|---|---|
| a worker or node stops by SIGTERM or SIGINT (pod shutdown, Ctrl-C) | no failure is counted; the next `bash scripts/run.sh` continues the task from what it saved (section 8.1) |
| a task fails once | the next try goes to another live node until this one has finished a task (`left to another live node` in the log is normal); with no other live node this one tries again |
| a task fails twice | it is started again when nothing else is ready or running anywhere, at most 3 times per task; then it is `STOPPED` |
| `hung` or `silent` task | its own worker ends it after 3 hours without output or a progress file (`V9_SILENT_END_SECONDS`) and counts a failure; the next try continues from what it saved, on another live node first. When its worker is gone, a free worker takes it |
| a task ends with exit code 0 but its output is missing or not accepted | counts as a failure (`exit code 70`), so it cannot start again without end |
| the shared volume is full or does not answer | the worker logs `storage fault` once, waits and tries again; no failure is counted. The same task ended by a storage error more than 3 times in one worker, while the volume takes 256 MB, counts as failed: the cause is the node or a damaged file |
| the Python of one cohort does not start or has no torch with CUDA on a node | that worker takes no task of this cohort and goes on with the others; no failure is counted |
| the checkout changes under a live worker (`git pull`) | before its next task the worker starts itself again from the new files (same process, same log); a task never runs newer files than its worker, and a failure during the change is not counted |
| a node looks broken: 3 different tasks failed in a row on it and none finished in between | its worker ends with `NODE STOPPED`; other nodes go on |
| a GPU, or the link between GPUs, does not compute | tested before the first task and after every failed or ended task (`v9/v9lib/gpu_check.py`). The node takes no task, or its worker ends (exit code 5); the failure is recorded with `node_fault` and not counted, and the task goes on from its last save on another node. Such faults of one task on 3 different hosts count, since the task may be the cause |

## 6. When the status shows X, do Y

| Status shows | Do |
|---|---|
| `finish ... · N nodes, M GPUs working`, no `needs attention` | Nothing. Report the counts if asked. |
| `finish unknown (no measured run yet ...)` | Nothing; no task of that stage has finished yet. |
| `restarts by itself` | Nothing while workers are live. Note the task and error for the report. |
| `never finishes` | Nothing to restart; the task continues from what it saved. Report it: the nodes live shorter than the task takes. |
| `continues` with a growing number of saved questions | Nothing; nodes stop before the task ends and each start goes on. |
| `hung` or `silent >30 min` on another node | Nothing; a free worker takes it. Report the node name. |
| `hung` on this node and no worker process of this host is live | Check section 5, then start `bash scripts/run.sh` here. |
| `no node is working · start: nothing can start now, ...` | Section 6.1. Start nothing. |
| `no node is working · start: sh v9/run.sh ...` and LEFT > 0 | Check section 5, then start `bash scripts/run.sh` on this node. Report that other nodes have no worker. |
| `NODE STOPPED` | Report the host: its GPUs need a check. Start nothing there. |
| `unreadable record` | Report the file and the reason; the screen counts without it. |
| `older result not used` | A finished measurement of another state or setting lies in the folder of this task. It is kept; the task gets a folder of its own. Report the line. |
| `STOPPED` | Do not retry. Report the task, the error and the log path. After the fix is pushed, `bash scripts/run.sh` on a new node tries it again by itself. |
| `✗` line (`planning error`, `screen counts disagree`, `summary does not add up`) | Report the exact line. Change nothing. |
| Row `other code version (git pull)` | Report which nodes; they run a different commit than this checkout. |
| WAITING stays and `--full` says `waiting for V8 ...` | Nothing in V9 can start those; the V8 queue produces them. Report the reason text. |
| `--full` says `Llama runtime not runnable: ...` or `V8 locator seed ... changed ...` | Report the exact text. Do not move or edit files. |
| `tau · NOT FROZEN` | Nothing if a worker is live (it freezes tau first). If `cannot be frozen yet: <reason>`, report the reason. |
| `no task found (queue empty or not readable here)` | `$WORK` is not visible from this node or the path is wrong. Report; start nothing. |
| `ALL DONE` | Run `bash scripts/run.sh report` and report the file path it prints. |
| The worker you started exits with code 1 | Read its last `[v9]` lines (`failures this run: [...]`) and report them. |

### 6.1 V10 and V11 waiting reasons, and a queue where nothing can start

`--full` prints these reasons. None of them is a failure, and no restart changes them:

| Reason text | Meaning | Do |
|---|---|---|
| `not needed: ...` (e4; own section `not needed, in no count`) | the gate of this cohort is closed; `seq2` is not run there and no count holds it | Nothing. A registered outcome: report it once. |
| `waiting for the e1 reverse probe ...` (e4) | `e1` is not finished for this cohort | Nothing. |
| `waiting for the prefix of this seed` (e3) | the shared start checkpoint is being trained | Nothing. |
| `skipped so far: ...` (e1) | a saved run or state is not there yet | Nothing while other stages run. Still there at the end: report it. |
| `not needed: ...` (f4, f5, f13, f14) | the condition of a V11 branch never occurred in this seed, or the stage is closed | Nothing. |
| `the refresh threshold waits for ...`, `the budget waits for T19 ...`, `the cost ratio needs ...`, `...: tuning runs are not finished` (f5, f6, f7, f9, f12) | a value that is written once waits for the runs it is computed from | Nothing while those runs are in the queue. |
| `Gemma plan not found: ...`, `Gemma plan rejected ...`, `Gemma runtime not runnable: ...` | the Gemma inputs are missing or do not fit this code | Report the exact text. Do not build, move or edit files; the other cohorts go on. |

`no node is working · start: nothing can start now, N tasks wait (why: status --full)`: every task left waits for something no V9 worker makes
(missing Gemma inputs, a saved run, V8 results). Do not start a worker. Run `bash scripts/run.sh report`, and report that the queue has ended,
with the count and reason of every task left.

A V10 task that fails with `v10 rule file of this checkout ... is not the one the task was planned with` ran on a node with another commit. Report
the node; never edit the rule file.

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
| training | the two most recent distinct updates | `runs/<run id>/resume-v9/checkpoints.json` and `latest.pt` | the unfinished update |
| long block inside one update: SR-cache rebuild (X16, V10 `seq_refresh`; Qwen about 4.5 h), On selection scoring (also V10 `seq`; Qwen about 1.4 h) | finished prompts at the adaptive interval, before gather and on SIGTERM/SIGINT | `partial-updates/<run id>/rank<r>of<w>.jsonl` | in-flight prompts and any unflushed rows on a hard kill |
| evaluation (the final evaluation of every run, X19 curves, X20 re-scoring) and benchmark (X12, X25) | every finished question, same rhythm | `evaluations/partial/<snapshot>__<spec>/`, `evaluations/partial/bench-<task id>/` | the same |
| V10 `e1` scoring pass | nothing; the task takes minutes and starts again | - | the pass that was running |
| V11 measurement of success rates (f4, f11) / of gradients (f2) | every finished chunk of 20 prompts / every finished prompt | `rows.jsonl` / `parts/` of the task | the chunk or prompt that was running |
| measurement (X5, X17) | every finished chunk of 40 candidates | `rows.jsonl` of the task | the chunk that was running |

How it looks in the worker log (`$WORK/v9/logs/worker-<host>-*.log`):
- a start that continues: `V9 evaluation resumes: rank R reuses N of M finished question(s) from <path>` or
  `V9 update resumes: rank R reuses N of M finished prompt(s) of this <kind> block from <path>`;
- watch `question N of M (rank 0; evaluation)` or `<kind> block: N / M on rank 0` between saves.

`V9_SAVE_SECONDS` caps the interval at prompt boundaries (default 3600, zero saves each prompt).
`H100_DEADLINE_EPOCH`, `SLURM_JOB_END_TIME` and `H100_EXPECTED_LIFETIME_SECONDS` shorten it as time runs out.
With a deadline, the worker prefers shorter tasks within a stage and keeps long resumable work eligible across allocations.
An optimizer update and training blocks under 12 prompts restart as a unit.

If the latest state fails SHA-256 verification, the next worker first checks the indexed snapshot at that update,
then the previous verified state. Preserve the entire run and report the failure if no valid state remains.
`bash scripts/run.sh status --full` shows the H100 fleet. Inspect `$WORK/.h100-ops/summary.json` for audit issues
and `$WORK/.h100-ops/attempts/` for per-task events. Missing fixed evaluation rewards remain unmeasured.
A killed save can leave `resume-v9/next-write.json`. Keep it with the checkpoint files. The next worker checks
the settings, parent index and file digest before adopting a completed write. A partial write leaves the previous
checkpoint active. When a rank is new, the worker logs that it uses the parent RNG state.
For a `collective stalled` failure, compare the operation and sequence on each rank in the worker log. The worker
uses the existing silence timeout when all ranks are waiting. For a result conflict, compare the first hashes
in `$WORK/.h100-ops/reproduction.json` with the current measured values. Preserve both records.

### 8.2 Before the first check

1. `git merge-base --is-ancestor e717cb9 HEAD; echo $?` in the checkout prints `0` when this code has the
   continue-after-stop change. Any other number: run `git pull --ff-only` and check again; if it is still older, report "this checkout is older than e717cb9".
2. A stage-table row `other code version (git pull)` names nodes on another commit. A node on code older than
   `e717cb9` starts every long evaluation and block from its first question again. Report those nodes at once; the
   human updates them (you may pull this checkout; a worker restart is not yours to do).

3. `git merge-base --is-ancestor 22eca4e HEAD; echo $?` prints `0` when this checkout has the V10 stages. A node on older code never takes them.

### 8.3 At every check

Check every 30 to 60 minutes. Use `bash scripts/run.sh status` and `status --full`; never `--watch` (it does not return).
Read logs with `tail -n 50` or `grep`, never whole.

1. Write down the time, the box numbers (DONE, RUNNING, FAILED, WAITING) and every `never finishes` and `continues`
   line with its start count and saved questions. Compare them with the previous check.
2. Read `needs attention` every time and copy every line, also when nothing failed.
3. DONE did not rise for 2 hours while RUNNING > 0: run `bash scripts/run.sh status --full`, read the progress text of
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

**Short copy for Overleaf (user rule, 2026-12-24).** `report` also writes `<report name>-short.txt` next to the full
file: at most 60 KB, so the human can copy all of it and paste it into Overleaf. The last line that `report` prints
names it. When the human asks for the report, give this file. `scripts/short_report.py` makes it: it copies lines of
the full report unchanged (tests and verdicts, status box, failures and the newest study first) and says how many
lines each part left out. Values it leaves out are in the full file. A new report section must keep its test lines in
the short copy; the three paper repositories (opd-multilingual, sft-diffusion-rl, offpolicy-misranking) share this
script, so change all three together.

How (CPU only, a few minutes, starts nothing on GPUs, safe to repeat; never two at the same time):
1. `bash scripts/run.sh report`. It runs `collect` (rewrites `$WORK/v9/paper/`: `results.json`, `*.tex`, `*.csv`, `*.dat`)
   and writes one text file `$WORK/v9-export/v9-results-<node>-<time>.txt` with the status screen and every
   `paper/` file, plus its `.sha256`. Copy the path it prints.
2. List what the file holds: `grep -n "^===== " <file>` (first lines: host, time, code and `collect_exit`; then
   `COLLECT LOG`, `STATUS`, one `FILE paper/<name>` part per result file, `END`). `collect_exit` other than 0 means
   the tables are those of the previous collect: say so and copy the collect log part. Read the parts you send with
   `sed -n '<from>,<to>p' <file>`; do not print the whole file.
3. Send, in this order: the file path and its sha256 line; the two box lines of the status part; for every finished
   stage the arm means and the paired differences in percentage points as the tables print them; the list of cells
   still printed as `\pending{...}`, by table.
4. V10: from the part `FILE paper/v10_report.txt`, for every cohort with finished runs in `E2`, `E3`, `E5` and `E4`: the mean of the arm, the lines
   `<arm> - <baseline>: ...`, `switch update per seed` (`*` = run not finished) and the cost line; from `E1` the D and reverse-probe lines. `E2` on
   OLMo and Qwen are development settings; the confirmation is `E3` plus Llama and Gemma: name which one a number is. Training-batch reward and
   held-out reward are separate lines: never send one as the other. `E6` replays rules on stored values; send it only when asked, under the word
   `replayed offline`. `switch-v10 section not written` in the collect log: copy that line.
5. V11: from the part `FILE paper/v11_report.txt`, the block `DECISION` first (verdict, A, B, missing cells), then the blocks whose stages have
   finished. `verdict: withheld` means that a cell is missing: send it as printed. Only `DECISION` carries a verdict; DEV lines are
   development settings, never confirmation.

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

## 10. Changing the code (not for the operator on a node; section 5 forbids edits there)

| Part | Files | Tests in `v9/tests/` |
|---|---|---|
| commands | `scripts/run.sh`, `v9/run.sh` | `test_status_view.py` |
| queue, broken node, restarts | `v9/v9lib/orchestrate.py`, `stages.py` | `test_broken_node.py`, `test_worker_wait.py` |
| worker without a terminal, node lock, one worker per node, start checks, `git pull` under a live worker, storage faults | `v9/run.sh`, `scripts/v9_cluster_env.sh`, `v9/v9lib/node.py`, `source.py`, `storage.py`, `orchestrate.py` | `test_node_display.py`, `test_queue_gaps.py` |
| GPU check, processes left on a GPU | `v9/v9lib/gpu_check.py` (the same file in every cluster project: change all together), `orchestrate.py` | `test_gpu_fault.py` |
| status screen | `v9/v9lib/status_view.py`, `unfinished.py` | `test_status_view.py`, `test_unfinished.py` |
| save and continue | `v9/v9lib/eval_resume.py`, `step_resume.py`, `checkpoints.py` | `test_eval_resume.py`, `test_step_resume.py`, `test_x15_resume.py` |
| measurements, benchmarks, Llama | `v9/v9lib/measure.py`, `bench.py`, `llama.py` | `test_measure.py`, `test_bench.py`, `test_llama.py`, `test_fixes_20261225.py` |
| code verifier v4, count on saved answers | `v9/v9lib/code_verifier.py`, `rescore_code.py` (`srgc_rebuttal/` itself must not change: its digest identifies the saved runs) | `test_fixes_20261225.py` |
| progress record | `scripts/progress.py`, `scripts/progress_plan.py`, `v9/v9lib/status_view.py` (`write_progress`) | `test_progress.py` |
| result tables, export, short report | `v9/v9lib/collect.py`, `v9/export.sh`, `v9/export_text.sh`, `scripts/short_report.py` | `test_collect_files.py`, `test_tables_txt.py`, `test_export_sh.py`, `test_short_report.py` |
| stages x23 to x28 | `v9/v9lib/x23_x24.py`, `revision.py` | `test_x23_x24.py`, `test_revision.py` |
| V11 stages, arms, decision, report | `v11/v11lib/` (file table in `v11/README.md`); joined to the queue in `v9/v9lib/stages.py` | `v11/tests/` |
| V10 rule, engine, stages, report | `v10/v10lib/`; joined to the queue in `v9/v9lib/stages.py` | `v10/tests/` |

For queue and checkpoint changes in `v9/v9lib/operations.py`, `h100_ops.py`, `completion.py` or `checkpoints.py`, run
`CUDA_VISIBLE_DEVICES="" python3 -m pytest -q v9/tests/test_h100_switch.py v10/tests/test_h100_switch_resume.py`.
Require identical resumed weights, rewards and decisions, intact retained records, and rejection of incomplete outputs.
CPU tests leave H100 performance and remote completion unverified.

<!-- guide-maintenance:begin -->
## Maintaining this guide

- When the workflow changes, check `scripts/progress.py`, `scripts/progress_plan.py`, `PROGRESS.md`. Check that the task plan and the progress record use the same task identifiers. Keep historical results and their source revisions intact.
- Update the affected paths, generated outputs, verification command and pass criteria here. Record any change to the release procedure.
- For a new repository, inspect its own code and configuration first. Include a root `AGENTS.md` with its purpose, editable sources, build, checks and release steps in the first commit. Verify the file on the remote branch after pushing.
<!-- guide-maintenance:end -->

<!-- local-model:begin -->
## 로컬 모델에 맡겨 볼 일

새 PC에서 Muse Glimmer 30B나 Qwen4-35B-A3B 같은 로컬 모델로 작업할 때 이 목록에서 고른다. 두 모델은 글과 이미지를 읽고 글만 쓴다. 이 저장소에서 돌려 본 기록은 아직 없으니(2026-12-29) 한 번에 한 가지만 맡기고, 위 규칙과 검사로 결과를 확인한다.

- `scripts/_status_summary.py`의 `random_text`와 `mbpp_suite_label`에 빈 작업 목록·모르는 이름을 넣은 시험 작성
- `scripts/short_report.py`에서 60KB 제한에 걸린 보고서의 줄 선택 확인(세 저장소가 같은 파일을 쓰므로 고칠 때 함께 맞춤)
- `PROGRESS.md`의 남은 작업을 단계별로 묶어 완료·남음·실패·알 수 없음으로 요약
- `docs/EXPERIMENT_RESULTS_LEDGER_KO.md`에서 같은 실험을 다른 이름으로 적은 곳과 단위가 빠진 숫자 찾기
- `docs/EXPERIMENTS_COMPLETE_GUIDE_KO.md`의 명령마다 `scripts/` 안에 실제 파일이 있는지 확인
- 실패 기록 한 건을 `scripts/mbpp_failure_summary.py` 출력으로 읽고 원인 후보와 확인할 코드 위치 정리
- `v9/v9lib/eval_resume.py`의 중간 저장 뒤 이어하기에서 마지막 줄이 잘린 파일을 읽는 경우의 시험 작성
- `docs/CODE_MAP_2026-09-17.md`에 적힌 파일 역할을 현재 코드와 대조해 달라진 항목 정리

로컬 모델만으로 안 되는 일:

- GPU에서 도는 학습·채점·평가
- 등록한 실험과 고정한 실행 사본의 변경 판단
- 실험 결과 해석과 논문 주장 결정
<!-- local-model:end -->
