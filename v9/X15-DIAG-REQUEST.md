# X15 hang: evidence request

For the agent on the cluster. Goal: find which rank stops, and on which line, in task
`olmo_math.v9_x15.s6.bank_sr_t025` (5 failures, saved update stays 175, rank 0 waits 6 h in ALLREDUCE SeqNum 35).

This is a read-only collection. The running task keeps running; code, state files and queue stay as they are.
Write everything into one text file, `x15-diag.txt`, in the folder where reports go, each part under a
`===== <part> =====` line with the command that produced it. Done when every part below is in the file, or the
file says for that part exactly what was looked for and not found.

Background that narrows the search: `all_reduce` exists in one place only
(`srgc_rebuttal/torch_backend.py:260`, the gradient sum of a training update), and every rank calls it after its
own rollouts. Rank 0 reached it; at least one other rank did not return from its rollouts of update 176
(generation, reward verification or backward). The selection refresh has no `all_reduce`.

## Part 1: versions

- `git log -1 --format='%h %ci'` of the checkout the workers run.
- For each failed attempt, the code commit in its failure record.

## Part 2: per-rank progress files

The folder `.state/progress/<task id>/` under the V9 root (find it with
`find <WORK> -type d -path '*progress*' -name '*v9_x15.s6*'`).

- `ls -la --time-style=full-iso` of the folder.
- Full content of every `rank-*.json`, `runtime-repair-rank-*.json`, `exit.json` and any NCCL flight-recorder
  dump in it.

`rank-<r>.json` holds the last recorded stage, its prompt id and the time, per rank. The rank whose file is the
oldest is the one that stopped. On code `8640386` and later each rollout also records `generate` and `verify`
when that step starts, so the stage in the oldest file is the step that did not return; on older code the file
holds the last rollout the rank finished.

Also the full content of every `verify-timeouts-rank-*.jsonl` there (code `8640386` and later: one line per
verifier call ended at the hard limit, with the response).

## Part 3: rank stack files

`<cohort root>/.multi-node/stacks/*v9_x15.s6*-rank*.txt`.

- `ls -la --time-style=full-iso`.
- The last 120 lines of each file.

A stack is written there when a rank receives SIGUSR1: at the NCCL watchdog timeout (code `dab1f44` and later)
and after 2 h without output (code `cfb5c3d` and later). An attempt started on older code leaves only its
`== <time> pid=...` header line; say so if that is all there is.

## Part 4: worker logs of the failed attempts

For each of the 5 failed attempts and for the attempt running now, the worker log
(`v9/logs/worker-run*.log`): every line from `training started` to the end of that attempt, unshortened. Lines
that matter most: any `Traceback`, `CUDA OOM`, `V8 CUDA out of memory`, `RUNTIME REPAIR`, `VERIFY`, `PROGRESS`,
`[rank`, `Watchdog`.

## Part 5: the live attempt, only if it is silent now

Only when an attempt of this task is running, its last log line is older than 20 min, and its node is reachable.

1. Find the torchrun process of the task and its direct children (the rank processes).
2. `top -b -n 1 -p <rank pids>` and `nvidia-smi`: a stopped rank at 100 % CPU with an idle GPU is in Python or
   CPU code; a rank at 0 % CPU is waiting.
3. Ask the ranks for their stacks through the helper, which signals rank processes only and skips a rank that
   has no handler yet (a plain `kill -USR1` on torchrun itself would end the task):

   ```
   cd <checkout> && python3 -c "from v9.v9lib.orchestrate import dump_rank_stacks; print(dump_rank_stacks(<torchrun pid>, only_handled=True))"
   ```

   If the import fails, report the error text and skip this step.
4. Wait 10 s, then repeat Part 3 for the files that grew.

## Part 6: one-line reading

At the end of the file: which rank's progress file is oldest, the top Python frame of that rank's newest stack
(file, line, function), and whether any log shows an exception from a rank other than 0. Facts from the files
only; where a file is missing, write `not available`.
