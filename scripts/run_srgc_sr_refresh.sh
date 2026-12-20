#!/bin/sh
# Automatic extra experiments, seeds 5-9, same command on each empty 4-GPU node:
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp|all
# Optional scope: math|mbpp|all support|mechanism|switch_validation|timing|rules|switch_fixed200|replicate|candidates|switch_repeat|sr_hold|pool|direction|direction_removed|direction_magnitude|direction_replaced
# Read-only status: math|mbpp|all status [scope]
# Historical single-job interface (preserved, not required for automatic dispatch):
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp <seed> [candidates|pool|sr_hold|sr_refresh_matched]        # SR success-rate refresh / cached-SR control
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp <seed> switch_repeat|switch_single|switch_consecutive|switch_fixed<N>    # repeated / rule-based / fixed-schedule transitions
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp <seed> direction_removed|direction_magnitude|direction_replaced
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp <seed> replicate<k>-<random|sr|on_policy|switch|switch_fixed<N>>
#   sh scripts/run_srgc_sr_refresh.sh math|mbpp|all results [scope] [--json]           # per-seed rewards next to the recorded arms (--json needs math or mbpp)
# The seed's shared prefix must already be complete in the group-storage run root.
# Automatic planned repeats (same command on each empty node):
#   sh scripts/run_srgc_sr_refresh.sh all replicate
set -eu
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
DATASET=${1:-}; TARGET=${2:-auto}; SCOPE=${3:-candidates}
[ "$#" -le 4 ] || { echo "too many arguments" >&2; exit 2; }
[ "$#" -le 3 ] || [ "$TARGET" = results ] || { echo "too many arguments" >&2; exit 2; }
case "$DATASET" in math|mbpp|all) ;; *) echo "usage: sh scripts/run_srgc_sr_refresh.sh math|mbpp|all [scope]" >&2; exit 2 ;; esac
QUEUE_SCOPE=
case "$TARGET" in
    auto) QUEUE_SCOPE=all ;;
    support|mechanism|switch_validation|timing|rules|switch_fixed200|replicate|candidates|switch_repeat|sr_hold|pool|direction|direction_removed|direction_magnitude|direction_replaced) QUEUE_SCOPE=$TARGET ;;
esac
if [ -n "$QUEUE_SCOPE" ]; then
    [ "$#" -le 2 ] || { echo "automatic dispatch takes only dataset and optional scope; omit seed" >&2; exit 2; }
elif [ "$TARGET" = status ]; then
    case "${3:-all}" in
        all|support|mechanism|switch_validation|timing|rules|switch_fixed200|replicate|candidates|switch_repeat|sr_hold|pool|direction|direction_removed|direction_magnitude|direction_replaced) ;;
        *) echo "unknown status scope" >&2; exit 2 ;;
    esac
elif [ "$TARGET" = support_results ] || [ "$TARGET" = support_json ] || [ "$TARGET" = mechanism_results ] || [ "$TARGET" = mechanism_json ] || [ "$TARGET" = switch_validation_results ] || [ "$TARGET" = switch_validation_json ] || [ "$TARGET" = timing_results ] || [ "$TARGET" = timing_json ] || [ "$TARGET" = rules_results ] || [ "$TARGET" = rules_json ]; then
    [ "$#" -eq 2 ] || { echo "$TARGET takes only dataset" >&2; exit 2; }
elif [ "$TARGET" = results ]; then
    REPORT_SCOPE=${3:-all}
    REPORT_JSON=0
    if [ "$REPORT_SCOPE" = --json ]; then REPORT_SCOPE=all; REPORT_JSON=1; fi
    case "$REPORT_SCOPE" in
        all|support|mechanism|switch_validation|timing|rules|switch_fixed200|replicate|candidates|switch_repeat|sr_hold|pool|direction|direction_removed|direction_magnitude|direction_replaced) ;;
        *) echo "unknown result scope" >&2; exit 2 ;;
    esac
    case "${4:-}" in '' ) ;; --json) REPORT_JSON=1 ;; *) echo "fourth argument must be --json" >&2; exit 2 ;; esac
    if [ "$DATASET" = all ]; then
        [ "$REPORT_JSON" -eq 0 ] || { echo "JSON stdout requires math or mbpp" >&2; exit 2; }
        report_rc=0
        for report_dataset in math mbpp; do
            sh "$0" "$report_dataset" results "$REPORT_SCOPE" || report_rc=$?
            case "$report_rc" in 130|143) exit "$report_rc" ;; esac
        done
        exit "$report_rc"
    fi
else
[ "$DATASET" != all ] || { echo "manual seed requires math or mbpp" >&2; exit 2; }
case "$TARGET" in ''|*[!0-9]*) echo "seed must be an integer" >&2; exit 2 ;; esac
case "$SCOPE" in
    candidates|pool) ARM_ARGS="--scope $SCOPE" ;;
    sr_hold|sr_refresh_matched|switch_repeat|switch_single|switch_consecutive) ARM_ARGS="--arm $SCOPE" ;;
    switch_fixed[0-9]*) ARM_ARGS="--arm $SCOPE" ;;
    direction_removed|direction_magnitude|direction_replaced) ARM_ARGS="--arm $SCOPE" ;;
    replicate[0-9]*-*) ARM_ARGS="--arm $SCOPE" ;;
    *) echo "third argument must be candidates, pool, sr_hold, sr_refresh_matched, switch_repeat, switch_fixed<N> (e.g. switch_fixed200), direction_removed|direction_magnitude|direction_replaced, or replicate<k>-<random|sr|on_policy|switch|switch_fixed<N>> (e.g. replicate1-switch)" >&2; exit 2 ;;
esac
fi
om_path WORK OM_WORK "${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
case "$DATASET" in math|all) EXPLICIT=${PAIR_PYTHON:-} ;; mbpp) EXPLICIT=${SWITCH_PYTHON:-} ;; esac
PY=${EXPLICIT:-${VENV_DIR:-$WORK/.venv-cu126}/bin/python}
if ! command -v "$PY" >/dev/null 2>&1; then
    case "$TARGET" in
        status|results|support_results|support_json|mechanism_results|mechanism_json|switch_validation_results|switch_validation_json|timing_results|timing_json|rules_results|rules_json) ;;
        *) [ -z "$EXPLICIT" ] || { printf 'Python not found: %s\n' "$PY" >&2; exit 2; } ;;
    esac
    PY=python3
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Extra arms inherit their prefix's attention kernel; resumes keep their own
# saved kernel. An environment default must not change an existing experiment.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [ "$TARGET" = support_results ] || [ "$TARGET" = support_json ]; then
    export CUDA_VISIBLE_DEVICES=""
    if [ "$TARGET" = support_json ]; then
        exec "$PY" scripts/srgc_support_report.py --dataset "$DATASET" --json
    fi
    exec "$PY" scripts/srgc_support_report.py --dataset "$DATASET"
fi
case "$TARGET" in
    timing_results|timing_json|rules_results|rules_json)
        export CUDA_VISIBLE_DEVICES=""
        report_scope=${TARGET%_*}
        case "$TARGET" in
            *_json) exec "$PY" scripts/srgc_switch_validation_report.py --dataset "$DATASET" --scope "$report_scope" --json ;;
            *) exec "$PY" scripts/srgc_switch_validation_report.py --dataset "$DATASET" --scope "$report_scope" ;;
        esac
        ;;
    mechanism_results|mechanism_json)
        export CUDA_VISIBLE_DEVICES=""
        if [ "$TARGET" = mechanism_json ]; then
            exec "$PY" scripts/srgc_stage_report.py --dataset "$DATASET" --json
        fi
        exec "$PY" scripts/srgc_stage_report.py --dataset "$DATASET"
        ;;
    switch_validation_results|switch_validation_json)
        export CUDA_VISIBLE_DEVICES=""
        if [ "$TARGET" = switch_validation_json ]; then
            exec "$PY" scripts/srgc_switch_validation_report.py --dataset "$DATASET" --json
        fi
        exec "$PY" scripts/srgc_switch_validation_report.py --dataset "$DATASET"
        ;;
esac
if [ "$TARGET" = status ]; then
    export CUDA_VISIBLE_DEVICES=""
    exec "$PY" scripts/srgc_extra_status.py --dataset "$DATASET" --scope "${3:-all}"
fi
if [ -n "$QUEUE_SCOPE" ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0,1,2,3}
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
    if [ "$QUEUE_SCOPE" = replicate ]; then
        exec "$PY" scripts/srgc_replicate_worker.py --dataset "$DATASET"
    fi
    if [ "$QUEUE_SCOPE" = mechanism ]; then
        exec "$PY" scripts/srgc_replicate_worker.py --dataset "$DATASET" --scope "$QUEUE_SCOPE" \
            --max-attempts "${SRGC_MECHANISM_MAX_ATTEMPTS:-${SRGC_MAX_ATTEMPTS:-50}}"
    fi
    exec "$PY" scripts/srgc_replicate_worker.py --dataset "$DATASET" --scope "$QUEUE_SCOPE"
fi
PLAN=$("$PY" - "$DATASET" "$TARGET" <<'PYEOF'
import os
import sys
from pathlib import Path
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from srgc_shared_storage import route_plan
from srgc_pair_inputs import default_plan
from scripts.srgc_extra_plan import select_plan
source = default_plan(Path.cwd(), sys.argv[1], os.environ, writing=False)
target = sys.argv[2]
plan = route_plan(source, writing=False)
print(select_plan(plan, None if target == "results" else int(target)))
PYEOF
)
if [ "$TARGET" = results ]; then
    export CUDA_VISIBLE_DEVICES=""
    if [ "$REPORT_JSON" -eq 1 ]; then
        exec "$PY" scripts/srgc_sr_refresh.py results --plan "$PLAN" --report-scope "$REPORT_SCOPE" --json
    fi
    exec "$PY" scripts/srgc_sr_refresh.py results --plan "$PLAN" --report-scope "$REPORT_SCOPE"
fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0,1,2,3}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Never share a node with a queue worker: an extra arm needs all four GPUs.
if pgrep -u "$(id -u)" -f 'run_srgc_rebuttal.py worker' >/dev/null 2>&1; then
    echo "[abort] a queue worker (run_srgc.sh ... run) is running on this node; stop it first or use another node" >&2
    exit 75
fi
# The Python launcher reaps orphan ranks before checking occupancy, acquires
# shared task/device leases, and runs the same NCCL admission as P0.
echo "[sr-refresh] dataset=$DATASET seed=$TARGET scope=$SCOPE plan=$PLAN" >&2
# Supervised like the queue worker: a crash (OOM, NCCL, pre-empted GPUs) is retried after a
# delay and resumes from the arm's checkpoint and rollout cache; Ctrl-C/SIGTERM stop it.
attempt=0
child=
stop_child() {
    trap '' INT TERM
    if [ -n "$child" ]; then
        kill -TERM "$child" 2>/dev/null || :
        wait "$child" 2>/dev/null || :
    fi
    exit "$1"
}
trap 'stop_child 130' INT
trap 'stop_child 143' TERM
while :; do
    "$PY" scripts/srgc_extra_worker.py --plan "$PLAN" --seed "$TARGET" $ARM_ARGS &
    child=$!
    wait "$child" && rc=0 || rc=$?
    child=
    [ "$rc" -ne 0 ] || exit 0
    case "$rc" in 130|143|2|75) exit "$rc" ;; esac
    attempt=$((attempt + 1))
    [ "$attempt" -lt "${SRGC_WORKER_RESTARTS:-50}" ] || exit "$rc"
    printf '[sr-refresh] exited with %s; retrying in %ss (retry %s)\n' "$rc" "${SRGC_WORKER_RESTART_DELAY:-120}" "$attempt" >&2
    sleep "${SRGC_WORKER_RESTART_DELAY:-120}" &
    child=$!
    wait "$child"
    child=
done
