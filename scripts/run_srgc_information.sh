#!/bin/sh
# Each node claims a different dataset/seed. Reports require an explicit action.
set -eu
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
DATASET=${1:-math}
ACTION=${2:-collect}
case "$DATASET" in math|mbpp|all) ;; *) echo "usage: sh scripts/run_srgc_information.sh [math|mbpp|all] [collect|status|results|report options]" >&2; exit 2 ;; esac
case "$ACTION" in collect|status|results|report) ;; *) echo "action must be collect, status, results or report" >&2; exit 2 ;; esac
om_path WORK OM_WORK "${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
export OM_WORK="$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

if [ "$ACTION" = collect ]; then
    case "$DATASET" in mbpp) EXPLICIT=${SWITCH_PYTHON:-} ;; *) EXPLICIT=${PAIR_PYTHON:-} ;; esac
    PY=${EXPLICIT:-${VENV_DIR:-$WORK/.venv-cu126}/bin/python}
    if ! command -v "$PY" >/dev/null 2>&1; then
        [ -z "$EXPLICIT" ] || { printf 'Python not found: %s\n' "$PY" >&2; exit 2; }
        PY=python3
    fi
else
    PY=python3
    export CUDA_VISIBLE_DEVICES=""
fi

if [ "$#" -le 1 ] || { [ "$#" -eq 2 ] && [ "$ACTION" = collect ]; }; then
    exec "$PY" -m srgc_research.dispatch.information_queue "$DATASET"
fi

if [ "$ACTION" = collect ]; then
    exec "$PY" -m srgc_research.dispatch.information_run "$@"
fi
if [ "$ACTION" = results ]; then
    exec "$PY" -m srgc_research.dispatch.information_results "$@"
fi
if [ "$ACTION" = status ] && { [ "$#" -eq 2 ] || { [ "$#" -eq 3 ] && [ "$3" = --json ]; }; }; then
    exec "$PY" -m srgc_research.dispatch.information_status "$@"
fi
exec "$PY" -m srgc_research.information_cli "$@"
