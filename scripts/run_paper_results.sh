#!/usr/bin/env bash
# CPU-only current paper data, with one compact TXT per experiment root.
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
if [ "${1:-}" != results ]; then
  echo 'usage: bash scripts/run_paper_results.sh results rloo|pair|mbpp'; exit 2
fi
shift
KIND=${1:-}
[ "$#" -eq 0 ] || shift
om_path OM_WORK OM_WORK "/group-volume/${OM_USER:-minsoo3.kim}/offpolicy-misranking"; export OM_WORK
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
case "$KIND" in
  rloo) exec bash scripts/run_rloo.sh results "$@" ;;
  pair)
    PY=${PAIR_PYTHON:-${VENV_DIR:-$OM_WORK/.venv-cu126}/bin/python}
    [ -x "$PY" ] || PY=python3
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec "$PY" scripts/selector_pair_results.py \
      --root "${PAIR_ROOT:-$OM_WORK/runs/selector-pair-v1}" "$@" ;;
  mbpp)
    PY=${SWITCH_PYTHON:-${VENV_DIR:-$OM_WORK/.venv-cu126}/bin/python}
    [ -x "$PY" ] || PY=python3
    export EXPERIMENTS_MBPP_SUITE=all
    source scripts/_mbpp_experiments.sh
    mbpp_queue_init
    ROOT_ARGS=()
    while IFS= read -r root; do ROOT_ARGS+=(--root "$root"); done < <(mbpp_observation_roots)
    om_path REPAIR_ROOT MBPP_REPAIR_ROOT "$OM_WORK/runs/selection-switch-mbpp-quality-repair-v1"
    if [ -e "$REPAIR_ROOT" ] || [ -L "$REPAIR_ROOT" ]; then
      ROOT_ARGS+=(--repair-root "$REPAIR_ROOT")
    fi
    exec "$PY" scripts/mbpp_paper_results.py "${ROOT_ARGS[@]}" "$@" ;;
  *) echo 'usage: bash scripts/run_paper_results.sh results rloo|pair|mbpp'; exit 2 ;;
esac
