#!/bin/sh
# Run the same command on each allocated four-H100 node; queues lease tasks.
set -eu
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
[ "$#" -gt 0 ] || set -- all
if [ "${1:-}" = status ] || [ "${1:-}" = results ]; then
    ACTION=$1
    shift
    set -- all "$ACTION" "$@"
fi
# Keep default-action option forms on the same route as an explicit run.
case "${1:-}" in
    --help|-h) set -- all run "$@" ;;
    -*) set -- all "$@" ;;
esac
case "${1:-}:${2:-}" in
    all:-*|math:-*|mbpp:-*)
        DATASET=$1
        shift
        set -- "$DATASET" run "$@" ;;
esac
if [ "${2:-}" = results ]; then
    export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    exec python3 -m srgc_research.dispatch.model_results qwen35 "$@"
fi
om_path WORK OM_WORK "${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
case "${1:-}" in
    math|all) EXPLICIT=${PAIR_PYTHON:-} ;;
    mbpp) EXPLICIT=${SWITCH_PYTHON:-} ;;
    *) EXPLICIT= ;;
esac
# Match the OLMo launcher. An explicit Qwen override remains available for
# resuming an already recorded run, but a separate environment is not required.
EXPLICIT=${QWEN_PYTHON:-$EXPLICIT}
PY=${EXPLICIT:-${VENV_DIR:-$WORK/.venv-cu126}/bin/python}
if ! command -v "$PY" >/dev/null 2>&1; then
    [ -z "$EXPLICIT" ] || { printf 'Python not found: %s\n' "$PY" >&2; exit 2; }
    PY=python3
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OPENBLAS_DEFAULT_NUM_THREADS=1 GOTO_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
export OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Training commands share one model queue; read-only/control actions stay model-specific.
for SRGC_ARGUMENT in "$@"; do
    case "$SRGC_ARGUMENT" in --help|-h) SRGC_MODEL_CHAIN=0 ;; esac
done
if [ "${SRGC_MODEL_CHAIN:-1}" = 1 ] && [ "${SRGC_MODEL_CHAIN_CHILD:-0}" != 1 ]; then
    case "${1:-}:${2:-run}" in
        all:run|math:run|mbpp:run|all:resume|math:resume|mbpp:resume)
            exec "$PY" -m srgc_research.dispatch.model_chain --start qwen35 "$@" ;;
    esac
fi
if [ "$#" -eq 1 ]; then
    exec "$PY" -m srgc_research.dispatch.qwen_run "$@"
fi
if [ "${2:-}" = status ]; then
    exec "$PY" -m srgc_research.dispatch.qwen_status "$@"
fi
if [ "${2:-}" = run ]; then
    exec "$PY" -m srgc_research.dispatch.qwen_run "$@"
fi
exec "$PY" scripts/srgc_qwen35_diagnostics.py "$@"
