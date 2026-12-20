#!/bin/sh
# Same command on each four-GPU node: local weights, shared queues, resume first.
set -eu
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
if [ "${SRGC_GEMMA_LEGACY_PROTOCOL:-0}" = 1 ]; then
    export SRGC_GEMMA_IT_PROTOCOL=0
    export SRGC_GEMMA_TEXT_PROTOCOL=0
else
    export SRGC_GEMMA_IT_PROTOCOL=${SRGC_GEMMA_IT_PROTOCOL:-1}
    export SRGC_GEMMA_TEXT_PROTOCOL=${SRGC_GEMMA_TEXT_PROTOCOL:-1}
fi
export SRGC_GEMMA_CACHE_FIRST=${SRGC_GEMMA_CACHE_FIRST:-1}
[ "$#" -gt 0 ] || set -- all
if [ "${1:-}" = status ] || [ "${1:-}" = results ] || [ "${1:-}" = audit ] || [ "${1:-}" = stop ] || [ "${1:-}" = resume ] || [ "${1:-}" = prepare ] || [ "${1:-}" = doctor ] || [ "${1:-}" = preflight ] || [ "${1:-}" = reset ]; then
    ACTION=$1
    shift
    set -- all "$ACTION" "$@"
fi
# The Python CLI permits an omitted dataset/action before options. Normalize
# those forms before selecting the model-chain or model-specific entry point.
case "${1:-}" in
    --help|-h) ;;
    -*) set -- all "$@" ;;
esac
case "${1:-}:${2:-}" in
    all:-*|math:-*|mbpp:-*)
        DATASET=$1
        shift
        set -- "$DATASET" run "$@" ;;
esac
for GEMMA_ARGUMENT in "$@"; do
    case "$GEMMA_ARGUMENT" in
    --help|-h)
        SRGC_MODEL_CHAIN=0
        export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
        if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" = 1 ]; then
            exec python3 -m srgc_research.dispatch.gemma_it_run "$@"
        fi
        if [ "${SRGC_GEMMA_TEXT_PROTOCOL:-0}" = 1 ] && [ "${2:-}" != audit ]; then
            exec python3 -m srgc_research.dispatch.gemma_text_run "$@"
        fi ;;
    esac
done
if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" = 1 ]; then
    case "${2:-run}" in
        results|status)
            export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
            if [ "$2" = results ]; then
                exec python3 -m srgc_research.dispatch.model_results gemma4_it "$@"
            fi
            exec python3 -m srgc_research.dispatch.model_status gemma4_it "$@" ;;
        stop)
            export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
            exec python3 -m srgc_research.dispatch.gemma_it_run "$@" ;;
    esac
fi
if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" != 1 ] && [ "${SRGC_GEMMA_TEXT_PROTOCOL:-0}" = 1 ]; then
    case "${2:-run}" in
        results|status)
            export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
            if [ "$2" = results ]; then
                exec python3 -m srgc_research.dispatch.model_results gemma4_text "$@"
            fi
            exec python3 -m srgc_research.dispatch.model_status gemma4_text "$@" ;;
        stop)
            export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
            exec python3 -m srgc_research.dispatch.gemma_text_run "$@" ;;
    esac
fi
if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" != 1 ] && [ "${2:-}" = results ]; then
    export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    exec python3 -m srgc_research.dispatch.model_results gemma4 "$@"
fi
om_path WORK OM_WORK "${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
case "${1:-}" in
    math|all) EXPLICIT=${PAIR_PYTHON:-} ;;
    mbpp) EXPLICIT=${SWITCH_PYTHON:-} ;;
    *) EXPLICIT= ;;
esac
EXPLICIT=${GEMMA_PYTHON:-$EXPLICIT}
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
if [ "${2:-}" = audit ]; then
    export CUDA_VISIBLE_DEVICES=""
    AUDIT_DATASET=$1
    shift 2
    if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" = 1 ]; then
        exec "$PY" -m srgc_research.dispatch.gemma4_it.audit "$AUDIT_DATASET" "$@"
    fi
    exec "$PY" -m srgc_research.dispatch.gemma_initial_audit "$AUDIT_DATASET" "$@"
fi
# Only Gemma remains (2026-10-31): run it directly by default. A direct worker
# waits in-process for work instead of exiting and being relaunched by the
# model chain. SRGC_MODEL_CHAIN=1 restores the shared model queue.
if [ "${SRGC_MODEL_CHAIN:-0}" = 1 ] && [ "${SRGC_MODEL_CHAIN_CHILD:-0}" != 1 ]; then
    case "${1:-}:${2:-run}" in
        all:run|math:run|mbpp:run|all:resume|math:resume|mbpp:resume)
            exec "$PY" -m srgc_research.dispatch.model_chain --start gemma4 "$@" ;;
    esac
fi
if [ "${SRGC_GEMMA_IT_PROTOCOL:-0}" = 1 ]; then
    case "${SRGC_MODEL_CHAIN_CHILD:-0}:${2:-run}" in
        0:run|0:resume)
            # Without the chain nothing relaunches a worker that exits on an
            # admission or GPU error, so restart it here. 0 means complete or
            # stopped; 130/143 mean interrupted. A resume clears stops only once.
            while :; do
                code=0
                "$PY" -m srgc_research.dispatch.gemma_it_run "$@" || code=$?
                case "$code" in 0|130|143) exit "$code" ;; esac
                printf 'GEMMA worker exited %s; restarting in %ss (Ctrl+C stops)\n' "$code" "${SRGC_GEMMA_RESTART_SECONDS:-60}" >&2
                sleep "${SRGC_GEMMA_RESTART_SECONDS:-60}"
                if [ "${2:-run}" = resume ]; then
                    DATASET=$1
                    shift 2
                    set -- "$DATASET" run "$@"
                fi
            done ;;
    esac
    exec "$PY" -m srgc_research.dispatch.gemma_it_run "$@"
fi
if [ "${SRGC_GEMMA_TEXT_PROTOCOL:-0}" = 1 ]; then
    exec "$PY" -m srgc_research.dispatch.gemma_text_run "$@"
fi
exec "$PY" -m srgc_research.dispatch.gemma_run "$@"
