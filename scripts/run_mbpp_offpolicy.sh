#!/usr/bin/env bash
# Figure 2 follow-up: reuse MBPP policies/responses; never train or generate.
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
MODE=${1:-run}
case "$MODE" in
  run|status|results) ;;
  -h|--help)
    echo 'usage: bash scripts/run_mbpp_offpolicy.sh [run|status|results]'
    exit 0 ;;
  *) echo '[mbpp-offpolicy] expected run, status, or results' >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { echo '[mbpp-offpolicy] no additional options required' >&2; exit 2; }
export OM_ONLINE=0
source scripts/setup_env.sh >/dev/null 2>&1
PY=${VENV_DIR}/bin/python
[ -x "$PY" ] || PY=python3
TAG=${OM_OLMO3_MODEL_TAG:-olmo3-1025-7b-base-rlzero-grpo-h100-v2}
om_path ROOT OM_OLMO3_ROOT "$OM_WORK/runs/$TAG"
export PYTHONDONTWRITEBYTECODE=1
if [ "$MODE" != run ]; then
  exec env CUDA_VISIBLE_DEVICES='' "$PY" src/mbpp_offpolicy_followup.py "$MODE" --root "$ROOT" --tag "$TAG"
fi
env CUDA_VISIBLE_DEVICES='' "$PY" src/mbpp_offpolicy_followup.py prepare --root "$ROOT" --tag "$TAG"
if env CUDA_VISIBLE_DEVICES='' "$PY" src/mbpp_offpolicy_followup.py status --root "$ROOT" --tag "$TAG"; then
  exec env CUDA_VISIBLE_DEVICES='' "$PY" src/mbpp_offpolicy_followup.py results --root "$ROOT" --tag "$TAG"
fi
# Fixed scope matches the MATH off-policy calibration: 3 seeds x 2 checkpoints.
export E5_SEEDS='0 1 2' STALE_CHECK_FULL=4
unset OM_ATTN OM_LORA_TARGETS OM_PROMPT_FORMAT
rc=0
for drift in d0 d400; do
  bash scripts/run_stale_splithalf.sh mbpp "$drift" || { rc=$?; break; }
done
env CUDA_VISIBLE_DEVICES='' "$PY" src/mbpp_offpolicy_followup.py results --root "$ROOT" --tag "$TAG" || rc=$?
exit "$rc"
