#!/usr/bin/env bash
# Compute-cost accounting from what is already on disk (CPU, no GPU):
#
#   bash scripts/run_cost_accounting.sh
#
# E5 arms (training, pilot, evaluation, benchmark GPU-seconds), the
# reliability-logging overhead (rlog random arm against the benchmark random
# arm), and the matrix points' stage times with per-prompt scoring costs.
# Writes $OM_WORK/exports/cost-accounting-<UTC>.{txt,json,csv}.
set -uo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
export OM_ONLINE=0 CUDA_VISIBLE_DEVICES=""
source scripts/setup_env.sh >/dev/null 2>&1
PY="$VENV_DIR/bin/python"; [ -x "$PY" ] || PY=python3
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
TAG=${OM_OLMO3_MODEL_TAG:-olmo3-1025-7b-base-rlzero-grpo-h100-v2}
om_path ROOT OM_OLMO3_ROOT "$OM_WORK/runs/$TAG"
mkdir -p "$OM_WORK/exports"
prefix="$OM_WORK/exports/cost-accounting-$(date -u +%Y%m%dT%H%M%SZ)"
{
  echo "# cost accounting $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) code=$(git rev-parse --short HEAD 2>/dev/null)"
  "$PY" src/cost_accounting.py --work "$OM_WORK" --matrix "$ROOT" --out "$prefix"
} 2>&1 | tee "$prefix.txt"
statuses=("${PIPESTATUS[@]}")
echo "[cost] export written: $prefix.txt (plus .json, .csv)"
for status in "${statuses[@]}"; do [ "$status" -eq 0 ] || exit "$status"; done
