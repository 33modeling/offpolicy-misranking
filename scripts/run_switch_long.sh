#!/usr/bin/env bash
# Longer-horizon variant of the selection-switch experiment: the same five
# certified prefixes and the same 15 states, with three times the continuation
# allocation (87,120 GPU-seconds, a 300-update equivalent) so that fresh
# gradient scoring is a smaller share of each branch. Its own root, ledgers,
# development labels and gate. One node launcher per node; the MoPPS pass is
# skipped. Same modes as run_selection_switch.sh (run|stop|status|why|waive|...).
#
#   bash scripts/run_switch_long.sh          prepare on first use, then run
#   bash scripts/run_switch_long.sh status
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
om_path WORK OM_WORK "/group-volume/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
om_path SWITCH_ROOT SWITCH_LONG_ROOT "$WORK/runs/selection-switch-long-v1"; export SWITCH_ROOT
export SWITCH_PREFIX_SOURCE=${SWITCH_PREFIX_SOURCE:-$WORK/runs/selection-switch-v1}
export SWITCH_BUDGET_GPU_SECONDS=${SWITCH_BUDGET_GPU_SECONDS:-87120}
export EXPERIMENTS_SKIP_MOPPS=1
exec bash scripts/run_selection_switch.sh "$@"
