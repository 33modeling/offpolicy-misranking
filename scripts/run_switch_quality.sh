#!/usr/bin/env bash
# Separate-selection-cost variant: the same five certified prefixes, the same
# 15 states and evaluation set, and the same on-policy gradient selector as in
# the primary run. Selection uses the reporting ledger outside the branch
# allocation; it is not free and equal completed update counts are not guaranteed.
# The comparison measures how on-policy-selected data learns per update, and the
# convergence gate learns at which states that advantage still saves updates.
# Scoring cost is recorded, reported, and subtracted from the gate label in update
# units (not from the training allocation). Own root, labels,
# gate and ledgers; the MoPPS pass is skipped. Same modes as the switch launcher.
#
#   bash scripts/run_switch_quality.sh          prepare on first use, then run
#   bash scripts/run_switch_quality.sh status
#   bash scripts/run_switch_quality.sh pilot    held-out on-policy vs random only
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
om_path WORK OM_WORK "/group-volume/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
om_path SWITCH_ROOT SWITCH_QUALITY_ROOT "$WORK/runs/selection-switch-quality-v1"; export SWITCH_ROOT
export SWITCH_PREFIX_SOURCE=${SWITCH_PREFIX_SOURCE:-$WORK/runs/selection-switch-v1}
export SWITCH_SELECTOR=fresh_r
export SWITCH_ACCOUNTING=matched
export SWITCH_GATE=${SWITCH_GATE:-convergence}
export EXPERIMENTS_SKIP_MOPPS=1
if [ "${1:-run}" = pilot ]; then
  export SWITCH_ONLY_SEEDS=3,4 SWITCH_ONLY_ARMS=selection_full,random_full
  shift
  set -- run "$@"
fi
exec bash scripts/run_selection_switch.sh "$@"
