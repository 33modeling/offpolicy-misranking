#!/usr/bin/env bash
# Cached-difficulty variant of the selection-switch experiment: the same five
# certified prefixes, the same 15 states and the same 29,040 GPU-second
# allocation, but the selection arms rank the pool from the pre-continuation
# reward cache (the 10% of the pool closest to a 0.5 cached success rate) instead of
# rescoring with fresh responses and gradients. Selection then costs a metered
# read, so the arms complete about as many updates as random and the gate's
# decision rests on the per-update gain alone. Its own root, ledgers,
# development labels and gate. One node launcher per node; the MoPPS pass is
# skipped. Same modes as run_selection_switch.sh (run|stop|status|why|waive|...).
#
#   bash scripts/run_switch_difficulty.sh          prepare on first use, then run
#   bash scripts/run_switch_difficulty.sh status
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
om_path WORK OM_WORK "/group-volume/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
om_path SWITCH_ROOT SWITCH_DIFFICULTY_ROOT "$WORK/runs/selection-switch-difficulty-v1"; export SWITCH_ROOT
export SWITCH_PREFIX_SOURCE=${SWITCH_PREFIX_SOURCE:-$WORK/runs/selection-switch-v1}
export SWITCH_SELECTOR=difficulty
# Convergence gate: every branch also evaluates held-out reward at three archived
# checkpoints (SWITCH_CURVE_POINTS, SWITCH_CURVE_K responses per question) and the
# gate selects when selection reaches the common target reward with fewer updates
# than random after paying its scoring cost in update units.
export SWITCH_GATE=${SWITCH_GATE:-convergence}
export EXPERIMENTS_SKIP_MOPPS=1
# "pilot": only the six held-out selection_full and random_full branches, to see
# whether the cached selector beats random anywhere before the full 48 run.
if [ "${1:-run}" = pilot ]; then
  export SWITCH_ONLY_SEEDS=3,4 SWITCH_ONLY_ARMS=selection_full,random_full
  shift
  set -- run "$@"
fi
exec bash scripts/run_selection_switch.sh "$@"
