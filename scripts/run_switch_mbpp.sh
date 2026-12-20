#!/usr/bin/env bash
# MBPP (code) variant of the selection-switch experiment: the same protocol on
# the OLMo MBPP matrix family (512-prompt pool, top 10% = 51, execution-verified
# rewards): five on-policy-gradient-selected prefixes, 18 development and 30
# held-out continuations, one budget per branch derived from the MBPP seed-0
# d100 update timings, an independent MBPP test set disjoint from the runs'
# prompts. Its own root, ledgers, gate and status; the MoPPS pass is skipped.
#
#   bash scripts/run_switch_mbpp.sh          prepare on first use, then run
#   bash scripts/run_switch_mbpp.sh status
set -euo pipefail
cd "$(dirname "$0")/.."
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
om_path WORK OM_WORK "/group-volume/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
om_path SWITCH_ROOT SWITCH_MBPP_ROOT "$WORK/runs/selection-switch-mbpp-v1"; export SWITCH_ROOT
export SWITCH_DATASET=mbpp
export EXPERIMENTS_SKIP_MOPPS=1
exec bash scripts/run_selection_switch.sh "$@"
