#!/bin/sh
# V9 (ICML 2027) experiments. Same command on every 4xH100 node, no arguments:
#   sh v9/run.sh            freeze-tau -> x1 -> e1 -> e2 -> e3 -> e5 -> e4 -> x2 -> x5 -> x3 -> x4 -> x8 -> x9 -> x10 -> x11 -> x12 -> x13 -> x14 -> x15 -> x16 -> x17 -> x21 -> x19 -> x20 -> x23 -> x24 -> x25 -> x26 -> x27 -> x28 -> f1 -> f2 -> f3 -> f4 -> f5 -> f6 -> f7 -> f8 -> f9 -> f10 -> f11 -> f12 -> f13 -> f14 -> f15 -> f16 -> f17 -> f18 -> f19 -> collect
#   sh v9/run.sh status     needs attention, nodes line, stage table, summary box last (--full: every section; --watch)
#   sh v9/run.sh <stage>    one stage: freeze-tau | x1 | e1 | e2 | e3 | e5 | e4 | x2 | x3 | x4 | x5 | x8 | x9 | x10 | x11 | x12 | x13 | x14 | x15 | x16 | x17 | x21 | x19 | x20 | x23 | x24 | x25 | x26 | x27 | x28 | f1 | f2 | f3 | f4 | f5 | f6 | f7 | f8 | f9 | f10 | f11 | f12 | f13 | f14 | f15 | f16 | f17 | f18 | f19 | collect
#   sh v9/run.sh report     results as one text file (runs collect first): $WORK/v9-export/v9-results-<node>-<time>.txt
#   sh v9/run.sh retry-failed   clear the failure count of stopped tasks (they also restart by themselves, 3 times)
# V8 results are read from $WORK/v8 (never written); V9 writes only to $WORK/v9.
# Tasks are leased per node, finished work is skipped, a stopped run resumes from its latest.pt.
# The worker writes to its log file and this command shows it (v9/v9lib/node.py): Ctrl-C stops the worker, a closed terminal
# does not. The same command on a node whose worker still runs shows that worker instead of starting a second one.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OM_ORIGIN="${OM_ORIGIN-${OM_WORK:+OM_WORK }${OM_USER:+OM_USER }${V8_ROOT:+V8_ROOT }${V9_ROOT:+V9_ROOT }}"   # report calls this file again
WORK=${OM_WORK:-${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking}
export OM_WORK="$WORK"
. "$HERE/../scripts/v9_cluster_env.sh"   # group-volume check, runs/ warning, HOME/TMPDIR only if not writable
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export TOKENIZERS_PARALLELISM=false HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Worker interpreter: the existing SRGC venv (same default as the V8 launchers); GPU children use the
# cohort's own interpreter (PAIR_PYTHON / SWITCH_PYTHON / QWEN_PYTHON / V8_PYTHON_<COHORT>).
PY=${V9_PYTHON:-${V8_PYTHON:-${VENV_DIR:-$WORK/.venv-cu126}/bin/python}}
unset V9_NO_VENV
if ! command -v "$PY" >/dev/null 2>&1; then
  # status, report and collect need no torch. A worker under python3 takes only cohorts with an interpreter of their own.
  echo "[v9] no Python at $PY; python3 of the system runs this command" >&2
  export V9_NO_VENV="$PY"; PY=python3
fi
if [ "${1:-}" = report ]; then exec sh "$HERE/export_text.sh"; fi
cd "$HERE"
case "${1:-all}" in
  times) exec "$PY" -c "from v9lib import gpu_time, operations; print('\n'.join(gpu_time.table(operations.time_rows())))" ;;   # part of the report
  rescore-code) exec "$PY" -c "from v9lib import rescore_code; print(rescore_code.run())" ;;   # started by report
  status|collect|freeze-tau|retry-failed|help|-h|--help) exec "$PY" -m v9lib.orchestrate "$@" ;;
esac
export V9_PYTHON="$PY"
exec "$PY" -m v9lib.node "$@"
