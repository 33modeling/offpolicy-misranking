#!/bin/sh
# 학습 없이 V8 비용·예산 시점을 현재 코드로 다시 집계: sh scripts/v8_recount.sh -> 화면 + ~/v8-recount.txt
# 원래 결과(V8_ROOT)는 읽기만 하고, 새 집계는 ~/v8-recount/<cohort>/analysis 에 쓴다.
set -eu
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# om_path NAME VAR DEFAULT [cmd]: an overridable path resolved in one place; prints "NAME=<value> (from VAR|default)" on stderr
om_path() { eval "_omp_v=\${$2:-}"; if [ -n "$_omp_v" ]; then _omp_f=$2; else _omp_v=$3; _omp_f=default; fi
  if [ "${4:-}" = cmd ] && [ "$_omp_f" != default ] && [ ! -x "$_omp_v" ] && ! command -v "$_omp_v" >/dev/null 2>&1; then
    echo "refusing $2=$_omp_v: not an executable (unset $2 to use $3)" >&2; exit 2; fi
  eval "$1=\$_omp_v"; echo "$1=$_omp_v (from $_omp_f)" >&2; }
om_path WORK OM_WORK "${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking"
PY=${V8_PYTHON:-${PAIR_PYTHON:-${VENV_DIR:-$WORK/.venv-cu126}/bin/python}}
command -v "$PY" >/dev/null 2>&1 || PY=python3
om_path V8_CODE_ROOT V8_CODE_ROOT "$(CDPATH= cd -- "$HERE/.." && pwd)"; export V8_CODE_ROOT
exec "$PY" "$HERE/v8_recount.py" "$@"
