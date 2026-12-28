#!/bin/sh
# V9 key results as one text file, no arguments: sh v9/run.sh report
#   -> $WORK/v9-export/v9-results-<node>-<time>.txt (+ .sha256)
# and a short copy <same name>-short.txt (60 KB at most) to paste into Overleaf (scripts/short_report.py)
# Runs `sh v9/run.sh collect` first, then writes: node, time, code commit, collect exit code, the status screen,
# every unfinished task with its start count, saved update, failure record, last 50 lines of its worker log and the
# end of its rank stack dumps (at most 30 tasks in full, the others one line each; v9lib/unfinished.py),
# and every file of $V9_ROOT/paper (tables as .txt, results.json, .csv, .dat, .json), text only, no LaTeX;
# each under a header line. No .tex is made on the cluster: on the PC, python3 v9/make_tex.py <this file> <out dir>
#   ===== FILE paper/<name> bytes=<n> sha256=<hash> =====
# No checkpoints and no raw records. A failed collect still writes the file (with the previous paper/ outputs).
set -u
export PYTHONDONTWRITEBYTECODE=1
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$HERE/.." && pwd)
WORK=${OM_WORK:-${GROUP_VOLUME:-/group-volume}/${OM_USER:-minsoo3.kim}/offpolicy-misranking}
V9=${V9_ROOT:-$WORK/v9}
HOST=$(hostname 2>/dev/null || echo node)
OUTDIR=${V9_EXPORT_OUT:-$WORK/v9-export}
mkdir -p "$OUTDIR" 2>/dev/null || { OUTDIR=$HOME/v9-export; mkdir -p "$OUTDIR"; }
OUT="$OUTDIR/v9-results-$HOST-$(date +%Y%m%d-%H%M%S).txt"
[ -d "$V9" ] || { echo "[v9-text] no V9 results yet at $V9 (nothing to export; start: sh v9/run.sh)"; exit 0; }
echo "[v9-text] collect ..."
LOG="$OUT.collect.log"
sh "$HERE/run.sh" collect > "$LOG" 2>&1
CRC=$?
{
    echo "===== V9 RESULTS host=$HOST at=$(date '+%Y-%m-%d %H:%M:%S %Z') v9_root=$V9"
    echo "code=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown) collect_exit=$CRC"
    echo "===== COLLECT LOG (last 40 lines) ====="
    tail -40 "$LOG"
    echo "===== STATUS ====="
    sh "$HERE/run.sh" status 2>&1
    echo "===== PROGRESS ====="   # read on the PC by scripts/progress.py import
    cat "$V9/progress/lines.txt" 2>/dev/null || echo "(no progress record)"
    echo "===== UNFINISHED TASKS (starts, saved update, failure record, last 50 log lines, rank stacks) ====="
    sh "$HERE/run.sh" status --unfinished 2>&1 || echo "[v9-text] the unfinished-task section failed (exit $?)"
    for f in "$V9"/paper/*; do
        [ -f "$f" ] || continue
        n=$(basename "$f")
        echo "===== FILE paper/$n bytes=$(wc -c < "$f" | tr -d ' ') sha256=$(sha256sum "$f" | cut -d' ' -f1) ====="
        cat "$f"
        echo
    done
    echo "===== END ====="
} > "$OUT"
rm -f "$LOG"
(cd "$OUTDIR" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
echo "[v9-text] collect exit=$CRC"
echo "[v9-text] file: $OUT ($(du -h "$OUT" | cut -f1))"
echo "[v9-text] $(python3 "$REPO/scripts/short_report.py" "$OUT" || echo "(no short copy; the full file is complete)")"
[ "$CRC" -eq 0 ] || { echo "[v9-text] collect failed, the file holds the previous tables"; exit 1; }
echo "[v9-text] ok"
