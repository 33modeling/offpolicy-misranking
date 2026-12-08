#!/bin/sh
# switch-v10 experiments (design: docs/SWITCH_V10_DESIGN.md). Same command on every 4xH100 node, no arguments:
#   git pull --ff-only && sh v10/run.sh          the V9 stages first, then v10-seeds -> v10-lr -> collect
#                                                (a node takes switch-v10 work only when no V9 task is ready; result files
#                                                in $WORK/v9/paper/v10_*)
#   sh v10/run.sh status                         the V9 status screen (V10 stages included)
#   sh v10/run.sh export                         collect + one text file with every result (sh v9/export_text.sh)
# Runs on the V9 infrastructure and root ($WORK/v9): same leases, resume from latest.pt, automatic retries.
# `sh v9/run.sh` also takes switch-v10 tasks after the V9 stages, so nodes on either command never duplicate work.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    "") exec sh "$HERE/../v9/run.sh" ;;   # all stages in priority order: V9 results come before switch-v10
    export) exec sh "$HERE/../v9/export_text.sh" ;;
    *) exec sh "$HERE/../v9/run.sh" "$@" ;;
esac
