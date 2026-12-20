#!/bin/sh
# The command of this project. Every project uses the same path and the same words:
#   bash scripts/run.sh                 start on a node (the V9 queue)
#   bash scripts/run.sh status          progress
#   bash scripts/run.sh report          results as one text file
#   bash scripts/run.sh retry-failed    start stopped tasks again
# It runs v9/run.sh with the same arguments; `sh v9/run.sh` keeps working.
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec sh "$HERE/../v9/run.sh" "$@"
