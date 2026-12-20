# shellcheck shell=sh
# Sourced by v9/run.sh after it sets WORK (space-cloud-dev R7, precheck C7). Safe for nodes already running V9:
# it never moves a working HOME or TMPDIR (the HF cache under ~/.cache and ~/.gitconfig stay where the live workers use them).
#  - WORK outside the group volume is refused (set OM_ALLOW_ANY_WORK=1 for a test copy).
#  - runs/ in the checkout must not be a real directory holding results: V9 writes only $WORK/v9 (warning, not a stop).
#  - HOME or TMPDIR that is missing or not writable moves to $WORK/runtime/<user>/<host>/{home,tmp}.
OM_GV=/group-volume
if [ -n "${GROUP_VOLUME:-}" ]; then OM_GV=$GROUP_VOLUME; fi
case "$WORK" in
  "$OM_GV"/*) ;;
  *) [ "${OM_ALLOW_ANY_WORK:-0}" = 1 ] || { echo "refusing WORK=$WORK: outputs must live under $OM_GV (OM_ALLOW_ANY_WORK=1 for a test copy)" >&2; exit 2; } ;;
esac
OM_CHECKOUT=$(CDPATH= cd -- "$HERE/.." && pwd)
if [ -e "$OM_CHECKOUT/runs" ] && [ ! -L "$OM_CHECKOUT/runs" ]; then
  echo "warning: $OM_CHECKOUT/runs is a real directory; V9 results live only in $WORK/v9" >&2
fi
OM_RT=$WORK/runtime/$(id -un)/$(hostname -s 2>/dev/null || echo node)
if [ -z "${HOME:-}" ] || [ ! -d "$HOME" ] || [ ! -w "$HOME" ]; then
  mkdir -p "$OM_RT/home" && export HOME="$OM_RT/home"
  echo "HOME was not writable; HOME=$HOME" >&2
fi
if [ -n "${TMPDIR:-}" ] && { [ ! -d "$TMPDIR" ] || [ ! -w "$TMPDIR" ]; }; then
  mkdir -p "$OM_RT/tmp" && export TMPDIR="$OM_RT/tmp"
  echo "TMPDIR was not writable; TMPDIR=$TMPDIR" >&2
fi
