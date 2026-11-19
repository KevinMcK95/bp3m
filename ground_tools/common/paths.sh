# ground_tools/common/paths.sh -- bash twin of paths.py.  Source it:  . "$(dirname "$0")/../../common/paths.sh"
#   GROUND_DATA_ROOT  read-only input root (default /bootes_raid6/users/kmckinnon/bp3m)
#   GROUND_WORK_ROOT  output root, REQUIRED by every script that writes (no default)
#   SEXTR_BIN         dir with sex / psfex (default $CONDA_PREFIX/bin)
# Functions:
#   gt_data_root            print the input root
#   gt_work_root [sub]      print $GROUND_WORK_ROOT[/sub]; exit 2 if unset; guarded
#   gt_guard_output <path>  exit 3 if <path> resolves into kmckinnon's trees and the user is not jupyter-kmckinnon
#   gt_sextr_path           prepend $SEXTR_BIN (or $CONDA_PREFIX/bin) to PATH
GT_DEFAULT_DATA_ROOT=/bootes_raid6/users/kmckinnon/bp3m                 # read-only default input root
GT_PROTECTED_OWNER=jupyter-kmckinnon                                    # guard constant
GT_PROTECTED_ROOTS="/bootes_raid6/users/kmckinnon /home/jupyter-kmckinnon"  # guard constants

gt_data_root() { echo "${GROUND_DATA_ROOT:-$GT_DEFAULT_DATA_ROOT}"; }

gt_user() { id -un; }

gt_is_protected() {
  local p="$1" c r rr
  local cands="$(realpath -m -s -- "$p" 2>/dev/null) $(realpath -m -- "$p" 2>/dev/null)"
  for r in $GT_PROTECTED_ROOTS; do
    for rr in "$r" "$(realpath -m -- "$r" 2>/dev/null)"; do
      [ -n "$rr" ] || continue
      for c in $cands; do
        case "$c/" in "$rr"/*) return 0 ;; esac
      done
    done
  done
  return 1
}

gt_guard_output() {
  local u="${GT_USER_OVERRIDE:-$(gt_user)}"
  if [ "$u" != "$GT_PROTECTED_OWNER" ] && gt_is_protected "$1"; then
    echo "refusing to write to $1: it is inside kmckinnon's tree ($GT_PROTECTED_ROOTS). Use an output dir of your own (GROUND_WORK_ROOT)." >&2
    exit 3
  fi
}

gt_work_root() {
  if [ -z "${GROUND_WORK_ROOT:-}" ]; then
    echo "GROUND_WORK_ROOT is not set. It is the output root of the ground tools and has no default; e.g. export GROUND_WORK_ROOT=/bootes_raid6/users/\$USER/cfht_work" >&2
    exit 2
  fi
  local p="$GROUND_WORK_ROOT${1:+/$1}"
  gt_guard_output "$p"
  echo "$p"
}

gt_sextr_path() {
  local b="${SEXTR_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin}}"
  [ -n "$b" ] && export PATH="$b:$PATH"
  return 0
}
