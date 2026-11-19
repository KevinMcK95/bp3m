#!/bin/bash
# 11-06: MegaCam extraction lanes with ATOMIC per-frame claims, so any number of runners / lanes can share one list (the GD-1 / DP2
# lane scripts split the list by lane index and would collide if a second runner were started).  Recipe unchanged:
# cfht_sextractor/scripts/run_frame.sh (defaults), niced.  A frame is claimed by mkdir out/<g>/.claim_<e>; a claim with no finished
# catalogue whose owner pid is gone is stale and is re-claimed; a frame whose download is logged FAIL is skipped.
# Usage: run_lanes_locked.sh <dir> <list> <NL> <NJ> '<download-log glob>'   (dir = the data/ out/ parent; list lines "<g> <expnum>")
D=$1; LIST=$2; NL=${3:-2}; NJ=${4:-8}; DLG=$5
S=$(cd "$(dirname "$0")" 2>/dev/null; pwd); R=$S          # R = this scripts/ dir (run_frame.sh next to this script)
. "$S/../../common/paths.sh"; gt_guard_output "$D"; gt_sextr_path   # <dir> is written (out/, claims); sex / psfex from $SEXTR_BIN
cd "$D" || exit 1
n=$(grep -c . "$LIST")
claim() {    # $1 = g, $2 = e; 0 = claimed by this lane
  local c=out/$1/.claim_$2; mkdir -p "out/$1"
  if mkdir "$c" 2>/dev/null; then echo $BASHPID > "$c/pid"; return 0; fi
  local p; p=$(cat "$c/pid" 2>/dev/null)
  if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null && [ ! -s "out/$1/$2.cat.ldac" ]; then rm -rf "$c" && mkdir "$c" 2>/dev/null && { echo $BASHPID > "$c/pid"; return 0; }; fi
  return 1
}
lane() {
  local L=$1 i=0 ok=0
  while read -r g e; do
    i=$((i+1)); f=data/$g/$e.fits.fz
    [ -s "out/$g/$e.cat.ldac" ] && continue
    claim "$g" "$e" || continue
    until [ -s "$f" ]; do
      if [ -n "$DLG" ] && grep -q " FAIL $e " $DLG 2>/dev/null; then echo "$(date '+%F %T') lane$L [$i] $e download FAILED -> skipped"; continue 2; fi
      sleep 20
    done
    if nice -n 10 $R/run_frame.sh "$f" "out/$g" "$NJ" > /dev/null 2>&1; then
      ok=$((ok+1)); echo "$(date '+%F %T') lane$L [$i/$n] $e ok $(grep MERGED out/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out/$g/$e.log | cut -d' ' -f3-) lane_success=$ok"
    else echo "$(date '+%F %T') lane$L [$i/$n] $e FAILED lane_success=$ok"; fi
  done < "$LIST"
}
for L in $(seq 0 $((NL-1))); do lane $L & sleep 2; done
wait; echo "$(date '+%F %T') ALL LANES DONE ($D)"
