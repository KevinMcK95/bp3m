#!/bin/bash
# 11-06: DP2 MegaCam extraction = the GD-1 recipe (gd1/scripts/run_lanes.sh -> cfht_sextractor/scripts/run_frame.sh, defaults) on
# dp2_dl_order.txt in NL lanes of NJ CCD jobs, niced.  Each lane waits for its frame's download; a frame the downloader logged as
# FAIL is skipped (logged) instead of waiting forever.  Output out/<field>/<expnum>.cat.ldac (+ .psf, .psfex.csv, .log).
# M67 (744 frames) and COSMOS (888) are processed in their own directories (gd1 w4 lanes / cosmos) and read from there.
S=$(cd "$(dirname "$0")" && pwd); . "$S/../../common/paths.sh"   # S = this script's dir (code)
WD=$(gt_work_root cfht_sextractor/dp2) || exit $?; mkdir -p "$WD"; cd "$WD" || exit 1; echo $$ > lanes.pid   # work dir $GROUND_WORK_ROOT/cfht_sextractor/dp2
gt_sextr_path                      # sex / psfex from $SEXTR_BIN (default $CONDA_PREFIX/bin)
NL=${1:-2}; NJ=${2:-8}; LIST=${LIST:-dp2_dl_order.txt}; n=$(grep -c . $LIST)
lane() {
  local L=$1 i=0 ok=0
  awk -v L="$L" -v NL="$NL" '(NR-1)%NL==L' $LIST | while read -r g e; do
    i=$((i+1)); f=data/$g/$e.fits.fz
    until [ -s "$f" ]; do
      if grep -q " FAIL $e " dl_stream*.log 2>/dev/null; then echo "$(date '+%F %T') lane$L [$i] $e download FAILED -> skipped"; continue 2; fi
      sleep 20
    done
    if [ -s "out/$g/$e.cat.ldac" ]; then echo "$(date '+%F %T') lane$L $e skip"; continue; fi
    if nice -n 10 "$S/../scripts/run_frame.sh" "$f" "out/$g" "$NJ" > /dev/null 2>&1; then
      ok=$((ok+1)); echo "$(date '+%F %T') lane$L [$i] $e ok $(grep MERGED out/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out/$g/$e.log | cut -d' ' -f3-) lane_success=$ok/$i (total frames $n)"
    else echo "$(date '+%F %T') lane$L [$i] $e FAILED lane_success=$ok/$i"; fi
  done
}
for L in $(seq 0 $((NL-1))); do lane $L & done
wait; echo "$(date '+%F %T') ALL LANES DONE"
