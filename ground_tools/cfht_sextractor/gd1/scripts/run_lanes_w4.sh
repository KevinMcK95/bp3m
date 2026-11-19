#!/bin/bash
# 11-10 copy of run_lanes.sh for the GD-1 wide-4 expansion (coverage_wide4/w4_dl_order.txt, downloaded 11-06 into data_w4/, never
# extracted).  Same recipe ($SD/../../scripts/run_frame.sh, niced); output out_w4/<role>/ (separate from out/, so existing GD-1 builds are
# unchanged).  A frame whose file is missing is logged and skipped (the download finished 11-06: "W4 DOWNLOAD DONE").
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
echo $$ > coverage_wide4/w4_lanes.pid
NL=${1:-2}; NJ=${2:-8}; LIST=coverage_wide4/w4_dl_order.txt; n=$(grep -c . $LIST)
lane() {
  local L=$1 i=0 ok=0
  awk -v L="$L" -v NL="$NL" '(NR-1)%NL==L' $LIST | while read -r g e; do
    i=$((i+1)); f=data_w4/$g/$e.fits.fz
    [ -s "$f" ] || { echo "$(date '+%F %T') lane$L [$i] $e not on disk -> skipped"; continue; }
    if [ -s "out_w4/$g/$e.cat.ldac" ] || [ -s "out/$g/$e.cat.ldac" ]; then echo "$(date '+%F %T') lane$L $e skip"; continue; fi
    mkdir -p out_w4/$g
    if nice -n 10 $SD/../../scripts/run_frame.sh "$f" "out_w4/$g" "$NJ" > /dev/null 2>&1; then
      ok=$((ok+1)); echo "$(date '+%F %T') lane$L [$i] $e ok $(grep MERGED out_w4/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out_w4/$g/$e.log | cut -d' ' -f3-) lane_success=$ok/$i (total frames $n)"
    else echo "$(date '+%F %T') lane$L [$i] $e FAILED lane_success=$ok/$i"; fi
  done
}
for L in $(seq 0 $((NL-1))); do lane $L & done
wait; echo "$(date '+%F %T') ALL LANES DONE"
