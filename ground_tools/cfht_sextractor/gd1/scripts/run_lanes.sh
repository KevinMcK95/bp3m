#!/bin/bash
# Process ${LIST:-frames_list.txt} in NL lanes of NJ CCD jobs each (default 2 x 8 = 16 concurrent single-thread jobs).
# Each lane waits for its frame's download to finish. Log: time lane [idx/n] frame objects timing success.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
NL=${1:-2}; NJ=${2:-8}
n=$(grep -c . ${LIST:-frames_list.txt})
lane() {
  local L=$1 i=0 ok=0
  awk -v L="$L" -v NL="$NL" '(NR-1)%NL==L' ${LIST:-frames_list.txt} | while read -r g e; do
    i=$((i+1)); f=data/$g/$e.fits.fz
    until [ -s "$f" ]; do sleep 20; done
    if [ -s "out/$g/$e.cat.ldac" ]; then echo "$(date '+%F %T') lane$L $e skip"; continue; fi
    if nice -n 10 $SD/../../scripts/run_frame.sh "$f" "out/$g" "$NJ" > /dev/null 2>&1; then
      ok=$((ok+1)); echo "$(date '+%F %T') lane$L [$i] $e ok $(grep MERGED out/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out/$g/$e.log | cut -d' ' -f3-) lane_success=$ok/$i (total frames $n)"
    else echo "$(date '+%F %T') lane$L [$i] $e FAILED lane_success=$ok/$i"; fi
  done
}
for L in $(seq 0 $((NL-1))); do lane $L & done
wait; echo "$(date '+%F %T') ALL LANES DONE"
