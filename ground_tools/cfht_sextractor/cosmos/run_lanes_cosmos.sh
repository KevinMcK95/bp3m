#!/bin/bash
# 11-06: COSMOS MegaCam extraction (the 888-frame validation subset) = the GD-1 recipe, as dp2/run_lanes_dp2.sh (copy): NL lanes of
# NJ CCD jobs, niced; a lane waits for its frame's download and skips a frame the downloader logged as FAIL.
# Output out/<role>/<expnum>.cat.ldac (+ .psf, .psfex.csv, .log).
cd "$(dirname "$0")"; echo $$ > lanes.pid
export PATH=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin:$PATH
NL=${1:-2}; NJ=${2:-8}; LIST=${LIST:-coverage/cosmos_dl_order.txt}; n=$(grep -c . $LIST)
lane() {
  local L=$1 i=0 ok=0
  awk -v L="$L" -v NL="$NL" '(NR-1)%NL==L' $LIST | while read -r g e; do
    i=$((i+1)); f=data/$g/$e.fits.fz
    until [ -s "$f" ]; do
      if grep -q " FAIL $e " coverage/cosmos_download*.log 2>/dev/null; then echo "$(date '+%F %T') lane$L [$i] $e download FAILED -> skipped"; continue 2; fi
      sleep 20
    done
    if [ -s "out/$g/$e.cat.ldac" ]; then echo "$(date '+%F %T') lane$L $e skip"; continue; fi
    if nice -n 10 ../scripts/run_frame.sh "$f" "out/$g" "$NJ" > /dev/null 2>&1; then
      ok=$((ok+1)); echo "$(date '+%F %T') lane$L [$i] $e ok $(grep MERGED out/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out/$g/$e.log | cut -d' ' -f3-) lane_success=$ok/$i (total frames $n)"
    else echo "$(date '+%F %T') lane$L [$i] $e FAILED lane_success=$ok/$i"; fi
  done
}
for L in $(seq 0 $((NL-1))); do lane $L & done
wait; echo "$(date '+%F %T') ALL LANES DONE"
