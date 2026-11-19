#!/bin/bash
# Second lane (10-28) for the expansion list, run alongside the running `run_lanes.sh 1 8` (lane0, forward order).
# Walks coverage/expansion_dl_order.txt BACKWARDS, NJ CCD jobs per frame.  Collision guard: before each frame it finds
# lane0's current position (the frame with a work dir but no catalogue; else the last frame lane0 logged) and stops
# when fewer than GAP not-yet-done frames lie between that and its own next frame, so the two lanes never run the same frame
# (lane0 then skips the frames done here because their .cat.ldac exists).  Log coverage/expansion_process_rev.log.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
NJ=${1:-8}; GAP=${GAP:-5}; LIST=coverage/expansion_dl_order.txt
mapfile -t F < <(grep . $LIST); n=${#F[@]}; ok=0; k=0
pos0() {   # lane0's current list index (0-based)
  local e; e=$(grep -E 'lane0 \[[0-9]+\] [0-9]+p (ok|FAILED)' coverage/expansion_process.log | tail -1 | awk '{print $5}')
  local j; for j in "${!F[@]}"; do [ "${F[$j]#* }" = "$e" ] && { echo $((j+1)); return; }; done; echo 0
}
for ((i=n-1; i>=0; i--)); do
  read -r g e <<< "${F[$i]}"
  [ -s "out/$g/$e.cat.ldac" ] && continue
  [ -d "out/$g/work/$e" ] && { echo "$(date "+%F %T") rev: $e has a work dir (lane0 on it) -> stop"; break; }
  p=$(pos0); left=0
  for ((j=p+1; j<i; j++)); do read -r gg ee <<< "${F[$j]}"; [ -s "out/$gg/$ee.cat.ldac" ] || left=$((left+1)); done
  if [ "$i" -le "$p" ] || [ "$left" -lt "$GAP" ]; then echo "$(date '+%F %T') rev: lane0 at index $p, next rev frame $i, $left undone between -> stop"; break; fi
  k=$((k+1))
  if nice -n 10 $SD/../../scripts/run_frame.sh "data/$g/$e.fits.fz" "out/$g" "$NJ" > /dev/null 2>&1; then
    ok=$((ok+1)); echo "$(date '+%F %T') rev [$((i+1))] $e ok $(grep MERGED out/$g/$e.log | awk '{print $5}') obj; $(grep TIMING out/$g/$e.log | cut -d' ' -f3-) rev_success=$ok/$k (total frames $n)"
  else echo "$(date '+%F %T') rev [$((i+1))] $e FAILED rev_success=$ok/$k"; fi
done
echo "$(date '+%F %T') REV LANE DONE ($ok/$k)"
