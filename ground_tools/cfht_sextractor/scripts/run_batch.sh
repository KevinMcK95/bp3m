#!/bin/bash
# Run run_frame.sh over a list of frames ("<group> <expnum>" per line), one frame at a time, NJ CCD jobs in parallel.
# Usage: run_batch.sh <list.txt> [NJ]      Outputs in out/<group>/ ; log lines: time idx/n frame objects status
S=$(cd "$(dirname "$0")" && pwd); . "$S/../../common/paths.sh"   # S = this scripts/ dir (code)
WD=$(gt_work_root cfht_sextractor) || exit $?; mkdir -p "$WD"; cd "$WD" || exit 1   # data/, out/ under $GROUND_WORK_ROOT/cfht_sextractor
gt_sextr_path                      # sex / psfex from $SEXTR_BIN (default $CONDA_PREFIX/bin)
list=$1; nj=${2:-12}; n=$(grep -c . "$list"); i=0; nok=0
while read -r g e; do
  i=$((i+1))
  if [ -s "out/$g/$e.cat.ldac" ]; then echo "$(date '+%F %T') [$i/$n] $e skip (exists)"; nok=$((nok+1)); continue; fi
  if nice -n 10 "$S/run_frame.sh" "data/$g/$e.fits.fz" "out/$g" "$nj" > /dev/null 2>&1; then
    nok=$((nok+1)); echo "$(date '+%F %T') [$i/$n] $e ok $(grep MERGED "out/$g/$e.log" | awk '{print $5}') objects; $(grep TIMING "out/$g/$e.log" | cut -d' ' -f3-) success=$nok/$i"
  else
    echo "$(date '+%F %T') [$i/$n] $e FAILED success=$nok/$i"
  fi
done < "$list"
echo "$(date '+%F %T') DONE $nok/$n"
