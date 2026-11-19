#!/bin/bash
# Gaia DR3 boxes (half-width 1.1 deg) around every legacy pointing of the GD-1 test region (3 tries each).
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
tail -n +2 coverage/legacy_pointings_region.csv | while IFS=, read -r key ra dec rest; do
  for t in 1 2 3; do
    [ -s "gaia/p$key.csv" ] && break
    ${SEXTR_PY:-python} -I $SD/fetch_gaia.py "p$key" "$ra" "$dec" 1.1 2>&1 | grep -vE "libtinfo|INFO|archive|release|^$" | tail -1
    sleep 5
  done
done
echo GAIA DONE
