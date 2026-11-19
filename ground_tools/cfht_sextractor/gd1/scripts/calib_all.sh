#!/bin/bash
# Calibrate every finished catalogue that has no astrom/<exp>.fits yet (NP parallel python processes).
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
NP=${1:-3}
ls out/*/*.cat.ldac 2>/dev/null | while read c; do e=$(basename $c .cat.ldac); [ -s astrom/$e.fits ] || echo "$c astrom/$e.fits"; done \
  | xargs -r -n 2 -P "$NP" nice -n 10 ${SEXTR_PY:-python} $SD/calib_frame.py 2>&1 | grep -v libtinfo
