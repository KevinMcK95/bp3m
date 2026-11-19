#!/bin/bash
# A/B test: PSFEx auto (super-resolved) sampling instead of native pixels, on the And XIV i pair (0.44" seeing).
S=$(cd "$(dirname "$0")" && pwd); . "$S/../../common/paths.sh"   # S = this scripts/ dir (code)
WD=$(gt_work_root cfht_sextractor) || exit $?; mkdir -p "$WD"; cd "$WD" || exit 1   # data/, out/ under $GROUND_WORK_ROOT/cfht_sextractor
gt_sextr_path                      # sex / psfex from $SEXTR_BIN (default $CONDA_PREFIX/bin)
for e in 1235325p 1235326p; do
  PSF_SAMPLING=0 nice -n 10 "$S/run_frame.sh" data/AndXIV_PAndAS2010/$e.fits.fz out_samp0/AndXIV_PAndAS2010 6 > /dev/null 2>&1
  echo "$(date '+%F %T') $e $(grep TIMING out_samp0/AndXIV_PAndAS2010/$e.log)"
done
