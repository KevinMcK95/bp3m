#!/bin/bash
# 11-02: v3 calibration (calib_frame_v3: v2 maps + per-axis LOO floors + exact map prediction variance) for every frame in astrom_v2.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[$(date '+%m-%d %H:%M:%S')] start $(wc -l < astrom_v3_cats.txt) catalogues"
cat astrom_v3_cats.txt | xargs -P 8 -n 4 ${SEXTR_PY:-python} $SD/calib_full_v3.py
echo "[$(date '+%m-%d %H:%M:%S')] CALIB V3 DONE rc=$? frames $(ls astrom_v3 | grep -c 'p.fits$')"
