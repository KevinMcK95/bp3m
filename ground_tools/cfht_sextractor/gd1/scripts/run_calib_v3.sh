#!/bin/bash
# 11-02: v3 calibration (calib_frame_v3: v2 maps + per-axis LOO floors + exact map prediction variance) for every frame in astrom_v2.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[$(date '+%m-%d %H:%M:%S')] start $(wc -l < astrom_v3_cats.txt) catalogues"
cat astrom_v3_cats.txt | xargs -P 8 -n 4 /home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python scripts/calib_full_v3.py
echo "[$(date '+%m-%d %H:%M:%S')] CALIB V3 DONE rc=$? frames $(ls astrom_v3 | grep -c 'p.fits$')"
