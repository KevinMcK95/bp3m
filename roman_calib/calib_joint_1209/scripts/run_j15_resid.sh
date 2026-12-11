#!/bin/bash
# detector-frame held-out residual-vector maps (M13 TEST, full ladder); read-only; RAM-gated; after j14 (sequential, light footprint)
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "rc=" logs/run_j14.log; do sleep 30; done
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j15_detframe.py resid test5_L --filters F146,F087 --test_sets L > logs/j15_resid_test5_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j15 resid test5_L rc=$rc"; exit $rc
