#!/bin/bash
# test4_L: M13 CAL, streamed solver, gauge-fixed, reference-file e1 + residual, mag x (u,v) term; RAM-gated (need 10 GB)
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j08_build.py test4_L --sets L --terms aff,cam,fdel,ph,mag,e1 --cam_nint 3 --iters 4 > logs/j08_test4_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') test4_L rc=$rc"; exit $rc
