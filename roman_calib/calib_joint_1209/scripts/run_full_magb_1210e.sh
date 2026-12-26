#!/bin/bash
# 12-10 (user-approved step 4): full-CAL build WITH magb (hinges 20,18; prior 0.02 px/mag) as a held-out comparison against the
# production no-magb build full_1210d. Starts only after gfull_1210d succeeded; RAM-gated. Not adopted without a report.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "gfull_1210d rc=" logs/run_full_1210d.log; do sleep 60; done
grep -q "gfull_1210d rc=0" logs/run_full_1210d.log || { echo "gfull_1210d failed: not starting"; exit 2; }
COMMON="--sets L,M,P,Q --cell_target 2000 --terms aff,cam,fdel,ph,mag,magb,e1 --magb_knots 20,18 --cam_nint 4 --e1_sigma 0.1"
gate 20
( ulimit -v 40000000; OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice $PY -u scripts/j08b_build.py full_magb_1210e $COMMON --iters 4 > logs/j08_full_magb_1210e.log 2>&1 ); rc=$?
echo "$(date '+%F %T') full_magb_1210e rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 18
( ulimit -v 40000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j09b_gates.py gfull_magb_1210e full_magb_1210e --test_sets L,M --cell_target 2000 --ladder 'aff;aff,scaoff;aff,scaoff,scalin' --compare_cam full_1210d --compare_old v0_1208g_cap > logs/j09_gfull_magb_1210e.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gfull_magb_1210e rc=$rc"; exit $rc
