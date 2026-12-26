#!/bin/bash
# full CAL build DRY RUN (1 iteration) to measure peak RAM before the full build; RAM-gated (need 18 GB); after gtest5_L
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "gtest5_L rc=" logs/run_L5.log; do sleep 30; done
gate 18
( ulimit -v 40000000; OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice $PY -u scripts/j08_build.py dry_full_1210 --sets L,M,P,Q --cell_target 2000 --terms aff,cam,fdel,ph,mag,col,e1 --cam_nint 4 --iters 1 > logs/j08_dry_full_1210.log 2>&1 ) &
pid=$!
peak=0; while kill -0 $pid 2>/dev/null; do
  p=$(pgrep -f "python -u scripts/j08_build.py dry_full_1210" | head -1); [ -n "$p" ] && r=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null) && [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  sleep 20; done
wait $pid; rc=$?
echo "$(date '+%F %T') dry_full_1210 rc=$rc peak_VmHWM_GB=$(awk "BEGIN{print $peak/1048576}")"; exit $rc
