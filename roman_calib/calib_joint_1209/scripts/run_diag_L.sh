#!/bin/bash
# diagnostic fits on M13 CAL (streamed solver): test3_L = no gauge penalty (compare with test2_L); RAM-gated (need 7 GB)
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ local need=$1; while true; do
  local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); local h=$(( ($(cat $CG/memory.max) - $(cat $CG/memory.current)) / 1073741824 ))
  [ $a -ge $((36+need)) ] && [ $h -ge $((need+6)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: host $a GB, cgroup headroom $h GB (need $need+6), waiting"; sleep 120; done; }
gate 7
( ulimit -v 16000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j08_build.py test3_L --sets L --terms aff,cam,fdel,ph,mag,e1 --cam_nint 3 --iters 3 --no_gauge > logs/j08_test3_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') test3_L rc=$rc"; exit $rc
