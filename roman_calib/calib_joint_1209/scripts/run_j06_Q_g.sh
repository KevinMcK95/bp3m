#!/bin/bash
# Q matching with the Jupyter-cgroup RAM gate (need 14 GB: NPROC 3, thinned rows); waits for test2_L to finish first
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ local need=$1; while true; do
  local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); local h=$(( ($(cat $CG/memory.max) - $(cat $CG/memory.current)) / 1073741824 ))
  [ $a -ge $((36+need)) ] && [ $h -ge $((need+6)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: host $a GB, cgroup headroom $h GB (need $need+6), waiting"; sleep 120; done; }
ulimit -v 40000000
until grep -q "DONE\|Traceback" logs/j08_test2_L.log; do sleep 15; done
gate 14
NPROC=3 nice $PY -u scripts/j06_match.py Q > logs/j06_Q_v4.log 2>&1; rc=$?
echo "$(date '+%F %T') j06 Q rc=$rc"; exit $rc
