#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
ulimit -v 60000000
until grep -q "j07 P DONE\|rc=[1-9]" logs/run_j07_P.log; do sleep 15; done
grep -q "j07 P DONE" logs/run_j07_P.log || { echo "j07 P failed"; exit 1; }
for s in P M Q; do
  NPROC=6 nice $PY -u scripts/j06_match.py $s > logs/j06_$s.log 2>&1; rc=$?
  echo "$(date '+%F %T') j06 $s rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
echo "$(date '+%F %T') j06 PMQ DONE"
