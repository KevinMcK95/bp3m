#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
ulimit -v 60000000
for s in L P M Q; do
  NPROC=6 nice $PY -u scripts/j06_match.py $s > logs/j06_${s}_v3.log 2>&1; rc=$?
  echo "$(date '+%F %T') j06 $s rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
echo "$(date '+%F %T') j06 ALL DONE"
