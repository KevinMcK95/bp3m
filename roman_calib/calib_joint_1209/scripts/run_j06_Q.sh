#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
ulimit -v 50000000
until grep -q "DONE\|Traceback" logs/j08_test2_L.log; do sleep 15; done
NPROC=4 nice $PY -u scripts/j06_match.py Q > logs/j06_Q_v4.log 2>&1; rc=$?
echo "$(date '+%F %T') j06 Q rc=$rc"; exit $rc
