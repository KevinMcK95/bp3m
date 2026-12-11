#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
ulimit -v 40000000
gate 14
NPROC=3 nice $PY -u scripts/j06_match.py Q > logs/j06_Q_v4.log 2>&1; rc=$?
echo "$(date '+%F %T') j06 Q rc=$rc"; exit $rc
