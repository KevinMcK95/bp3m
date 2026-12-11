#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
ulimit -v 60000000
for s in M Q; do NPROC=8 nice $PY -u scripts/j05_extract.py $s > logs/j05_$s.log 2>&1; rc=$?; echo "$(date '+%F %T') j05 $s rc=$rc"; [ $rc -ne 0 ] && exit $rc; done
echo "$(date '+%F %T') j05 QM DONE"
