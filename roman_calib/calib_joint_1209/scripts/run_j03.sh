#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
PYB=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
ulimit -v 45000000
for f in P3 P4 P5 P6 P7 LMC_QM; do
  nice $PYB -u scripts/j03_gaia_cones.py $f > logs/j03_$f.log 2>&1; rc=$?
  echo "$(date '+%F %T') j03 $f rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
echo "$(date '+%F %T') j03 ALL DONE"
