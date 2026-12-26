#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
export BP3M_GAIA_RELEASE=dr4 BP3M_GAIA_D4K_PACKAGE=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4 D4K_MODES_SPACING_DEG=0.03
ulimit -v 30000000
until grep -q "d4kin rc=" logs/d4kin_M13_P.log; do sleep 10; done
grep -q "d4kin rc=0" logs/d4kin_M13_P.log || { echo "d4kin failed"; exit 1; }
for f in P1 P2 P3 P4 P5 P6 P7; do
  nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j07_d4k_table.py roman_$f > logs/j07_$f.log 2>&1; rc=$?
  echo "$(date '+%F %T') j07 $f rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
echo "$(date '+%F %T') j07 P DONE"
