#!/bin/bash
# 11-02: regression of calib_ps1_full.py on the pilot tiles (2 forced chunks) against the 10-29 pilot outputs.
G=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1; cd $G/scripts; PY=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python
export PS1F_TILES=$G/external/ps1_dr2/pilot_tiles.txt PS1F_RUN=$G/calib_ps1_full_regress PS1F_OUT=$G/external/ps1_dr2_cal_fullregress OMP_NUM_THREADS=4
set -e
for st in "cv 0" "cv 1" "cvagg" "apply 0" "apply 1" "errors" "write" "season"; do
  /usr/bin/time -f "[time] $st maxrss %M KB wall %e s" $PY -u calib_ps1_full.py $st
done
echo REGRESS CHAIN DONE
