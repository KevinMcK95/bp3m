#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
ulimit -v 60000000
export GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4
/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u /home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4kin_1208/scripts/build_d4kin_v2c.py batch gaia/d4kin_list_LMC.tsv --procs 4 --spur-extra /home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4kin_1208/spur_fetch_lmcq /home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4kin_1208/spur_fetch_all_1209a
rc=$?; echo "d4kin rc=$rc"; exit $rc
