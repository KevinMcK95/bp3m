#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
export BP3M_GAIA_RELEASE=dr4 BP3M_GAIA_D4K_PACKAGE=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4
ulimit -v 60000000
nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j07_d4k_table.py roman_LMC_QM --no_modes > logs/j07_LMC.log 2>&1; rc=$?
echo "$(date '+%F %T') j07 LMC rc=$rc"; exit $rc
