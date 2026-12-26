#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
export BP3M_GAIA_RELEASE=dr4 BP3M_GAIA_D4K_PACKAGE=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4
gate 6
( ulimit -v 16000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j07b_modes_subset.py roman_LMC_QM 0.03 M Q > logs/j07b_LMC.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j07b LMC rc=$rc"; exit $rc
