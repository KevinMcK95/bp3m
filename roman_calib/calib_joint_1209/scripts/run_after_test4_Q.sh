#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
until grep -q "test4_L rc=" logs/run_test4_L.log; do sleep 20; done
exec scripts/run_j06_Q_g3.sh
