#!/bin/bash
# 12-10: figures for the Q-trained cameras (Jupyter side, light).  Waits for the ssh chains 930 (test9_Q, test9c_Q) then 931 (test9d_Q).
# BEFORE/MODEL/AFTER/OLD vs Gaia on Qv TEST (OLD trained on ALL Q images -> IN-SAMPLE there) and M TEST (fair), detector frame; held-out
# colour diagnostic; gate figures.  RAM-gated (Jupyter cgroup), sequential.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
J=/home/jupyter-kmckinnon/data_bootes/bp3m/ssh_jobs
run(){ local lab=$1; shift; gate 10
  ( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
NOTE="OLD was trained on ALL Q images incl. these Qv TEST visits: IN-SAMPLE, not a fair comparison"
figs(){ local t=$1
  run bma_${t}_Qv_sca6p scripts/j17c_bma.py $t --set Qv --roles TEST --cell_target 1000 --ladder aff,scaoff,scalin --old_note "$NOTE"
  run bma_${t}_Qv_aff scripts/j17c_bma.py $t --set Qv --roles TEST --cell_target 1000 --old_note "$NOTE"
  run bma_${t}_M_sca6p scripts/j17c_bma.py $t --set M --roles TEST --filters F146 --cell_target 1000 --ladder aff,scaoff,scalin --old_note "OLD not trained on M: fair held-out"
}
until [ -e $J/done/930_roman_q9.end ] || [ -e $J/failed/930_roman_q9.end ]; do sleep 60; done
[ -e $J/failed/930_roman_q9.end ] && { echo "930 failed"; exit 3; }
for g in gtest9_Qv gtest9c_Qv gtest9_M gtest9c_M; do run j11_$g scripts/j11_gate_figs.py $g; done
figs test9_Q; figs test9c_Q
run colheld_9_9c scripts/j19b_colour_heldout.py gates/bma_test9_Q_Qv_lad-aff-scaoff-scalin_rows.parquet gates/bma_test9c_Q_Qv_lad-aff-scaoff-scalin_rows.parquet test9_Q test9c_Q Qv_test9_vs_test9c
until [ -e $J/done/931_roman_q9d.end ] || [ -e $J/failed/931_roman_q9d.end ]; do sleep 60; done
[ -e $J/failed/931_roman_q9d.end ] && { echo "931 failed"; exit 4; }
for g in gtest9d_Qv gtest9d_M; do run j11_$g scripts/j11_gate_figs.py $g; done
figs test9d_Q
run colheld_9_9d scripts/j19b_colour_heldout.py gates/bma_test9_Q_Qv_lad-aff-scaoff-scalin_rows.parquet gates/bma_test9d_Q_Qv_lad-aff-scaoff-scalin_rows.parquet test9_Q test9d_Q Qv_test9_vs_test9d
echo "$(date '+%F %T') figs chain end"
