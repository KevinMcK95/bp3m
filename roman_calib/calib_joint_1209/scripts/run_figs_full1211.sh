#!/bin/bash
# 12-11 figures for full_1211 (Jupyter side, light): j11 gate figs + j17d BMA maps (bright cut) on L (4x4), M, Qv TEST.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
run(){ local lab=$1; shift; gate 10
  ( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
BC="--bright_cut gates/bright_cut_1211.json"
NQ="OLD was trained on ALL Q images incl. these Qv TEST visits: IN-SAMPLE, not a fair comparison"
NM="OLD not trained on M: fair held-out"; NL="OLD trained on LMC Q only: fair held-out on M13 L"
for g in gfull_1211_L gfull_1211_M gfull_1211_Qv; do run j11_$g scripts/j11_gate_figs.py $g; done
run bma_full_L_sca6p scripts/j17d_bma.py full_1211 --set L --roles TEST --nb 4 --cell_target 1000 --ladder aff,scaoff,scalin --old_note "$NL" $BC
run bma_full_L_aff scripts/j17d_bma.py full_1211 --set L --roles TEST --nb 4 --cell_target 1000 --old_note "$NL" $BC
run bma_full_M_sca6p scripts/j17d_bma.py full_1211 --set M --roles TEST --filters F146 --cell_target 1000 --ladder aff,scaoff,scalin --old_note "$NM" $BC
run bma_full_M_aff scripts/j17d_bma.py full_1211 --set M --roles TEST --filters F146 --cell_target 1000 --old_note "$NM" $BC
run bma_full_Qv_sca6p scripts/j17d_bma.py full_1211 --set Qv --roles TEST --cell_target 1000 --ladder aff,scaoff,scalin --old_note "$NQ" $BC
run bma_full_Qv_aff scripts/j17d_bma.py full_1211 --set Qv --roles TEST --cell_target 1000 --old_note "$NQ" $BC
echo "$(date '+%F %T') figs chain end"
