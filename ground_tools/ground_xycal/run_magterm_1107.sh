#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-07: (1) Rubin stage B regression with the 9th change (term OFF): p2b_pool.py vs stage_b.py on current data, then test_regress_rubin.py b;
# (2) PS1 sigma_M scan for the per-VD magnitude term (P2B_MAG_TERM), z band, fold 0, es1, validate_cov (held-out Gaia).
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; X=/home/jupyter-kmckinnon/data_bootes/bp3m/Rubin/LSST/calib_explore/xy
PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python; L=$G/logs; ts() { date '+%m-%d %H:%M:%S'; }
export GXY_ERRSCALE_UNSET=1
(
  cd $X && P2B_SUFFIX=_gxyregress $PY -u p2b_pool.py 3 2 Aquarius_II Reticulum_II > $L/regress_p2b_orig_1107.log 2>&1 &
  cd $G && P2B_SUFFIX=_gxyregress $PY -u gxy/stage_b.py rubin 3 2 Aquarius_II Reticulum_II > $L/regress_stage_b_rubin_1107.log 2>&1 &
  wait; echo "$(ts) regression fits done"
  $PY -u gxy/test_regress_rubin.py b I3E2_A10_S300_gxyregress > $L/regress_b_1107.log 2>&1; echo "$(ts) regression rc=$? $(tail -1 $L/regress_b_1107.log)"
) &
(
  cd $G; export GXY_ERRSCALE=$G/errscale/ps1_es1.json GXY_BANDS=z
  $PY -u gxy/validate_cov.py ps1 3 2 0 Aquarius_II Aquarius_IV NGC_7099 > $L/validate_mag_z_off.log 2>&1; echo "$(ts) z off rc=$?"
  for s in 4 2 8; do
    P2B_MAG_TERM=$s,16,15 $PY -u gxy/validate_cov.py ps1 3 2 0 Aquarius_II Aquarius_IV NGC_7099 > $L/validate_mag_z_M$s.log 2>&1; echo "$(ts) z M$s rc=$?"
  done
) &
wait; echo "$(ts) MAGTERM 1107 DONE"
