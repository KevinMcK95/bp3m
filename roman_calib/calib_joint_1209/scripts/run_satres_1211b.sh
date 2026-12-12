#!/bin/bash
# satres_1211 continuation (12-12): satres_resid_M failed (rc=1): the production LMC d4k mode file (j07b subset of the production M,Q
# matched keys) lacks 71 Gaia calibrators that are matched only once SATURATED rows are allowed.  Build a satres-only mode file (j27e =
# j07b verbatim on the union of satres + production keys, into satres_1211/gaia/roman_LMC_QM/), then resid M, Qv and the onsets.
# satres_resid_L (done, rc=0) is kept.  RAM-gated on the Jupyter cgroup; rc captured per step; new outputs only.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
export BP3M_GAIA_RELEASE=dr4 BP3M_GAIA_D4K_PACKAGE=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4
CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ local need=$1; while true; do
  local an=$(awk '/^anon /{print int($2/1073741824)}' $CG/memory.stat); local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ $((an+need)) -le 58 ] && [ $a -ge $((need+30)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: jupyter anon $an GB + need $need > 58 or host avail $a GB < need+30; waiting"; sleep 120; done; }
step(){ local lab=$1; local need=$2; local vm=$3; shift 3; gate $need; echo "$(date '+%F %T') START $lab"
  ( ulimit -v $(( vm * 1048576 )); OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
EM=gates/errmodel_1211c_p2.json
step satres_modes_LMC 6 16 /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j27e_satres_modes.py; rc=$?; [ $rc -ne 0 ] && exit $rc
for S in M Qv; do step satres_resid_${S}_b 22 54 $PY -u scripts/j27c_satres_resid.py $S full_1211c --errmodel $EM --cell_target 2000; rc=$?; [ $rc -ne 0 ] && exit $rc; done
step satres_onsets 4 18 $PY -u scripts/j27d_satres_onsets.py L,M,Qv; rc=$?; [ $rc -ne 0 ] && exit $rc
echo "$(date '+%F %T') satres chain end rc=0"; exit 0
