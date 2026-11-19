#!/bin/bash
# kmckinnon-specific, reference only: gates on kmckinnon's ssh_jobs GDC training job (186_v7dR_train_retry2) and his live
# bp3m checkout; paths are NOT made configurable.  Use joint_chain_1105.sh as the template for new joint chains.
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# GD-1 joint solve, kernel-v3 real3 Gaia prior: pilot arms (11-02; LAB draft LAB_drafts/gd1_joint_r3_1102.md, status gd1/joint/JOINT_R3_STATUS.md).
# ONE sequential chain with internal gates (ssh runner 11-02 pitfall): small steps wait for slice anon + peak <= 45 GB; full-domain solves
# (~34-38 GB) wait for the GDC training 186_v7dR_train_retry2 to have ended (done/ or failed/ .end) AND slice anon < 20 GB.
# Steps (each skipped when its output exists, so the chain can be re-queued to resume):
#   1 field modes for pilot_m18 (joint_gaia_r3.py modes; ~15 GB)   2 B1r3s (per-star real3 prior)   3 B1r3 (+ field modes, shared z)
#   4 joint_eval.py (eval_r3.csv, fig_joint_eval_r3.png)
set -eo pipefail
G=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1; J=/home/jupyter-kmckinnon/data_bootes/bp3m/ssh_jobs
SL=/sys/fs/cgroup/user.slice/user-22155.slice; TAG=pilot_m18
anon() { awk '$1=="anon"{print int($2/1073741824)}' $SL/memory.stat; }
gate_small() { until [ $(( $(anon) + $1 )) -le 45 ]; do sleep 120; done; echo "$(date '+%F %T') gate_small $1 GB passed (anon $(anon) GB)"; }
gate_big() {
  until [ -e $J/done/186_v7dR_train_retry2.end ] || [ -e $J/failed/186_v7dR_train_retry2.end ]; do sleep 300; done
  until [ $(anon) -lt 20 ]; do sleep 120; done; echo "$(date '+%F %T') gate_big passed (anon $(anon) GB)"; }
SNAP=$G/joint/$TAG/code_$(date +%m%d_%H%M)_r3
mkdir -p $SNAP && cp /bootes_raid6/users/kmckinnon/claude/bp3m/bp3m/ground/joint.py $G/scripts/joint_run.py $G/scripts/joint_eval.py $G/scripts/joint_gaia_r3.py $SNAP/
( cd /bootes_raid6/users/kmckinnon/claude/bp3m && git rev-parse HEAD > $SNAP/bp3m_HEAD.txt )
export JOINT_CODE=$SNAP NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=8 JOINT_BATCH=8
cd $G/scripts
PY="conda run --no-capture-output -n bp3m-test python"
if [ ! -e $G/joint/$TAG/gaia_r3/${TAG}_gaia_field_modes_v3real3.npz.json ]; then
  gate_small 18
  /usr/bin/time -v $PY joint_gaia_r3.py $TAG modes 2>&1 | grep --line-buffered -v libtinfo
fi
for ARM in B1r3s B1r3; do
  if [ ! -e $G/joint/$TAG/$ARM/run.json ]; then
    gate_big
    /usr/bin/time -v $PY joint_run.py $TAG $ARM 64 2>&1 | grep --line-buffered -v 'libtinfo\|pcg.* it [0-9]*[1-9]: '
  fi
done
JOINT_EVAL_SUFFIX=_r3 $PY joint_eval.py $TAG A0 B0 B1 B1r3s B1r3 2>&1 | grep --line-buffered -v libtinfo
touch $G/joint/$TAG/.r3_pilot_done
# continuation hook: the next stage (PS1 arm C1, spur / stream tiles) is a separate script written while this chain waits; it runs only
# after everything above has finished (same job, sequential)
NEXT=$G/scripts/joint_chain_r3_next_1102.sh
if [ -x $NEXT ]; then echo "$(date '+%F %T') continuing with $NEXT"; exec $NEXT; fi
