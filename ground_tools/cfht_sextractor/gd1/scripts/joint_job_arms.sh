#!/bin/bash
# GD-1 joint-solve arms (2026-10-30): joint_job_arms.sh <TAG> "<ARMS>" ["<EVAL ARMS>"]; bp3m/ground/joint.py snapshot at launch.
set -eo pipefail
TAG=$1; ARMS=$2; EARMS=${3:-"A0 A1 A1np B0 B1"}
G=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1
SNAP=$G/joint/$TAG/code_$(date +%m%d_%H%M)
mkdir -p $SNAP && cp /bootes_raid6/users/kmckinnon/claude/bp3m/bp3m/ground/joint.py $SNAP/ && cp $G/scripts/joint_run.py $G/scripts/joint_eval.py $SNAP/
export JOINT_CODE=$SNAP NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=4
cd $G/scripts
for ARM in $ARMS; do
  K=64; [ $ARM = A1np ] && K=32; [ $ARM = A0 ] || [ $ARM = B0 ] && K=0
  /usr/bin/time -v conda run --no-capture-output -n bp3m-test python joint_run.py $TAG $ARM $K 2>&1 | grep --line-buffered -v libtinfo
done
conda run --no-capture-output -n bp3m-test python joint_eval.py $TAG $EARMS 2>&1 | grep --line-buffered -v libtinfo
