#!/bin/bash
# kmckinnon-specific, reference only: gates on kmckinnon's ssh_jobs GDC training job (186_v7dR_train_retry2) and his live
# bp3m checkout; paths are NOT made configurable.  Use joint_chain_1105.sh as the template for new joint chains.
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# GD-1 joint solve, stage after the real3 pilot (exec'd by joint_chain_r3_pilot_1102.sh when it finishes; same ssh job 188).
# Spur tiles first; the pilot arm C1 (PS1 stage C, ~43 GB) + eval of all pilot arms LAST (cores phi1 -40..-22 in 3-deg cores, domain = r/i exposures within core half-width + 0.7 deg, as the pilot),
# then (if gd1/joint/TILES_STREAM exists) the listed stream tiles.  Per tile: joint_prep (sextr_cfht, ~18 GB) -> joint_prep_sdss ->
# joint_gaia_r3 (Gaia TAP / n10 / build / modes ~15 GB) -> joint_run <ARM> 64 (~34-38 GB, gate_big) -> joint_export -> joint_eval.
# ARM = contents of gd1/joint/TILE_ARM if present, else B1r3.  Stop between tiles: touch gd1/joint/STOP_TILES.  Every step is skipped
# when its output exists (re-queue to resume).  Gates as the pilot chain.
set -eo pipefail
G=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1; J=/home/jupyter-kmckinnon/data_bootes/bp3m/ssh_jobs
SL=/sys/fs/cgroup/user.slice/user-22155.slice
anon() { awk '$1=="anon"{print int($2/1073741824)}' $SL/memory.stat; }
gate_small() { until [ $(( $(anon) + $1 )) -le 45 ]; do sleep 120; done; echo "$(date '+%F %T') gate_small $1 GB passed (anon $(anon) GB)"; }
gate_big() {
  until [ -e $J/done/186_v7dR_train_retry2.end ] || [ -e $J/failed/186_v7dR_train_retry2.end ]; do sleep 300; done
  until [ $(anon) -lt 20 ]; do sleep 120; done; echo "$(date '+%F %T') gate_big passed (anon $(anon) GB)"; }
export NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=8 JOINT_BATCH=8
PYB="conda run --no-capture-output -n bp3m-test python"; PYS="conda run --no-capture-output -n sextr_cfht python"
cd $G/scripts
TILES="tile_m40:-38.5:-40:-37 tile_m37:-35.5:-37:-34 tile_m34:-32.5:-34:-31 tile_m31:-29.5:-31:-28 tile_m28:-26.5:-28:-25 tile_m25:-23.5:-25:-22"
[ -e $G/joint/TILES_STREAM ] && TILES="$TILES $(cat $G/joint/TILES_STREAM)"
for T in $TILES; do
  [ -e $G/joint/STOP_TILES ] && { echo "$(date '+%F %T') STOP_TILES present: stopping before $T"; exit 0; }
  IFS=: read TAG P1C LO HI <<< "$T"
  ARM=$( [ -e $G/joint/TILE_ARM ] && cat $G/joint/TILE_ARM || echo B1r3 )
  D=$G/joint/$TAG; echo "$(date '+%F %T') === tile $TAG (P1C $P1C, core [$LO, $HI)), arm $ARM"
  if [ ! -e $D/prep.json ]; then gate_small 20; /usr/bin/time -v $PYS joint_prep.py $TAG $P1C $LO $HI 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/prep_sdss.json ]; then gate_small 16; /usr/bin/time -v $PYS joint_prep_sdss.py $TAG 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/gaia_r3/corrected_bp3m/${TAG}_field_gaia_gaiacorr_v3real3.csv.json ]; then
    $PYB joint_gaia_r3.py $TAG sample field qso n10 build 2>&1 | grep --line-buffered -v libtinfo; fi
  if [[ $ARM == C* ]] && [ ! -e $D/prep_ps1.json ]; then gate_small 10; $PYB joint_prep_ps1.py $TAG 2>&1 | grep --line-buffered -v libtinfo; fi
  if { [ $ARM = B1r3 ] || [ $ARM = C1 ]; } && [ ! -e $D/gaia_r3/${TAG}_gaia_field_modes_v3real3.npz.json ]; then
    gate_small 18; /usr/bin/time -v $PYB joint_gaia_r3.py $TAG modes 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/$ARM/run.json ]; then
    SNAP=$D/code_$(date +%m%d_%H%M)_$ARM; mkdir -p $SNAP; cp /bootes_raid6/users/kmckinnon/claude/bp3m/bp3m/ground/joint.py $G/scripts/joint_run.py $SNAP/
    ( cd /bootes_raid6/users/kmckinnon/claude/bp3m && git rev-parse HEAD > $SNAP/bp3m_HEAD.txt )
    gate_big; BT=8; if [[ $ARM == C* ]]; then BT=4; until [ $(anon) -lt 12 ]; do sleep 120; done; fi
    JOINT_BATCH=$BT JOINT_CODE=$SNAP /usr/bin/time -v $PYB joint_run.py $TAG $ARM 64 2>&1 | grep --line-buffered -v libtinfo
  fi
  if [ ! -e $G/full/strips_joint_r3/export_${TAG}_${ARM}.json ]; then $PYB joint_export.py $TAG $ARM strips_joint_r3 2>&1 | grep --line-buffered -v libtinfo; fi
  JOINT_EVAL_SUFFIX=_r3 $PYB joint_eval.py $TAG $ARM 2>&1 | grep --line-buffered -v libtinfo || true
  rm -rf $D/ckpt                                                           # matched-detection checkpoint (~GBs); dets.npz keeps everything
done
echo "$(date '+%F %T') tiles done"
# --- pilot C1 (PS1 stage C) LAST: 7.0 M PS1 point-source detections on top of 10.5 M MegaCam -> est. ~43 GB with sample batch 4:
# waits for anon < 12 GB (nothing else heavy on the slice), so it cannot hold up the tiles
TAG=pilot_m18; D=$G/joint/$TAG
if [ ! -e $D/prep_ps1.json ]; then gate_small 10; $PYB joint_prep_ps1.py $TAG 2>&1 | grep --line-buffered -v libtinfo; fi
if [ ! -e $D/C1/run.json ]; then
  SNAP=$D/code_$(date +%m%d_%H%M)_C1; mkdir -p $SNAP; cp /bootes_raid6/users/kmckinnon/claude/bp3m/bp3m/ground/joint.py $G/scripts/joint_run.py $SNAP/
  ( cd /bootes_raid6/users/kmckinnon/claude/bp3m && git rev-parse HEAD > $SNAP/bp3m_HEAD.txt )
  gate_big; until [ $(anon) -lt 12 ]; do sleep 120; done
  JOINT_BATCH=4 JOINT_CODE=$SNAP /usr/bin/time -v $PYB joint_run.py $TAG C1 64 2>&1 | grep --line-buffered -v libtinfo
fi
JOINT_EVAL_SUFFIX=_r3 $PYB joint_eval.py $TAG A0 B0 B1 B1r3s B1r3 C1 2>&1 | grep --line-buffered -v libtinfo || true
touch $D/.c1_pilot_done
