#!/bin/bash
# GD-1 joint solve, 11-05 (user: "Yes, follow through on your suggestions"): (1) C1 (= B1r3 + PS1 stage-C point-source detections)
# on the six spur tiles already solved in B1r3 (ssh 194); (2) the rest of the processed footprint (strips_v3ps1: phi1 -67 .. +8) in
# tiles, each in B1r3 then C1.  Same steps, gates and skip-if-done logic as joint_chain_r3_next_1102.sh (which this copies); the C1
# exports go to full/strips_joint_C1/ (joint_export writes strip_<p>.parquet per OUTNAME, so B1r3 stays in strips_joint_r3/).
# Note: C1's quoted PM errors are ~15 % too small at G < 19.5 on the pilot (robust pull sd 1.13-1.19): C1 is NOT final until the PS1
# error model is revisited with the pixel-level PS1 calibration (Rubin/LSST/ground_surveys).  Stop between steps: touch gd1/joint/STOP_TILES.
set -eo pipefail
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
G=$(gt_work_root cfht_sextractor/gd1) || exit $?   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
JOINT_SRC=${JOINT_SRC:-$(readlink -f "$SD/../../../..")}   # checkout whose bp3m/ground/joint.py is snapshotted (default: this one)
SL=/sys/fs/cgroup/user.slice/user-$(id -u).slice   # memory gate on the running user's slice
anon() { awk '$1=="anon"{print int($2/1073741824)}' $SL/memory.stat; }
gate_small() { until [ $(( $(anon) + $1 )) -le 45 ]; do sleep 120; done; echo "$(date '+%F %T') gate_small $1 GB passed (anon $(anon) GB)"; }
gate_big() { until [ $(anon) -lt 20 ]; do sleep 120; done; echo "$(date '+%F %T') gate_big passed (anon $(anon) GB)"; }
export NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=8 JOINT_BATCH=8
PYB="conda run --no-capture-output -n ${BP3M_ENV:-bp3m-test} python"; PYS="conda run --no-capture-output -n ${SEXTR_ENV:-sextr_cfht} python"
cd $SD
SPUR="tile_m40:-38.5:-40:-37 tile_m37:-35.5:-37:-34 tile_m34:-32.5:-34:-31 tile_m31:-29.5:-31:-28 tile_m28:-26.5:-28:-25 tile_m25:-23.5:-25:-22"
NEW="tile_m22:-20.0:-22:-18 tile_m15:-13.5:-15:-12 tile_m12:-10.5:-12:-9 tile_m09:-7.5:-9:-6 tile_m06:-4.5:-6:-3 tile_m03:-1.5:-3:0 \
tile_p00:1.5:0:3 tile_p03:4.5:3:6 tile_p06:7.5:6:9 tile_m43:-41.5:-43:-40 tile_m46:-44.5:-46:-43 tile_m49:-47.5:-49:-46 tile_m52:-50.5:-52:-49 \
tile_m55:-53.5:-55:-52 tile_m58:-56.5:-58:-55 tile_m61:-59.5:-61:-58 tile_m64:-62.5:-64:-61 tile_m68:-66.0:-68:-64"
solve() {   # TAG P1C LO HI ARM
  local TAG=$1 P1C=$2 LO=$3 HI=$4 ARM=$5; local D=$G/joint/$TAG
  [ -e $G/joint/STOP_TILES ] && { echo "$(date '+%F %T') STOP_TILES present: stopping before $TAG $ARM"; exit 0; }
  echo "$(date '+%F %T') === tile $TAG (P1C $P1C, core [$LO, $HI)), arm $ARM"
  if [ ! -e $D/prep.json ]; then gate_small 20; /usr/bin/time -v $PYS joint_prep.py $TAG $P1C $LO $HI 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/prep_sdss.json ]; then gate_small 16; /usr/bin/time -v $PYS joint_prep_sdss.py $TAG 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/gaia_r3/corrected_bp3m/${TAG}_field_gaia_gaiacorr_v3real3.csv.json ]; then
    $PYB joint_gaia_r3.py $TAG sample field qso n10 build 2>&1 | grep --line-buffered -v libtinfo; fi
  if [[ $ARM == C* ]] && [ ! -e $D/prep_ps1.json ]; then gate_small 10; $PYB joint_prep_ps1.py $TAG 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/gaia_r3/${TAG}_gaia_field_modes_v3real3.npz.json ]; then
    gate_small 18; /usr/bin/time -v $PYB joint_gaia_r3.py $TAG modes 2>&1 | grep --line-buffered -v libtinfo; fi
  if [ ! -e $D/$ARM/run.json ]; then
    SNAP=$D/code_$(date +%m%d_%H%M)_$ARM; mkdir -p $SNAP; cp $JOINT_SRC/bp3m/ground/joint.py $SD/joint_run.py $SNAP/
    ( cd $JOINT_SRC && git rev-parse HEAD > $SNAP/bp3m_HEAD.txt )
    gate_big; BT=8; if [[ $ARM == C* ]]; then BT=4; until [ $(anon) -lt 12 ]; do sleep 120; done; fi
    JOINT_BATCH=$BT JOINT_CODE=$SNAP /usr/bin/time -v $PYB joint_run.py $TAG $ARM 64 2>&1 | grep --line-buffered -v libtinfo
  fi
  local OUTN=strips_joint_r3; [ $ARM = C1 ] && OUTN=strips_joint_C1
  if [ ! -e $G/full/$OUTN/export_${TAG}_${ARM}.json ]; then $PYB joint_export.py $TAG $ARM $OUTN 2>&1 | grep --line-buffered -v libtinfo; fi
  JOINT_EVAL_SUFFIX=_r3 $PYB joint_eval.py $TAG $ARM 2>&1 | grep --line-buffered -v libtinfo || true
  rm -rf $D/ckpt
}
# pilot exports (the pilot's B1r3 / C1 were solved and evaluated but never exported to strips)
if [ ! -e $G/full/strips_joint_r3/export_pilot_m18_B1r3.json ]; then $PYB joint_export.py pilot_m18 B1r3 strips_joint_r3 2>&1 | grep --line-buffered -v libtinfo || true; fi
if [ ! -e $G/full/strips_joint_C1/export_pilot_m18_C1.json ]; then $PYB joint_export.py pilot_m18 C1 strips_joint_C1 2>&1 | grep --line-buffered -v libtinfo || true; fi
for T in $SPUR; do IFS=: read TAG P1C LO HI <<< "$T"; solve $TAG $P1C $LO $HI C1; done
echo "$(date '+%F %T') spur C1 done"
for T in $NEW; do IFS=: read TAG P1C LO HI <<< "$T"; solve $TAG $P1C $LO $HI B1r3; solve $TAG $P1C $LO $HI C1; done
echo "$(date '+%F %T') JOINT CHAIN 1105 DONE"
