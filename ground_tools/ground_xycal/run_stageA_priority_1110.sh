#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-10 (user: "the most important telescope/dataset to calibrate first is Rubin, then CFHT, then ps1, then SDSS").  Stage A + the
# model-independent census survey by survey in that order, on every field ON DISK (user: "use the currently on-disk fields ... adding in
# observations when we have them downloaded and processed").  Replaces run_full_1110.sh's stage-A lanes, which interleave Rubin and PS1
# per field: that driver is NOT edited or stopped; its stage-A lanes are disabled by pre-claiming every field's 'sa' claim dir
# (its claim() = mkdir; it cleared old claims only at its start), so after its phase 1 it only runs its 4 sdss_k1 stage-A steps and its
# census (tag full1110).  Markers in logs/full_1108/ with their own step names (stageA_*_p); a field still in phase 1 is waited for.
#   1 Rubin   (rubin_g; 2 lanes)                      -> census rubin_g prio1110
#   2 MegaCam (fields with >= MC_MIN extracted broad-band exposures; adapt_megacam re-run when the count grew >= 10 %; 2 lanes)
#                                                      -> census megacam prio1110
#   3 PS1     (fields/ps1/<F> adapted; 2 lanes)        -> census ps1 prio1110
#   4 SDSS    (sdss_k1)                                -> census sdss_k1 prio1110
# Code: frozen snapshot src_c0c1eb7 + gxy (stage A cap 3M for ps1 / megacam; per-row variances; census support cut).  Log
# logs/stageA_prio_1110.log.  Usage: run_stageA_priority_1110.sh
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; LOG=$G/logs/stageA_prio_1110.log; echo $$ > logs/stageA_prio_1110.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=$G/src_c0c1eb7 BP3M_GAIA_SYNC=1 MPLBACKEND=Agg
export GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=N GXY_GAIA_MODES=1
MEMGATE=${MEMGATE:-40}; MC_MIN=${MC_MIN:-10}; CG=/sys/fs/cgroup$(cut -d: -f3 /proc/$$/cgroup)/memory.stat
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
memgate(){ while [ $(( $(awk '$1=="anon"{print $2}' $CG) / 1073741824 )) -ge ${1:-$MEMGATE} ]; do sleep 120; done; }
step(){ local f=$1 n=$2; shift 2; [ -e $L/$f.$n.ok ] && return 0; local t0=$(date +%s); "$@" > $L/$f.$n.log 2>&1 < /dev/null; local rc=$?
        if [ $rc -eq 0 ]; then touch $L/$f.$n.ok; say "$f $n ok ($(( $(date +%s)-t0 )) s)"; else say "$f $n FAILED rc=$rc ($(( $(date +%s)-t0 )) s)"; fi; return $rc; }
claim(){ mkdir $L/$1.claim_$2.d 2>/dev/null; }
FIELDS=$(awk '{print $1}' $G/rubin_fields_by_gaia_size_1108.txt)
for f in $FIELDS; do mkdir -p $L/$f.claim_sa.d; done                 # disable run_full_1110's interleaved stage-A lanes (see header)
# markers stageA_rubin_p / stageA_ps1_p (NOT stageA_rubin / stageA_ps1: run_full_1110 renames those to *.pre1110 when it reaches its stage A)
say "START priority stage A (Rubin > MegaCam > PS1 > SDSS), $(echo $FIELDS | wc -w) fields, memgate $MEMGATE GB anon"
ready(){ [ -e $L/$1.phase1.ok ] && [ -e gaia_big/$1/gaia_v3real4c.parquet ]; }
# lanes over a field list; a field not yet through phase 1 is retried on later passes until run_full_1110 ends (pid file)
survey_lanes(){ local sv=$1 tag=$2 cl=$3; shift 3; local todo=("$@")
  lane(){ local name=$1; shift; local left=1
    while [ $left -gt 0 ]; do left=0
      for f in "$@"; do [ -e $L/$f.$tag.ok ] && continue; [ -e $L/$f.$tag.failed_final ] && continue
        if ! ready $f; then kill -0 $(cat logs/run_full_1110.pid) 2>/dev/null && left=1; continue; fi
        claim $f $cl || continue; memgate
        if [ $sv = ps1 ]; then GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=4 step $f $tag $PY -u gxy/stage_a.py ps1 $f
        else OMP_NUM_THREADS=4 step $f $tag $PY -u gxy/stage_a.py $sv $f; fi || touch $L/$f.$tag.failed_final
      done; [ $left -gt 0 ] && sleep 600
    done; say "$sv lane $name done"; }
  local E=() O=(); for i in "${!todo[@]}"; do [ $((i % 2)) -eq 0 ] && E+=(${todo[$i]}) || O+=(${todo[$i]}); done
  lane a "${E[@]}" & lane b "${O[@]}" & wait; }
census(){ memgate 30; OMP_NUM_THREADS=8 step ALL census_${1}_prio1110 $PY -u gxy/census.py $1 prio1110; }
# 1 Rubin
RF=(); for f in $FIELDS; do RF+=($f); done
say "1 RUBIN"; survey_lanes rubin_g stageA_rubin_p p_rubin "${RF[@]}"
say "RUBIN stage A: $(ls $L/*.stageA_rubin_p.ok 2>/dev/null | wc -l) ok, $(ls $L/*.stageA_rubin_p.failed_final 2>/dev/null | wc -l) failed"; census rubin_g
# 2 MegaCam: fields with >= MC_MIN extracted broad-band exposures overlapping the field box (index refreshed)
say "2 MEGACAM"; $PY -u gxy/adapt_megacam.py --index >> $LOG 2>&1
MF=$($PY - $MC_MIN <<'PY' 2>/dev/null
import sys, json; sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal')
import pandas as pd
from gxy import adapt_megacam as AM, common as CM
I = pd.read_parquet(AM.IDX); n_min = int(sys.argv[1]); out = []
for f in sorted(p.name for p in (CM.ROOT / 'gaia_big').iterdir() if (p / 'meta.json').exists()):
    try: J = AM.frames_for(f, I)
    except SystemExit: continue
    n = int(J['filter'].map(AM.band_of).notna().sum())
    if n >= n_min: out.append((n, f))
print(' '.join(f for n, f in sorted(out, reverse=True)))
PY
)
say "MegaCam fields (>= $MC_MIN broad exposures): $(echo $MF | wc -w): $MF"
mc_adapt(){ local f=$1 n_now n_was
  n_now=$($PY -c "import sys; sys.path.insert(0,'$G'); import pandas as pd; from gxy import adapt_megacam as AM; J=AM.frames_for('$f', pd.read_parquet(AM.IDX)); print(int(J['filter'].map(AM.band_of).notna().sum()))" 2>/dev/null)
  n_was=$($PY -c "import json; print(json.load(open('fields/megacam/$f/meta.json'))['n_exposures_extracted'])" 2>/dev/null || echo 0)
  if [ "$n_was" -gt 0 ] && [ $(( n_now * 10 )) -lt $(( n_was * 11 )) ]; then return 0; fi
  rm -f $L/$f.adapt_megacam.ok $L/$f.stageA_megacam.ok; memgate; OMP_NUM_THREADS=4 step $f adapt_megacam $PY -u gxy/adapt_megacam.py $f; }
mc_lane(){ local name=$1; shift; for f in "$@"; do ready $f || continue; claim $f p_mc || continue
  mc_adapt $f && { memgate; OMP_NUM_THREADS=4 step $f stageA_megacam $PY -u gxy/stage_a.py megacam $f; }; done; say "megacam lane $name done"; }
MA=($MF); E=(); O=(); for i in "${!MA[@]}"; do [ $((i % 2)) -eq 0 ] && E+=(${MA[$i]}) || O+=(${MA[$i]}); done
mc_lane a "${E[@]}" & mc_lane b "${O[@]}" & wait
say "MEGACAM stage A: $(ls $L/*.stageA_megacam.ok 2>/dev/null | wc -l) ok"; census megacam
# 3 PS1
PF=(); for f in $FIELDS; do [ -e fields/ps1/$f/meta.json ] && PF+=($f); done
say "3 PS1: ${#PF[@]} adapted fields"; survey_lanes ps1 stageA_ps1_p p_ps1 "${PF[@]}"
say "PS1 stage A: $(ls $L/*.stageA_ps1_p.ok 2>/dev/null | wc -l) ok"; census ps1
# 4 SDSS (K = 1)
SF=(); for d in fields/sdss_k1/*/; do f=$(basename $d); [ -e fields/sdss_k1/$f/meta.json ] && SF+=($f); done
say "4 SDSS: ${#SF[@]} fields"; for f in "${SF[@]}"; do ready $f || continue; memgate; OMP_NUM_THREADS=4 step $f stageA_sdss_k1_1110 $PY -u gxy/stage_a.py sdss_k1 $f; done
census sdss_k1
say "PRIORITY STAGE A DONE (stage B still HELD for the k_pos refit table)"
