#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-10 DESIGN section 7 step (1): per-VD xy3+D coefficients (gxy/vd_coeffs.py; self-test vs stage A cv_rows passed: max |diff| 3e-6 mas)
# for every field whose priority stage A finished (marker <F>.stageA_<sv>_p.ok / stageA_megacam.ok), Rubin first.  Passes repeat until the
# priority driver has finished that survey's stage A.  Markers logs/full_1108/<F>.vdc_<sv>.ok; log logs/vdcoeffs_1110.log.
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; LOG=$G/logs/vdcoeffs_1110.log; echo $$ > logs/vdcoeffs_1110.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=$G/src_c0c1eb7 BP3M_GAIA_SYNC=1 MPLBACKEND=Agg GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=N GXY_GAIA_MODES=1
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/$$/cgroup)/memory.stat
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
memgate(){ while [ $(( $(awk '$1=="anon"{print $2}' $CG) / 1073741824 )) -ge ${1:-40} ]; do sleep 120; done; }
PL=$G/logs/stageA_prio_1110.log
one_survey(){ local sv=$1 mk=$2 done_pat=$3 last=0
  while :; do
    grep -q "$done_pat" $PL && last=1
    for m in $L/*.$mk.ok; do [ -e "$m" ] || continue; f=$(basename $m .$mk.ok); [ -e $L/$f.vdc_$sv.ok ] && continue; [ -e $L/$f.vdc_$sv.failed ] && continue
      memgate; t0=$(date +%s)
      if OMP_NUM_THREADS=4 $PY -u gxy/vd_coeffs.py $sv xy3+D $f > $L/$f.vdc_$sv.log 2>&1 < /dev/null; then touch $L/$f.vdc_$sv.ok; say "$f vdc $sv ok ($(( $(date +%s)-t0 )) s)"
      else touch $L/$f.vdc_$sv.failed; say "$f vdc $sv FAILED ($(tail -1 $L/$f.vdc_$sv.log))"; fi
    done
    [ $last = 1 ] && break; sleep 900
  done; say "$sv vdc: $(ls $L/*.vdc_$sv.ok 2>/dev/null | wc -l) ok, $(ls $L/*.vdc_$sv.failed 2>/dev/null | wc -l) failed"; }
say START
one_survey rubin_g stageA_rubin_p "RUBIN stage A:"
one_survey megacam stageA_megacam "MEGACAM stage A:"
one_survey ps1 stageA_ps1_p "PS1 stage A:"
say DONE
