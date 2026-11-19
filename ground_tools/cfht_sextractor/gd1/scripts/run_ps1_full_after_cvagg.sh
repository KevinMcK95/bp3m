#!/bin/bash
# 11-02 (coordinator: speed up cvagg without changing results): apply starts as soon as the M3ri aggregation has written
# weights.json (the only CV quantity apply uses); the other models' full-area CV scores (no effect on any output) run 2 at a time
# alongside, then cvmerge writes the standard cv_* files.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
G=$(gt_work_root cfht_sextractor/gd1) || exit $?   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path
R=$G/calib_ps1_full; cd $SD; PY=${SEXTR_PY:-python}
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
until [ -f $R/weights.json ]; do pgrep -f 'calib_ps1_full[.]py cvagg M3ri' >/dev/null || { say "M3ri aggregation ended without weights.json"; exit 1; }; sleep 20; done
say "weights.json present: $(cat $R/weights.json); starting apply chain"
$PY -u run_ps1_full.py 2 >> $R/chain.log 2>&1 &
APPLY=$!
while pgrep -f 'calib_ps1_full[.]py cvagg M3c' >/dev/null; do sleep 30; done
for pair in "M0 M1" "M2 M2c" "M4c"; do
  for k in $pair; do /usr/bin/time -f "[time] cvagg $k maxrss %M KB wall %e s" $PY -u calib_ps1_full.py cvagg $k > $R/logs/cvagg_$k.log 2>&1 & done
  wait $(jobs -p | grep -v "^$APPLY$") 2>/dev/null; say "cvagg $pair done"
done
$PY -u calib_ps1_full.py cvmerge > $R/logs/cvmerge.log 2>&1; say "cvmerge rc=$?"
wait $APPLY; say "apply chain rc=$?"
