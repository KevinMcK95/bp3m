#!/bin/bash
# 10-26 full-area GD-1 initial analysis chain: Gaia tiles -> calib_full (frames catalogued at 12:15, full/frames_input_1026.txt)
# -> build_full per 1-deg phi1 strip -> concat -> validate_full.  Log full/chain.log (timestamps, counts).
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
PY=${SEXTR_PY:-python}; L=full/chain.log
say(){ echo "[$(date '+%F %T')] $*" >> $L; }
until grep -q "GAIA TILES DONE" gaia_tiles_fetch2.log 2>/dev/null; do sleep 30; done
grep -q "GAIA TILES DONE: .* 0 failed" gaia_tiles_fetch2.log || { say "Gaia fetch incomplete -> stop"; exit 1; }
say "Gaia done; calibrating $(wc -l < full/frames_input_1026.txt) frames (8 procs)"
xargs -a full/frames_input_1026.txt -n 12 -P 8 nice -n 10 $PY $SD/calib_full.py > full/calib.log 2>&1
n=$(ls astrom_full/*.fits | wc -l); say "calibration done: $n astrom_full frames; failures: $(grep -c -E 'Error|Traceback' full/calib.log)"
SD=$SD $PY - <<'P' > full/strips.txt
import pandas as pd, numpy as np, sys
sys.path.insert(0, __import__('os').environ['SD']); from build_full import frame_index
F = frame_index(); print('\n'.join(str(p) for p in range(int(np.floor(F.phi1.min() - 0.7)), int(np.ceil(F.phi1.max() + 0.7)))))
P
say "building $(wc -l < full/strips.txt) strips (6 procs)"
xargs -a full/strips.txt -n 1 -P 6 nice -n 10 $PY $SD/build_full.py > full/build.log 2>&1
say "strips done: $(ls full/strips/*.parquet | wc -l); errors: $(grep -c Traceback full/build.log)"
$PY $SD/build_full.py concat >> $L 2>&1
$PY $SD/validate_full.py > full/validate.log 2>&1; say "validation rc=$?"
say "CHAIN DONE"
