#!/bin/bash
# 10-26 full-area GD-1 initial analysis chain: Gaia tiles -> calib_full (frames catalogued at 12:15, full/frames_input_1026.txt)
# -> build_full per 1-deg phi1 strip -> concat -> validate_full.  Log full/chain.log (timestamps, counts).
cd "$(dirname "$0")/.."; PY=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python; L=full/chain.log
say(){ echo "[$(date '+%F %T')] $*" >> $L; }
until grep -q "GAIA TILES DONE" gaia_tiles_fetch2.log 2>/dev/null; do sleep 30; done
grep -q "GAIA TILES DONE: .* 0 failed" gaia_tiles_fetch2.log || { say "Gaia fetch incomplete -> stop"; exit 1; }
say "Gaia done; calibrating $(wc -l < full/frames_input_1026.txt) frames (8 procs)"
xargs -a full/frames_input_1026.txt -n 12 -P 8 nice -n 10 $PY scripts/calib_full.py > full/calib.log 2>&1
n=$(ls astrom_full/*.fits | wc -l); say "calibration done: $n astrom_full frames; failures: $(grep -c -E 'Error|Traceback' full/calib.log)"
$PY - <<'P' > full/strips.txt
import pandas as pd, numpy as np, sys
sys.path.insert(0, 'scripts'); from build_full import frame_index
F = frame_index(); print('\n'.join(str(p) for p in range(int(np.floor(F.phi1.min() - 0.7)), int(np.ceil(F.phi1.max() + 0.7)))))
P
say "building $(wc -l < full/strips.txt) strips (6 procs)"
xargs -a full/strips.txt -n 1 -P 6 nice -n 10 $PY scripts/build_full.py > full/build.log 2>&1
say "strips done: $(ls full/strips/*.parquet | wc -l); errors: $(grep -c Traceback full/build.log)"
$PY scripts/build_full.py concat >> $L 2>&1
$PY scripts/validate_full.py > full/validate.log 2>&1; say "validation rc=$?"
say "CHAIN DONE"
