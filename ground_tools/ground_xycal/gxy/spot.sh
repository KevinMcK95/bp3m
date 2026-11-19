#!/bin/bash
# 11-07 spot-test runner (user: every new model change / calibration variant is spot-tested on data from EACH telescope).
# Usage: spot.sh <survey> [label]      env: any gxy variant settings (GXY_ERRSCALE=<that survey's json>, P2B_MAG_TERM=..., ...)
# Steps on the survey's spot fields (below): (1) validate_cov fold 0 (held-out Gaia chi2 by G, param share, FD Jacobians);
# (2) apply_b (pooled fit on all calibrators + every detection); (3) repeat_pairs; (4) errscale_explore + errscale_seeing with the
# fit's floors (pulls vs seeing / magnitude / ...); (5) bright_diag (Gaia residuals by magnitude + noise-free per-VD magnitude covariance).
set -u
sv=$1; lab=${2:-base}
GX=$(cd "$(dirname "$0")/.." && pwd); . "$GX/../common/paths.sh"   # GX = ground_tools/ground_xycal of this checkout (code: gxy/)
G=$(gt_work_root ground_xycal) || exit $?; PY=${BP3M_PY:-python}   # G = work dir $GROUND_WORK_ROOT/ground_xycal; PY = python of the bp3m env
case $sv in
  rubin_g) F="Aquarius_II NGC_7099";;
  ps1)     F="Aquarius_II Aquarius_IV NGC_7099";;
  sdss_k1) F="Aquarius_II Aquarius_IV COSMOS_field NGC_6981";;
  *) echo "no spot fields for $sv"; exit 1;;
esac
cd $G; L=$G/logs/spot_${sv}_$lab; mkdir -p $L; ts() { date '+%m-%d %H:%M:%S'; }
echo "$(ts) spot $sv $lab: fields $F; GXY_ERRSCALE=${GXY_ERRSCALE:-} P2B_MAG_TERM=${P2B_MAG_TERM:-} GXY_GAIA_MODEL=${GXY_GAIA_MODEL:-v3real3}"
$PY -u $GX/gxy/validate_cov.py $sv 3 2 0 $F > $L/validate.log 2>&1; rc=$?; echo "$(ts) validate rc=$rc"
$PY -u $GX/gxy/apply_b.py $sv 3 2 $F > $L/apply.log 2>&1; rc=$?; echo "$(ts) apply rc=$rc"
ARM=$(GXY_SURVEY=$sv $PY -c "
import os, sys; sys.path.insert(0, '$GX'); from gxy import common as CM; from gxy import stage_b as SB
print(f'I3E2_A{SB.SIGMA_A:g}_S{SB.SIGMA_I:g}' + ('_R' if SB.RUNS else '') + CM.err_scale_tag() + SB.MAG_TAG + CM.gaia_tag() + '_pc')" 2>/dev/null | tail -1)
echo "$(ts) arm $ARM"
$PY -u $GX/gxy/repeat_pairs.py $sv $ARM $F > $L/repeat_pairs.log 2>&1; rc=$?; echo "$(ts) repeat_pairs rc=$rc"
FL=$($PY -c "
import json, glob, numpy as np, sys; sys.path.insert(0, '$GX'); from gxy.specs import SPECS
d = SPECS['$sv']['root'] / '_pool' / 'apply_$ARM'; print(json.dumps({p.split('model_')[1][:-4]: float(np.sqrt(np.load(p)['floor2'])) for p in glob.glob(str(d / 'model_*.npz'))}))" 2>/dev/null | tail -1)
echo "$(ts) floors $FL"
$PY -u $GX/gxy/errscale_explore.py $sv $ARM "$FL" $F > $L/errscale_explore.log 2>&1; rc=$?; echo "$(ts) explore rc=$rc"
$PY -u $GX/gxy/errscale_seeing.py $sv $ARM "$FL" > $L/errscale_seeing.log 2>&1; rc=$?; echo "$(ts) seeing rc=$rc"
$PY -u $GX/gxy/bright_diag.py $sv $ARM $F > $L/bright_diag.log 2>&1; rc=$?; echo "$(ts) bright_diag rc=$rc"
echo "$(ts) SPOT $sv $lab DONE"
