"""10-29: PS1 correlation model for the season normal points, from calib_ps1/season_cov.csv (ps1_season_cov.py, held-out Gaia stars).
Correlations are in units of the per-detection error model (sqrt(v_i v_j)).  rho_obj (shared by every PS1 detection of an object,
across seasons) = the star-weighted mean of the different-season bins (one constant: the per-bin values 0.029-0.053 scatter without a
trend); rho_season(m) and rho_night(m) = the same-season (other night) and same-night totals per G bin minus rho_obj, clipped at 0.
Writes calib_ps1/season_model.json (used by build_full_v2.py GD1_PS1_EPOCH=1; G bin centres serve as PS1 detection-mag knots)."""
import json, numpy as np, pandas as pd
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
Q = GD1_DIR / 'calib_ps1'; T = pd.read_csv(Q / 'season_cov.csv')
d = T[T.cls == 'diff_season']; ro = float(np.average(d.rho, weights=d.n_stars))
out = dict(rho_obj=ro, knots_m=[], rho_season=[], rho_night=[], source='season_cov.csv (held-out Gaia stars, PS1 pilot)')
for (lo, hi), g in T.groupby(['G_lo', 'G_hi']):
    r = g.set_index('cls').rho
    out['knots_m'].append(0.5 * (lo + hi)); out['rho_season'].append(max(float(r['same_season']) - ro, 0.0)); out['rho_night'].append(max(float(r['same_night']) - ro, 0.0))
json.dump(out, open(Q / 'season_model.json', 'w'), indent=1); print(json.dumps(out, indent=1))
