"""11-02: regression of calib_ps1_full.py (pilot tiles, 2 chunks) against the 10-29 pilot (calib_ps1.py): summary tables and every
calibrated detection (joined on detectID).  Prints max differences; writes calib_ps1_full_regress/regress_compare.csv."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from gd1_common import GD1_DIR as G   # $GROUND_WORK_ROOT/cfht_sextractor/gd1
G = Path(G); A = G / 'calib_ps1'; B = G / 'calib_ps1_full_regress'
rows = []
def cmp(name, a, b, keys, cols):
    m = a.merge(b, on=keys, how='outer', suffixes=('_p', '_f'), indicator=True)
    r = dict(table=name, n_pilot=len(a), n_full=len(b), only_pilot=int((m._merge == 'left_only').sum()), only_full=int((m._merge == 'right_only').sum()))
    s = m[m._merge == 'both']
    for c in cols:
        x, y = s[f'{c}_p'].to_numpy(float), s[f'{c}_f'].to_numpy(float)
        d = np.abs(x - y); fin = np.isfinite(x) & np.isfinite(y)
        r[f'maxabs_{c}'] = float(np.nanmax(d)) if fin.any() else np.nan
        r[f'maxrel_{c}'] = float(np.nanmax(d[fin] / np.maximum(np.abs(x[fin]), 1e-300))) if fin.any() else np.nan
        r[f'nan_mismatch_{c}'] = int((np.isfinite(x) != np.isfinite(y)).sum())
    rows.append(r); print(r, flush=True)
cmp('cv_scores', pd.read_csv(A / 'cv_scores_s010.csv'), pd.read_csv(B / 'cv_scores_s010.csv'), ['model', 'filt'], ['n_det', 'a', 'floor_mas', 'nll', 'chi2dof'])
cmp('apply_summary', pd.read_csv(A / 'apply_summary.csv'), pd.read_csv(B / 'apply_summary.csv'), ['filt'], ['a', 'floor_mas', 'weights_floor', 'n_images', 'n_exposures', 'rows', 'usable', 'out'])
sa = pd.read_csv(A / 'apply_summary.csv').set_index('filt').mag_scale; sb = pd.read_csv(B / 'apply_summary.csv').set_index('filt').mag_scale
for f in sa.index:
    x, y = json.loads(sa[f]), json.loads(sb[f]); print(f, 'mag_scale keys equal', list(x) == list(y), 'max |ds|', max(abs(x[k] - y[k]) for k in x) if list(x) == list(y) else 'n/a')
cmp('validation', pd.read_csv(A / 'validation.csv'), pd.read_csv(B / 'validation.csv'), ['test', 'filt', 'm_lo', 'm_hi'], ['n', 'pull_sd', 'pull_mu_x', 'pull_mu_y'])
cmp('season_cov', pd.read_csv(A / 'season_cov.csv'), pd.read_csv(B / 'season_cov.csv'), ['cls', 'G_lo', 'G_hi'], ['n_stars', 'n_pairs', 'cov_mas2', 'rho'])
ma, mb = json.load(open(A / 'season_model.json')), json.load(open(B / 'season_model.json'))
print('season_model rho_obj', ma['rho_obj'], mb['rho_obj'], 'rho_season max |d|', np.max(np.abs(np.array(ma['rho_season']) - np.array(mb['rho_season']))))
cols = ['detectID', 'ra_cal', 'dec_cal', 'var_pred', 'cxx', 'n_cal_image', 'point', 'frameID']
fa = sorted(glob.glob(str(G / 'external/ps1_dr2_cal/tile_*.parquet'))); fb = sorted(glob.glob(str(G / 'external/ps1_dr2_cal_fullregress/tile_*.parquet')))
print('tile files pilot / full', len(fa), len(fb), 'same names', [Path(f).name for f in fa] == [Path(f).name for f in fb])
Da = pd.concat([pd.read_parquet(f, columns=cols).assign(tile=Path(f).name) for f in fa], ignore_index=True)
Db = pd.concat([pd.read_parquet(f, columns=cols).assign(tile=Path(f).name) for f in fb], ignore_index=True)
print('detections pilot / full', len(Da), len(Db), 'dup detectID', int(Da.detectID.duplicated().sum()), int(Db.detectID.duplicated().sum()))
Da['tilekey'] = Da.tile; Db['tilekey'] = Db.tile
m = Da.merge(Db, on='detectID', how='outer', suffixes=('_p', '_f'), indicator=True)
s = m[m._merge == 'both']
print('only pilot', int((m._merge == 'left_only').sum()), 'only full', int((m._merge == 'right_only').sum()),
      'same tile', bool((s.tile_p == s.tile_f).all()), 'same point flag', bool((s.point_p == s.point_f).all()), 'same n_cal', bool((s.n_cal_image_p == s.n_cal_image_f).all()))
dra = (s.ra_cal_p - s.ra_cal_f) * np.cos(np.radians(s.dec_cal_p)) * 3.6e9; dde = (s.dec_cal_p - s.dec_cal_f) * 3.6e9   # micro-arcsec
rows.append(dict(table='detections', n_pilot=len(Da), n_full=len(Db), only_pilot=int((m._merge == 'left_only').sum()), only_full=int((m._merge == 'right_only').sum()),
                 maxabs_ra_uas=float(np.abs(dra).max()), maxabs_dec_uas=float(np.abs(dde).max()), n_pos_bitidentical=int(((s.ra_cal_p == s.ra_cal_f) & (s.dec_cal_p == s.dec_cal_f)).sum()),
                 maxabs_var_pred=float(np.abs(s.var_pred_p - s.var_pred_f).max()), maxrel_cxx=float((np.abs(s.cxx_p - s.cxx_f) / s.cxx_p).max())))
print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(B / 'regress_compare.csv', index=False)
