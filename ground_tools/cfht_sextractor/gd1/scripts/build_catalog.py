"""Merge per-frame calibrated catalogues (astrom/*.fits) into one master catalogue with per-epoch positions,
two-epoch proper motions (legacy 2003-2010 -> CFIS 2017-2022) and multi-band photometry.

Master list = CFIS-r detections, merged frame by frame (0.3" NN). Legacy and de Boer detections are attached
to the master by NN within 0.6" (legacy, allows 30 mas/yr over 16 yr) / 0.4" (de Boer 2015-16).
Per epoch: scalar-weighted mean offset and epoch (w = 2 / tr C), C_mean = sum w^2 C / (sum w)^2.
PM = (pos_CFIS - pos_legacy) / (t_CFIS - t_legacy);  C_pm = (C_CFIS + C_legacy) / dt^2.
Photometry: inverse-variance mean MAG_PSF per band (g: legacy + de Boer, r: CFIS only, i: legacy), Elixir ZPs.
DCR: positions corrected by k (c - 1) per frame, c = Gaia BP-RP or a g-r based proxy; legacy positions use r/i frames only.
Output: analysis/master.fits"""
import glob, numpy as np, pandas as pd
from astropy.table import Table
from scipy.spatial import cKDTree
from gd1_common import G1      # $GROUND_WORK_ROOT/cfht_sextractor/gd1
fs = sorted(glob.glob(f'{G1}/astrom/*.fits'))
cats = []
for f in fs:
    t = Table.read(f)
    m = t.meta
    d = t.to_pandas()
    if len(d) == 0:
        continue
    d['year'] = m['YEAR']; d['band'] = m['BAND']; d['exp'] = m['EXP']
    d['kx'] = m.get('DCR_KX', 0.0); d['ky'] = m.get('DCR_KY', 0.0)
    d['ep'] = 'C' if m['YEAR'] >= 2017 else ('D' if m['YEAR'] >= 2014 else 'L')
    cats.append(d)
print('frames', len(cats), {e: sum(c.ep.iloc[0] == e for c in cats) for e in 'LDC'})
ra0, dec0 = np.median(np.concatenate([c.ra.values for c in cats])), np.median(np.concatenate([c.dec.values for c in cats]))
def xy(ra, dec):  # local flat coordinates in deg (sufficient for matching)
    return (ra - ra0) * np.cos(np.radians(dec)), dec - dec0
# --- master from CFIS frames
mra, mdec = np.array([]), np.array([])
rows = []
for c in [c for c in cats if c.ep.iloc[0] == 'C']:
    x, y = xy(c.ra.values, c.dec.values)
    if len(mra):
        mx, my = xy(mra, mdec)
        d, j = cKDTree(np.c_[mx, my]).query(np.c_[x, y], distance_upper_bound=0.3 / 3600)
        ok = np.isfinite(d)
    else:
        ok = np.zeros(len(c), bool); j = np.zeros(len(c), int)
    new = np.where(~ok)[0]
    ids = np.where(ok, j, -1)
    ids[new] = len(mra) + np.arange(len(new))
    mra = np.concatenate([mra, c.ra.values[new]]); mdec = np.concatenate([mdec, c.dec.values[new]])
    rows.append(c.assign(mid=ids))
mx, my = xy(mra, mdec); tree = cKDTree(np.c_[mx, my])
for c in [c for c in cats if c.ep.iloc[0] != 'C']:
    x, y = xy(c.ra.values, c.dec.values)
    d, j = tree.query(np.c_[x, y], distance_upper_bound=(0.6 if c.ep.iloc[0] == 'L' else 0.4) / 3600)
    ok = np.isfinite(d)
    rows.append(c[ok].assign(mid=j[ok]))
A = pd.concat(rows, ignore_index=True)
del rows, cats
print('detections attached', len(A), 'master sources', len(mra))
# drop master ids with two detections from the same frame (ambiguous pairs)
dup = A.duplicated(['mid', 'exp'], keep=False)
bad = set(A.mid[dup]); A = A[~A.mid.isin(bad)]
print('dropped ambiguous', len(bad))
cosd = np.cos(np.radians(mdec[A.mid.values]))
A['dx'] = (A.ra.values - mra[A.mid.values]) * cosd * 3.6e6
A['dy'] = (A.dec.values - mdec[A.mid.values]) * 3.6e6
A['w'] = 2.0 / (A.cxx + A.cyy)
out = pd.DataFrame(index=np.arange(len(mra)))
out['ra_m'], out['dec_m'] = mra, mdec
# photometry
P = A[(A.mag_psf < 90) & (A.magerr_psf > 0)]
P = P.assign(iw=1 / P.magerr_psf ** 2)
for b in 'gri':
    s = P[(P.band == b) & ((P.ep == 'C') if b == 'r' else True)]   # r: CFIS only (one filter generation, deepest)
    g = s.assign(wm=s.iw * s.mag_psf).groupby('mid')[['iw', 'wm']].sum()
    out.loc[g.index, b] = g.wm / g.iw; out.loc[g.index, f'{b}err'] = 1 / np.sqrt(g.iw)
    out.loc[g.index, f'n_{b}'] = s.groupby('mid').size()
# colour proxy for the DCR correction: Gaia BP-RP if matched, else a linear map of CFHT (g-r) fitted on Gaia stars
import glob as _g
gaia = pd.concat([pd.read_csv(f, usecols=['source_id', 'bp_rp']) for f in _g.glob(f'{G1}/gaia/p*.csv')]).drop_duplicates('source_id').set_index('source_id')
gid0 = A[A.gaia_id > 0].groupby('mid').gaia_id.first()
out['bprp'] = np.nan
out.loc[gid0.index, 'bprp'] = gaia.bp_rp.reindex(gid0.values).values
gr = out.g - out.r
cal = np.isfinite(out.bprp) & np.isfinite(gr) & (out.gerr < 0.03) & (out.rerr < 0.03)
cfit = np.polyfit(gr[cal], out.bprp[cal], 1) if cal.sum() > 100 else np.array([1.0, 0.25])
out['colour'] = np.where(np.isfinite(out.bprp), out.bprp, np.where(np.isfinite(gr), np.polyval(cfit, gr), 1.0))
out['colour'] = out.colour.clip(0, 3.5)
print('BP-RP from g-r:', np.round(cfit, 3))
cc = out.colour.values[A.mid.values] - 1.0
A['dx'] += A.kx * cc; A['dy'] += A.ky * cc
for ep in 'LC':
    s = A[(A.ep == ep) & A.band.isin(['r', 'i'])]   # positions: r/i only (g-band DCR residuals are larger)
    g = s.assign(wx=s.w * s.dx, wy=s.w * s.dy, wt=s.w * s.year, w2xx=s.w ** 2 * s.cxx, w2yy=s.w ** 2 * s.cyy, w2xy=s.w ** 2 * s.cxy).groupby('mid')
    S = g[['w', 'wx', 'wy', 'wt', 'w2xx', 'w2yy', 'w2xy']].sum()
    out.loc[S.index, f'x_{ep}'] = S.wx / S.w; out.loc[S.index, f'y_{ep}'] = S.wy / S.w; out.loc[S.index, f't_{ep}'] = S.wt / S.w
    out.loc[S.index, f'cxx_{ep}'] = S.w2xx / S.w ** 2; out.loc[S.index, f'cyy_{ep}'] = S.w2yy / S.w ** 2; out.loc[S.index, f'cxy_{ep}'] = S.w2xy / S.w ** 2
    out.loc[S.index, f'n_{ep}'] = g.size()
dt = out.t_C - out.t_L
out['pmra'] = (out.x_C - out.x_L) / dt; out['pmdec'] = (out.y_C - out.y_L) / dt
out['pm_cxx'] = (out.cxx_C + out.cxx_L) / dt ** 2; out['pm_cyy'] = (out.cyy_C + out.cyy_L) / dt ** 2; out['pm_cxy'] = (out.cxy_C + out.cxy_L) / dt ** 2
out['dt'] = dt
# calibrated position at the CFIS epoch
out['ra'] = out.ra_m + out.x_C / 3.6e6 / np.cos(np.radians(out.dec_m)); out['dec'] = out.dec_m + out.y_C / 3.6e6
# morphology from CFIS r detections (inverse-variance mean SPREAD_MODEL)
s = A[(A.ep == 'C') & (A.spreaderr_model > 0)]
s = s.assign(iw=1 / s.spreaderr_model ** 2)
g = s.assign(ws=s.iw * s.spread_model).groupby('mid')[['iw', 'ws']].sum()
out.loc[g.index, 'spread'] = g.ws / g.iw; out.loc[g.index, 'spreaderr'] = 1 / np.sqrt(g.iw)
out['class_star'] = A[A.ep == 'C'].groupby('mid').class_star.median()
gid = A[A.gaia_id > 0].groupby('mid').gaia_id.agg(lambda x: x.mode().iloc[0])
out['gaia_id'] = -1; out.loc[gid.index, 'gaia_id'] = gid.values
out = out.drop(columns=[c for c in out.columns if c.startswith(('x_', 'y_'))])
Table.from_pandas(out.reset_index(names='mid')).write(f'{G1}/analysis/master.fits', overwrite=True)
print('master written', len(out), 'with PM', np.isfinite(out.pmra).sum(), 'with g&r', (np.isfinite(out.g) & np.isfinite(out.r)).sum())
