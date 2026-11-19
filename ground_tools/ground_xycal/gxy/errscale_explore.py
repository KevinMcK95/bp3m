#!/usr/bin/env python3
"""Exploration for the repeat-pair error-scale term (11-06; user approved "a per-band magnitude-dependent scale on J C_pix J^T").
Pairs exactly as repeat_pairs.py (same survey object, no Gaia on any detection, point, same band, different exposures, |dt| <= 60 d,
disjoint consecutive pairs).  Per pair and axis: d, C = C1 + C2 (apply_b covariance), floor part 2 f_b^2 (pooled stage B floor of the
band), pixel part C - 2 f^2 (includes the small DCR colour variance).  Reports, per band:
  (1) pull sd binned by magnitude, pixel fraction of C, seeing, psfChiSq, local density, airmass, exposure time, epoch, field;
  (2) ML fits of three noise models on the pair differences: k^2 C_pix + 2 f^2 ('k'), C_pix + 2 (f^2 + s^2) ('s'), k^2 C_pix + 2 (f^2 + s^2) ('k+s'),
      with the held-out (odd obj) pull sd for each (fit on even obj).
Usage: errscale_explore.py <survey> <arm> <floors json: {"g": 40.19, ...}> <field> ..."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
DT_MAX = 60.0


def pairs(sv, arm, f):
    d = SPECS[sv]['root'] / f; Q = pd.read_parquet(d / f'apply_{arm}' / 'cal.parquet')
    D = pd.read_parquet(d / 'det.parquet', columns=['sourceId', 'xErr', 'yErr', 'psfChiSq'] if sv == 'ps1' else ['sourceId', 'xErr', 'yErr'])
    I = pd.read_parquet(d / 'img.parquet'); I = I[[c for c in ['visit', 'detector', 'seeing', 'airmass', 'exptime', 'n_src', 'xSize', 'ySize'] if c in I.columns]]   # 11-07: exptime optional (Rubin, SDSS)
    if 'exptime' not in I: I = I.assign(exptime=np.nan)
    Q = Q.merge(D, on='sourceId', how='left', validate='one_to_one').merge(I, on=['visit', 'detector'], how='left')
    g_obj = Q.groupby('obj').gaia_row.transform('max'); Q = Q[Q.fitted & Q.point & (Q.obj >= 0) & (g_obj < 0)]
    Q = Q.sort_values(['obj', 'band', 'mjd']).reset_index(drop=True)
    same = (Q.obj.values[1:] == Q.obj.values[:-1]) & (Q.band.values[1:] == Q.band.values[:-1]) & (Q.visit.values[1:] != Q.visit.values[:-1]) & \
           (np.abs(Q.mjd.values[1:] - Q.mjd.values[:-1]) <= DT_MAX)
    i = np.where(same)[0]; keep = []; used = set()
    for a in i:
        if a in used or a + 1 in used: continue
        keep.append(a); used.update((a, a + 1))
    a = np.array(keep, int); b = a + 1; cd = np.cos(np.radians(Q.dec_cal.values[a]))
    P = pd.DataFrame(dict(field=f, band=Q.band.values[a], obj=Q.obj.values[a],
                          dx=((Q.ra_cal.values[a] - Q.ra_cal.values[b] + 180) % 360 - 180) * cd * CM.MAS, dy=(Q.dec_cal.values[a] - Q.dec_cal.values[b]) * CM.MAS,
                          cx=Q.cxx.values[a] + Q.cxx.values[b], cy=Q.cyy.values[a] + Q.cyy.values[b],
                          mag=np.maximum(Q.mag.values[a], Q.mag.values[b]), seeing=0.5 * (Q.seeing.values[a] + Q.seeing.values[b]),
                          airmass=0.5 * (Q.airmass.values[a] + Q.airmass.values[b]), exptime=0.5 * (Q.exptime.values[a] + Q.exptime.values[b]),
                          dens=0.5 * (Q.n_src.values[a] + Q.n_src.values[b]), mjd=Q.mjd.values[a],
                          chi=np.maximum(Q.psfChiSq.values[a], Q.psfChiSq.values[b]) if 'psfChiSq' in Q else np.nan,
                          pixerr=np.sqrt(0.5 * (Q.xErr.values[a] ** 2 + Q.yErr.values[a] ** 2 + Q.xErr.values[b] ** 2 + Q.yErr.values[b] ** 2))))
    return P


def nll(d2, cp, cf, k, s2):
    c = k ** 2 * cp + cf + 2 * s2; return 0.5 * np.sum(d2 / c + np.log(c))


def fit(P, fl2, model):
    d2 = np.r_[P.dx ** 2, P.dy ** 2]; c = np.r_[P.cx, P.cy]; cf = np.full_like(c, 2 * fl2); cp = np.maximum(c - cf, 1e-3)
    if model == 'k': fun = lambda t: nll(d2, cp, cf, np.exp(t[0]), 0.0); t0 = [0.0]
    elif model == 's': fun = lambda t: nll(d2, cp, cf, 1.0, np.exp(t[0])); t0 = [np.log(100.0)]
    else: fun = lambda t: nll(d2, cp, cf, np.exp(t[0]), np.exp(t[1])); t0 = [0.0, np.log(100.0)]
    r = minimize(fun, t0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3, maxiter=2000))
    k = np.exp(r.x[0]) if model != 's' else 1.0; s = np.sqrt(np.exp(r.x[-1])) if model != 'k' else 0.0
    return k, s


def pull(P, fl2, k, s):
    cf = 2 * fl2; rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    cx = k ** 2 * np.maximum(P.cx - cf, 1e-3) + cf + 2 * s ** 2; cy = k ** 2 * np.maximum(P.cy - cf, 1e-3) + cf + 2 * s ** 2
    return rsd(np.r_[P.dx / np.sqrt(cx), P.dy / np.sqrt(cy)])


if __name__ == '__main__':
    sv, arm, FL = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); P = pd.concat([pairs(sv, arm, f) for f in sys.argv[4:]], ignore_index=True)
    out = CM.ROOT / 'errscale'; out.mkdir(exist_ok=True); P.to_parquet(out / f'pairs_{sv}_{arm}.parquet', index=False)
    rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 20 else np.nan
    P['zx'] = P.dx / np.sqrt(P.cx); P['zy'] = P.dy / np.sqrt(P.cy)
    for b in sorted(P.band.unique()):
        Pb = P[P.band == b]; fl2 = FL[b] ** 2; Pb = Pb.assign(pixfrac=1 - 2 * fl2 / (0.5 * (Pb.cx + Pb.cy)))
        print(f'\n=== {sv} band {b}: {len(Pb):,} pairs, floor {FL[b]:.1f} mas, overall pull sd {rsd(np.r_[Pb.zx, Pb.zy]):.3f}')
        for col, q in (('mag', None), ('pixfrac', None), ('seeing', None), ('chi', None), ('dens', None), ('airmass', None), ('exptime', None), ('mjd', None), ('field', 'cat')):
            if Pb[col].isna().all(): continue
            grp = Pb[col] if q == 'cat' else pd.qcut(Pb[col], 5, duplicates='drop')
            t = Pb.groupby(grp, observed=True).apply(lambda g: pd.Series(dict(n=len(g), pull=rsd(np.r_[g.zx, g.zy]))), include_groups=False)
            print(f'  {col:8s} ' + '  '.join(f'{str(i)[:18]:>18s}: {r.pull:.2f} ({int(r.n)})' for i, r in t.iterrows()))
        tr, te = Pb[Pb.obj % 2 == 0], Pb[Pb.obj % 2 == 1]
        print(f'  held-out pull sd, no scale: {pull(te, fl2, 1.0, 0.0):.3f}')
        for m in ('k', 's', 'k+s'):
            k, s = fit(tr, fl2, m); print(f'  model {m:4s}: k = {k:.3f}, s = {s:6.1f} mas -> held-out pull sd {pull(te, fl2, k, s):.3f}; by mag ' +
                                          ' '.join(f'{lo}:{pull(te[(te.mag >= lo) & (te.mag < lo + 1)], fl2, k, s):.2f}' for lo in range(18, 23) if ((te.mag >= lo) & (te.mag < lo + 1)).sum() > 50))
