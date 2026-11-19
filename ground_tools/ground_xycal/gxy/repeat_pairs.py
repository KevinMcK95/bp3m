#!/usr/bin/env python3
"""Gaia-free precision test (Rubin design T3) on the v0 calibrated positions (apply_b.py): repeat pairs of NON-Gaia point sources.
Pairs: the same survey object (obj >= 0, no Gaia match on any detection), same band, two different exposures, |dt| <= DT_MAX days
(60 d: a 10 mas/yr star moves < 1.7 mas), each detection used in at most one pair per band (consecutive in time) so the pairs are
independent.  Per pair d = p1 - p2 [mas, alpha*, delta]; predicted C = C1 + C2.  The static instrument cancels in a pair, so this
tests the exposure-level model + noise model, with no Gaia anywhere.  Same pairs with the survey's own ra / dec (srv, its quoted
errors) for comparison.
Per magnitude bin and axis: n, robust sd of d [mas], pull sd = robust sd of d / sqrt(C_axis), ML excess s (<d^2 / (C + 2 s^2)> = 1).
Output fields/<sv>/<F>/apply_<arm>/repeat_pairs.csv.  Usage: repeat_pairs.py <survey> <arm> <field> ..."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
DT_MAX = 60.0; MB = [14, 17, 18, 19, 20, 21, 22, 23]


def ml_excess(d, c):
    g = lambda s2: np.mean(d ** 2 / (c + 2 * s2)) - 1
    if not len(d) or g(0.0) <= 0: return 0.0
    lo, hi = -4.0, 8.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if g(10 ** mid) > 0: lo = mid
        else: hi = mid
    return float(np.sqrt(10 ** hi))


def run(sv, arm, f):
    d = SPECS[sv]['root'] / f; Q = pd.read_parquet(d / f'apply_{arm}' / 'cal.parquet')
    D = pd.read_parquet(d / 'det.parquet', columns=['sourceId', 'raErr', 'decErr'])
    Q = Q.merge(D, on='sourceId', how='left', validate='one_to_one')
    g_obj = Q.groupby('obj').gaia_row.transform('max'); Q = Q[Q.fitted & Q.point & (Q.obj >= 0) & (g_obj < 0)]
    Q = Q.sort_values(['obj', 'band', 'mjd']).reset_index(drop=True)
    same = (Q.obj.values[1:] == Q.obj.values[:-1]) & (Q.band.values[1:] == Q.band.values[:-1]) & (Q.visit.values[1:] != Q.visit.values[:-1]) & \
           (np.abs(Q.mjd.values[1:] - Q.mjd.values[:-1]) <= DT_MAX)
    i = np.where(same)[0]; keep = []; used = set()
    for a in i:                                                         # disjoint consecutive pairs
        if a in used or a + 1 in used: continue
        keep.append(a); used.update((a, a + 1))
    a = np.array(keep, int); b = a + 1
    cd = np.cos(np.radians(Q.dec_cal.values[a]))
    dx = ((Q.ra_cal.values[a] - Q.ra_cal.values[b] + 180) % 360 - 180) * cd * CM.MAS; dy = (Q.dec_cal.values[a] - Q.dec_cal.values[b]) * CM.MAS
    cx = Q.cxx.values[a] + Q.cxx.values[b]; cy = Q.cyy.values[a] + Q.cyy.values[b]
    sx = ((Q.ra_srv.values[a] - Q.ra_srv.values[b] + 180) % 360 - 180) * cd * CM.MAS; sy = (Q.dec_srv.values[a] - Q.dec_srv.values[b]) * CM.MAS
    scx = (Q.raErr.values[a] ** 2 + Q.raErr.values[b] ** 2) * CM.MAS ** 2; scy = (Q.decErr.values[a] ** 2 + Q.decErr.values[b] ** 2) * CM.MAS ** 2
    m = np.maximum(Q.mag.values[a], Q.mag.values[b]); band = Q.band.values[a]; rows = []
    rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan
    for bd in sorted(set(band)):
        for lo, hi in zip(MB[:-1], MB[1:]):
            s = (band == bd) & (m >= lo) & (m < hi)
            if s.sum() < 20: continue
            r = dict(survey=sv, field=f, band=bd, m_lo=lo, m_hi=hi, n=int(s.sum()))
            for nm, (vx, vy, ccx, ccy) in (('ours', (dx, dy, cx, cy)), ('srv', (sx, sy, scx, scy))):
                r[f'{nm}_rsd_x'] = rsd(vx[s]); r[f'{nm}_rsd_y'] = rsd(vy[s])
                r[f'{nm}_pull_x'] = rsd(vx[s] / np.sqrt(ccx[s])); r[f'{nm}_pull_y'] = rsd(vy[s] / np.sqrt(ccy[s]))
                r[f'{nm}_exml_x'] = ml_excess(vx[s], ccx[s]); r[f'{nm}_exml_y'] = ml_excess(vy[s], ccy[s])
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(d / f'apply_{arm}' / 'repeat_pairs.csv', index=False)
    CM.log(f'{sv} {f}: {len(a):,} independent repeat pairs (non-Gaia point sources, |dt| <= {DT_MAX:g} d)')
    if not len(R): CM.log(f'  {sv} {f}: < 20 pairs in every band / magnitude bin -- no test'); return
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(R[['band', 'm_lo', 'n', 'ours_rsd_x', 'ours_rsd_y', 'ours_pull_x', 'ours_pull_y', 'srv_rsd_x', 'srv_rsd_y', 'srv_pull_x', 'srv_pull_y']].round(2).to_string(index=False))


if __name__ == '__main__':
    sv, arm = sys.argv[1], sys.argv[2]
    for f in sys.argv[3:]: run(sv, arm, f)
