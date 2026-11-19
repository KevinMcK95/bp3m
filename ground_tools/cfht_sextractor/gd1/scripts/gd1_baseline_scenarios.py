"""How much would more MegaCam filters / proprietary data lengthen the GD-1 baselines?  Scenarios (frames >= 30 s,
centre within the queried strip |phi2| < 6.5, -70 < phi1 < 10), each evaluated on the same RA/Dec grid as gd1_baseline_map.py:
  A  current set: prototype + expansion + +-3 deg extension (g/r/i; on disk or downloading)
  B  A + every other PUBLIC g/r/i frame (other programmes, off-track)
  C  B + public gri (wide) and z
  D  C + public u / CaHK / narrow-band / other filters        (needs coverage/gd1_wide_planes_allfilt.csv)
  E  D + frames whose data are not yet public (proprietary; metadata visible)
Reports, within |phi2| < 3 along the covered stream and in the spur / cocoon boxes, the area-weighted median baseline and the
fraction of area with >= 5 and >= 10 yr, plus the faint PM limit (sigma_mu < 4 mas/yr, gd1_pm_depth_map relation).
Output analysis/gd1_baseline_scenarios.csv and analysis/fig_gd1_baseline_scenarios.png"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; NOW = pd.Timestamp('2026-10-24')
cur = pd.concat([pd.read_csv(G / f'coverage/{f}')[['productID']] for f in ('selected_frames.csv', 'expansion_frames.csv', 'ext3_frames.csv')]).productID
src = G / 'coverage/gd1_wide_planes_allfilt.csv'; have_all = src.exists()
P = pd.read_csv(src if have_all else G / 'coverage/gd1_wide_planes.csv')
P['band'] = P.energy_bandpassName.astype(str).str.split('.').str[0]
P['year'] = 2000 + (P.time_bounds_lower - 51544.5) / 365.25
P['rel'] = pd.to_datetime(P.dataRelease.astype(str).str[:10], errors='coerce'); P['public'] = P.rel <= NOW
P = P[(P.time_exposure >= 30) & np.isfinite(P.ra_c) & (P.phi2.abs() < 6.5)].drop_duplicates('productID')
P['cur'] = P.productID.isin(set(cur))
gri = P.band.isin(['g', 'r', 'i']); wide = P.band.isin(['gri', 'z'])
S = {'A': P.cur, 'B': P.cur | (gri & P.public), 'C': P.cur | ((gri | wide) & P.public), 'D': P.cur | P.public, 'E': P.cur | P.public | ~P.public}
print(f'planes {len(P)} ({"all filters" if have_all else "g/r/i/gri/z only -- run query_gd1_allfilt.py for D"}); current set present {P.cur.sum()} of {len(set(cur))}')
print('bands:', P.band.value_counts().to_dict()); print('not public:', (~P.public).sum(), P[~P.public].groupby('proposal_id').size().sort_values(ascending=False).head(8).to_dict())
# grid
step = 0.04; ra_g = np.arange(P.ra_c.min() - 1, P.ra_c.max() + 1, step); de_g = np.arange(P.dec_c.min() - 1, P.dec_c.max() + 1, step)
RA, DE = np.meshgrid(ra_g, de_g); ra_f, de_f = RA.ravel(), DE.ravel(); gp1, gp2 = to_gd1(ra_f, de_f)[:2]
keep = (np.abs(gp2) < 3.6) & (gp1 > -71) & (gp1 < 11); ra_f, de_f, gp1, gp2 = ra_f[keep], de_f[keep], gp1[keep], gp2[keep]
xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
tree = cKDTree(xyz(ra_f, de_f)); rmax = 2 * np.sin(np.radians(0.7) / 2)
def baseline(F):
    lo = np.full(ra_f.size, np.inf); hi = np.full(ra_f.size, -np.inf)
    for r in F.itertuples():
        idx = np.array(tree.query_ball_point(xyz([r.ra_c], [r.dec_c])[0], rmax), int)
        if idx.size == 0: continue
        dx = ((ra_f[idx] - r.ra_c + 180) % 360 - 180) * np.cos(np.radians(r.dec_c)); dy = de_f[idx] - r.dec_c
        k = idx[(np.abs(dx) <= 0.48) & (np.abs(dy) <= 0.47)]; lo[k] = np.minimum(lo[k], r.year); hi[k] = np.maximum(hi[k], r.year)
    return np.where(np.isfinite(lo), hi - lo, np.nan)
t = Table.read(G / 'analysis/master.fits').to_pandas(); kk = json.load(open(G / 'analysis/gd1_track.json'))['pm_err_scale']
t = t[np.isfinite(t.r) & (t.n_C > 0) & np.isfinite(t.cxx_C)]; sC = np.sqrt((t.cxx_C + t.cyy_C) / 2)
rb = np.arange(16.5, 24.6, 0.25); sg = np.array([np.median(sC[(t.r >= a) & (t.r < a + 0.25)]) for a in rb]); ok = np.isfinite(sg); rc, pm2 = rb[ok] + 0.125, kk * np.sqrt(2) * sg[ok]
rlim = lambda dt: np.where(dt > 0.3, np.interp(4 * np.nan_to_num(dt), pm2, rc), np.nan)
B = {s: baseline(P[m]) for s, m in S.items()}
regions = {'stream |phi2|<3, -70<phi1<10': (np.abs(gp2) < 3), 'track |phi2|<1': (np.abs(gp2) < 1), 'spur -36..-28, 0..+3': (gp1 > -36) & (gp1 < -28) & (gp2 > 0) & (gp2 < 3),
           'cocoon -38..2, 1.5<|phi2|<3': (gp1 > -38) & (gp1 < 2) & (np.abs(gp2) > 1.5) & (np.abs(gp2) < 3), 'phi1 < -45, |phi2|<3': (gp1 < -45) & (np.abs(gp2) < 3)}
rows = []
for s in S:
    for rn, rm in regions.items():
        b = B[s][rm]; cov = np.isfinite(b); bb = b[cov]
        rows.append(dict(scenario=s, region=rn, n_frames=int(S[s].sum()), covered=cov.mean(), med_base=np.median(bb) if bb.size else np.nan,
                         f5=np.mean(bb >= 5) if bb.size else np.nan, f10=np.mean(bb >= 10) if bb.size else np.nan, med_r4=np.nanmedian(rlim(bb)) if bb.size else np.nan))
R = pd.DataFrame(rows); R.to_csv(G / 'analysis/gd1_baseline_scenarios.csv', index=False); pd.set_option('display.width', 220)
print(R.pivot_table(index='region', columns='scenario', values=['covered', 'med_base', 'f5', 'f10', 'med_r4']).round(2).to_string())
fig, ax = plt.subplots(len(S), 1, figsize=(15, 2.1 * len(S) + 0.6), sharex=True, gridspec_kw=dict(hspace=0.05))
lab = {'A': 'A current set (g/r/i)', 'B': 'B + all public g/r/i', 'C': 'C + public gri, z', 'D': 'D + public u/CaHK/other' + ('' if have_all else ' (query pending)'), 'E': 'E + not-yet-public'}
for a, s in zip(ax, S):
    m = np.isfinite(B[s]); o = np.argsort(B[s][m])
    sc = a.scatter(gp1[m][o], gp2[m][o], c=B[s][m][o], s=1.5, marker='s', cmap='viridis', vmin=0, vmax=19, lw=0, rasterized=True)
    a.text(0.005, 0.9, f'{lab[s]}: {int(S[s].sum())} frames', transform=a.transAxes, fontsize=8, va='top', bbox=dict(fc='w', ec='none', alpha=0.8))
    a.set_ylim(-3.8, 3.8); a.set_aspect('equal'); a.set_facecolor('0.93'); a.axhline(0, color='0.3', ls='--', lw=0.6); a.set_ylabel(r'$\phi_2$')
ax[-1].set_xlabel(r'$\phi_1$ (deg)'); ax[0].set_xlim(-71, 11); fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.015).set_label('max MegaCam baseline (yr)')
ax[0].set_title('GD-1: longest MegaCam baseline per point for successively larger frame sets (all >= 30 s)', fontsize=10)
fig.savefig(G / 'analysis/fig_gd1_baseline_scenarios.png', dpi=140, bbox_inches='tight'); print('written')
