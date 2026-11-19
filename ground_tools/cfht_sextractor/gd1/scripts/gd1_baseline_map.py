"""Sky coverage of the GD-1 CFHT MegaCam frames (prototype selection + 10-23 expansion) in the Koposov+10 GD-1 frame,
coloured by the maximum time baseline between MegaCam frames covering each point (any band), with the number of distinct
observing years below.  Footprint = 0.96 x 0.94 deg box (MegaCam, N up) about each frame centre in the tangent plane.
Output: analysis/fig_gd1_megacam_baseline.png (+ .csv of the grid)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
e = pd.read_csv(G / 'coverage/expansion_frames.csv'); s = pd.read_csv(G / 'coverage/selected_frames.csv')
x = pd.read_csv(G / 'coverage/ext3_frames.csv') if (G / 'coverage/ext3_frames.csv').exists() else s.iloc[:0]   # +-3 deg spur/cocoon extension (10-24)
cols = ['productID', 'band', 'year', 'ra_c', 'dec_c', 'role']
F = pd.concat([s[cols], e[cols], x[cols]]).drop_duplicates('productID').reset_index(drop=True)
print(f'{len(F)} unique MegaCam frames ({len(s)} prototype + {len(e)} expansion + {len(x)} +-3 deg extension); years {F.year.min():.1f}-{F.year.max():.1f}')
p1, p2 = to_gd1(F.ra_c.to_numpy(), F.dec_c.to_numpy())[:2]; F['phi1'], F['phi2'] = p1, p2
# grid in RA/Dec (fine), evaluated in the tangent plane of each frame; plotted in phi1/phi2
step = 0.04; ra_g = np.arange(F.ra_c.min() - 1.0, F.ra_c.max() + 1.0, step); de_g = np.arange(F.dec_c.min() - 1.0, F.dec_c.max() + 1.0, step)
RA, DE = np.meshgrid(ra_g, de_g); ra_f, de_f = RA.ravel(), DE.ravel()
xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
tree = cKDTree(xyz(ra_f, de_f)); rmax = 2 * np.sin(np.radians(0.7) / 2)
ymin = np.full(ra_f.size, np.inf); ymax = np.full(ra_f.size, -np.inf); years = [set() for _ in range(ra_f.size)]; nfr = np.zeros(ra_f.size, int)
for r in F.itertuples():
    idx = np.array(tree.query_ball_point(xyz([r.ra_c], [r.dec_c])[0], rmax), int)
    if idx.size == 0: continue
    dx = (ra_f[idx] - r.ra_c + 180) % 360 - 180; dx *= np.cos(np.radians(r.dec_c)); dy = de_f[idx] - r.dec_c
    k = idx[(np.abs(dx) <= 0.48) & (np.abs(dy) <= 0.47)]
    ymin[k] = np.minimum(ymin[k], r.year); ymax[k] = np.maximum(ymax[k], r.year); nfr[k] += 1
    for j in k: years[j].add(int(np.floor(r.year)))
cov = nfr > 0; base = np.where(cov, ymax - ymin, np.nan); nyr = np.array([len(y) for y in years], float); nyr[~cov] = np.nan
gp1, gp2 = to_gd1(ra_f, de_f)[:2]
pd.DataFrame(dict(ra=ra_f[cov], dec=de_f[cov], phi1=gp1[cov], phi2=gp2[cov], n_frames=nfr[cov], year_min=ymin[cov], year_max=ymax[cov], baseline_yr=base[cov], n_years=nyr[cov])).to_csv(G / 'analysis/gd1_megacam_baseline_grid.csv', index=False)
inw = cov & (np.abs(gp2) < 3)
print(f'covered area {cov.sum() * step**2 * np.mean(np.cos(np.radians(de_f[cov]))):.0f} deg2; within |phi2|<3: baseline median {np.nanmedian(base[inw]):.1f} yr, '
      f'>= 5 yr {np.mean(base[inw] >= 5) * 100:.0f} %, >= 10 yr {np.mean(base[inw] >= 10) * 100:.0f} %, single epoch (< 0.5 yr) {np.mean(base[inw] < 0.5) * 100:.0f} %')
for lo, hi in ((-100, -60), (-60, -40), (-40, -20), (-20, 0), (0, 20)):
    m = inw & (gp1 >= lo) & (gp1 < hi)
    if m.sum(): print(f'  phi1 [{lo},{hi}): covered {m.sum() * step**2:.0f} deg2-ish, baseline median {np.nanmedian(base[m]):.1f}, max {np.nanmax(base[m]):.1f} yr')
mem = pd.read_csv(G / 'analysis/gd1_members_pwb18box_footprint_DM14.5.csv') if (G / 'analysis/gd1_members_pwb18box_footprint_DM14.5.csv').exists() else None
fig, ax = plt.subplots(2, 1, figsize=(15, 7.6), sharex=True, gridspec_kw=dict(hspace=0.08))
o = np.argsort(base[cov])
sc = ax[0].scatter(gp1[cov][o], gp2[cov][o], c=base[cov][o], s=2.2, marker='s', cmap='viridis', vmin=0, vmax=np.ceil(np.nanmax(base)), linewidths=0, rasterized=True)
cb = fig.colorbar(sc, ax=ax[0], pad=0.01, fraction=0.025); cb.set_label('max MegaCam baseline (yr)')
sc2 = ax[1].scatter(gp1[cov], gp2[cov], c=nyr[cov], s=2.2, marker='s', cmap='magma_r', vmin=0.5, vmax=max(6.5, np.nanmax(nyr) + 0.5), linewidths=0, rasterized=True)
cb2 = fig.colorbar(sc2, ax=ax[1], pad=0.01, fraction=0.025); cb2.set_label('distinct observing years')
for a in ax:
    a.axhline(0, color='0.3', ls='--', lw=0.8)
    if mem is not None and {'phi1', 'phi2'} <= set(mem.columns): a.scatter(mem.phi1, mem.phi2, s=4, c='red', lw=0, label='GD-1 members (CFHT + Gaia, PWB18 box)')
    a.set_ylabel(r'$\phi_2$ (deg)'); a.set_ylim(-6, 6); a.set_aspect('equal'); a.set_facecolor('0.93')
ax[1].set_xlabel(r'$\phi_1$ (deg)'); ax[0].set_xlim(np.nanmin(gp1[cov]) - 1, np.nanmax(gp1[cov]) + 1)
if mem is not None: ax[0].legend(loc='upper left', fontsize=8, framealpha=0.9)
ax[0].set_title(f'GD-1 CFHT MegaCam coverage incl. the +-3 deg spur/cocoon extension: {len(F)} frames {F.year.min():.0f}-{F.year.max():.0f} (all bands); colour = longest baseline between frames covering each point', fontsize=10)
fig.savefig(G / 'analysis/fig_gd1_megacam_baseline.png', dpi=150, bbox_inches='tight'); print('written', G / 'analysis/fig_gd1_megacam_baseline.png')
