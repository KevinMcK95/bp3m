"""Expected MegaCam-only PM depth along GD-1: for each sky cell with longest MegaCam baseline dt (analysis/
gd1_megacam_baseline_grid.csv), the faintest r0 at which the per-axis PM error 1.244 * sqrt(2) * sigma_pos(r) / dt stays below
4 and 2 mas/yr.  sigma_pos(r) = median per-epoch position error of the CFIS-era epoch in the prototype catalogue
(analysis/master.fits; 1.244 = the validated PM-error scale of the prototype).  Two-epoch approximation (more frames per
epoch only help); de Boer 50 s frames are ~0.5 mag shallower than the prototype CFIS epoch.
Output analysis/fig_gd1_pm_depth.png"""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
t = Table.read(G / 'analysis/master.fits').to_pandas(); k = json.load(open(G / 'analysis/gd1_track.json'))['pm_err_scale']
t = t[np.isfinite(t.r) & (t.n_C > 0) & np.isfinite(t.cxx_C)]; sC = np.sqrt((t.cxx_C + t.cyy_C) / 2)
rb = np.arange(16.5, 24.6, 0.25); sig = np.array([np.median(sC[(t.r >= a) & (t.r < a + 0.25)]) for a in rb]); rc = rb + 0.125
ok = np.isfinite(sig); rc, sig = rc[ok], sig[ok]; pm2 = k * np.sqrt(2) * sig            # mas, x dt -> mas/yr
def rlim(dt, thr): return np.interp(thr * dt, pm2, rc, left=rc[0], right=rc[-1]) if dt > 0.3 else np.nan
print('per-axis PM error (mas/yr) vs r0 and baseline:'); print('  r0   ' + ''.join(f'{d:>7.0f}yr' for d in (2, 3, 5, 9, 15)))
for r in (19, 20, 21, 22, 23): s = np.interp(r, rc, pm2); print(f'  {r:<4d} ' + ''.join(f'{s / d:9.2f}' for d in (2, 3, 5, 9, 15)))
print('faintest r0 with sigma_pm < 4 / < 2 mas/yr: ' + ', '.join(f'{d} yr: {rlim(d, 4):.1f} / {rlim(d, 2):.1f}' for d in (2, 3, 5, 9, 15)))
g = pd.read_csv(G / 'analysis/gd1_megacam_baseline_grid.csv'); g['r4'] = [rlim(d, 4) for d in g.baseline_yr]; g['r2'] = [rlim(d, 2) for d in g.baseline_yr]
fig, ax = plt.subplots(2, 1, figsize=(15, 7.2), sharex=True, gridspec_kw=dict(hspace=0.06))
for a, col, lab in ((ax[0], 'r4', r'faintest $r_0$ with $\sigma_{\mu}$ < 4 mas/yr (MegaCam only)'), (ax[1], 'r2', r'faintest $r_0$ with $\sigma_{\mu}$ < 2 mas/yr (MegaCam only)')):
    m = np.isfinite(g[col]); a.scatter(g.phi1[~m], g.phi2[~m], c='0.7', s=2.2, marker='s', lw=0, rasterized=True)
    o = g[m].sort_values(col); sc = a.scatter(o.phi1, o.phi2, c=o[col], s=2.2, marker='s', cmap='plasma', vmin=19, vmax=23.5, lw=0, rasterized=True)
    cb = fig.colorbar(sc, ax=a, pad=0.01, fraction=0.02); cb.set_label(lab, fontsize=8)
    a.axhline(0, color='0.3', ls='--', lw=0.7); a.set_ylim(-6, 6); a.set_aspect('equal'); a.set_facecolor('0.93'); a.set_ylabel(r'$\phi_2$ (deg)')
ax[1].set_xlabel(r'$\phi_1$ (deg)'); ax[0].set_xlim(-67, 9)
ax[0].set_title('GD-1: expected MegaCam-only PM depth from the longest baseline (grey: single season, < 0.3 yr; Gaia needed there)', fontsize=10)
fig.savefig(G / 'analysis/fig_gd1_pm_depth.png', dpi=150, bbox_inches='tight'); print('written')
