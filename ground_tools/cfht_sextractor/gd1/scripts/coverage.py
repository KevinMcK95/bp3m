"""Coverage of MegaPrime g/r/i planes around GD-1 (|phi2| < 6): legacy (2003-2010) vs UNIONS/CFIS r (2017-2022).
Each frame is approximated as a 1x1 deg square centred on its plane centre in (phi1, phi2)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from gd1_common import G1; B = f'{G1}/coverage'   # $GROUND_WORK_ROOT/cfht_sextractor/gd1/coverage
d = pd.read_csv(f'{B}/gd1_wide_planes.csv')
d['band'] = d.energy_bandpassName.astype(str).str.split('.').str[0]
d['year'] = 2000 + (d.time_bounds_lower - 51544.5) / 365.25
d['rel'] = pd.to_datetime(d.dataRelease.astype(str).str[:10], errors='coerce')
d['public'] = d.rel <= pd.Timestamp('2026-10-14')
title = d.proposal_title.astype(str) + ' ' + d.proposal_pi.astype(str)
d['cfis'] = title.str.contains('CFIS|UNIONS') & (d.band == 'r')
d['legacy'] = (d.year < 2011) & d.band.isin(['g', 'r', 'i']) & (d.time_exposure >= 100)
d = d[d.public & (np.abs(d.phi2) < 6.5)]
d.to_csv(f'{B}/gd1_wide_planes_flagged.csv', index=False)
print('public g/r/i/z planes', len(d), 'legacy(<2011, >=100 s)', d.legacy.sum(), 'CFIS-r', d.cfis.sum(),
      'CFIS-r 2017-2022', (d.cfis & d.year.between(2017, 2023)).sum())
g1 = np.arange(-70, 10.01, 0.5); g2 = np.arange(-6, 6.01, 0.5)
P1, P2 = np.meshgrid(g1[:-1] + 0.25, g2[:-1] + 0.25, indexing='ij')
def cover(sel):
    n = np.zeros(P1.shape); yrs = np.full(P1.shape, np.nan)
    for _, r in d[sel].iterrows():
        m = (np.abs(P1 - r.phi1) < 0.5) & (np.abs(P2 - r.phi2) < 0.5)
        n[m] += 1
        yrs[m] = np.fmin(yrs[m], r.year) if sel is LEG else np.fmax(yrs[m], r.year)
    return n, yrs
LEG = d.legacy.values
nl, yl = cover(LEG)
CF = (d.cfis & d.year.between(2017, 2023)).values
nc, yc = cover(CF)
both = (nl > 0) & (nc > 0)
base = np.where(both, yc - yl, np.nan)
print('cells (0.25 deg2) with legacy:', (nl > 0).sum(), ' CFIS:', (nc > 0).sum(), ' both:', both.sum(),
      ' both & baseline>=10 yr:', (both & (base >= 10)).sum(), '-> area deg2 ~', (both & (base >= 10)).sum() * 0.25)
# summarise contiguous phi1 ranges of overlap
for lo in np.arange(-70, 10, 5):
    s = (P1 >= lo) & (P1 < lo + 5)
    print(f'phi1 {lo:+.0f}..{lo+5:+.0f}: overlap cells on-track(|phi2|<1.5) {int((both & s & (np.abs(P2) < 1.5)).sum())}, '
          f'control(3<|phi2|<5) {int((both & s & (np.abs(P2) > 3) & (np.abs(P2) < 5)).sum())}, '
          f'baseline range {np.nanmin(np.where(s, base, np.nan)) if (both & s).any() else np.nan:.1f}-{np.nanmax(np.where(s, base, np.nan)) if (both & s).any() else np.nan:.1f}')
# legacy programmes contributing to overlap
lp = d[LEG].copy()
lp['in_overlap'] = [bool(both[(np.abs(P1 - r.phi1) < 0.5) & (np.abs(P2 - r.phi2) < 0.5)].any()) for _, r in lp.iterrows()]
s = lp[lp.in_overlap].groupby('proposal_id').agg(pi=('proposal_pi', 'first'), n=('productID', 'size'),
    bands=('band', lambda x: ''.join(sorted(set(x)))), y=('year', 'median'), texp=('time_exposure', 'median'),
    p1=('phi1', lambda x: f'{x.min():.0f}..{x.max():.0f}'), p2=('phi2', lambda x: f'{x.min():.1f}..{x.max():.1f}')).sort_values('n', ascending=False)
pd.set_option('display.width', 250); print(s.to_string())
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
for a, z, t in ((ax[0], nl, 'legacy g/r/i 2003-2010 (>=100 s): frames per cell'), (ax[1], nc, 'CFIS-r 2017-2022: frames per cell'),
                (ax[2], base, 'baseline (yr) where both')):
    im = a.pcolormesh(g1, g2, np.where(z > 0, z, np.nan).T, cmap='viridis'); plt.colorbar(im, ax=a, pad=0.01); a.set_title(t, fontsize=9)
    a.axhline(1.5, c='r', lw=0.5); a.axhline(-1.5, c='r', lw=0.5); a.set_ylabel('phi2')
ax[2].set_xlabel('phi1 (Koposov+10)'); fig.tight_layout(); fig.savefig(f'{B}/fig_coverage.png', dpi=110)
np.savez(f'{B}/coverage_grid.npz', g1=g1, g2=g2, nl=nl, nc=nc, base=base)
