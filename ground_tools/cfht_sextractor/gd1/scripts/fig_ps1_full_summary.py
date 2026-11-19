"""11-02: summary of the full-area PS1 DR2 recalibration (calib_ps1_full.py) vs the 10-29 pilot (calib_ps1.py).
(a) held-out Gaia (30 % hash) pull sd vs PS1 detection magnitude per filter, full (solid) vs pilot (dashed);
(b) point-source repeat pairs of object half 1, same;  (c) calibrated detections per 1-deg phi1 bin (|phi2| < 3 deg, point sources),
per filter, with the CFHT build range, the pilot range and the missing tiles marked.
Outputs: calib_ps1_full/fig_ps1_full_summary.png, coverage_phi1.csv."""
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1
from gd1_common import GD1_DIR as G   # $GROUND_WORK_ROOT/cfht_sextractor/gd1
G = Path(G); F = G / 'calib_ps1_full'; P = G / 'calib_ps1'
OUT = G / 'external/ps1_dr2_cal_full'
VF, VP = pd.read_csv(F / 'validation.csv'), pd.read_csv(P / 'validation.csv')
E = np.arange(-80, 21, 1.0); H = {fl: np.zeros(len(E) - 1) for fl in 'grizy'}; Hall = np.zeros(len(E) - 1)
for i, f in enumerate(sorted(OUT.glob('tile_*.parquet'))):
    d = pd.read_parquet(f, columns=['ra_cal', 'dec_cal', 'filt', 'point'])
    p1, p2 = to_gd1(d.ra_cal.values, d.dec_cal.values); k = np.abs(p2) < 3
    Hall += np.histogram(p1[k], E)[0]
    for fl in 'grizy':
        kk = k & (d.filt.values == fl) & d.point.values; H[fl] += np.histogram(p1[kk], E)[0]
cen = 0.5 * (E[1:] + E[:-1])
C = pd.DataFrame(dict(phi1=cen, all=Hall, **{f'{fl}_point': H[fl] for fl in 'grizy'})); C.to_csv(F / 'coverage_phi1.csv', index=False)
miss = json.load(open(F / 'universe.json'))['missing']
mp1 = [to_gd1(np.array([float(t.split('_')[0]) + 0.25]), np.array([float(t.split('_')[1]) + 0.25]))[0][0] for t in miss]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), layout='constrained')
for j, (test, title) in enumerate((('heldout_gaia', '(a) held-out Gaia stars (30 % hash)'), ('repeat_pairs_half1_point', '(b) point-source repeat pairs, object half 1'))):
    a = ax[j]
    for c, fl in enumerate('grizy'):
        for V, ls, lab in ((VF, '-', 'full'), (VP, '--', 'pilot')):
            v = V[(V.test == test) & (V.filt == fl)]; x = 0.5 * (v.m_lo + v.m_hi)
            a.plot(x, v.pull_sd, ls, marker='o' if ls == '-' else None, ms=3, c=f'C{c}', label=f'{fl} {lab}' if j == 0 else None)
    a.axhline(1, c='k', lw=0.6); a.set_ylim(0.6, 1.4); a.set_xlabel('PS1 detection PSF mag'); a.set_ylabel('pull sd (5-sigma clipped)'); a.set_title(title, fontsize=10)
ax[0].legend(ncol=5, fontsize=7, loc='upper left')
a = ax[2]
for c, fl in enumerate('grizy'): a.step(cen, C[f'{fl}_point'] / 1e6, where='mid', c=f'C{c}', label=fl)
a.axvspan(-65, 3, color='0.9', zorder=-1, label='CFHT build')
a.axvspan(-18.5, -11.6, color='C7', alpha=0.25, zorder=-1, label='pilot')
for x in mp1: a.axvline(x, c='r', lw=0.8, ls=':')
a.set_xlabel('$\\varphi_1$ (deg)'); a.set_ylabel('calibrated point-source detections per deg (millions)'); a.set_title(f'(c) coverage, |$\\varphi_2$| < 3; red: {len(miss)} missing tiles', fontsize=10)
a.legend(fontsize=7)
fig.suptitle('PS1 DR2 recalibrated to Gaia DR3: full GD-1 area vs 10-29 pilot', fontsize=11)
fig.savefig(F / 'fig_ps1_full_summary.png', dpi=130); print('saved', F / 'fig_ps1_full_summary.png')
nz = cen[Hall > 0]; print('phi1 range with calibrated detections (|phi2| < 3):', nz.min() - 0.5, nz.max() + 0.5)
gaps = cen[(Hall == 0) & (cen > nz.min()) & (cen < nz.max())]; print('empty 1-deg phi1 bins inside the range:', gaps.tolist())
