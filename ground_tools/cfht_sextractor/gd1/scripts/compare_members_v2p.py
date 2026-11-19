"""10-29: GD-1 production selection on v2 vs v2p (photometric calibration fix): members (|dphi2| < 0.25) and sky candidates per
phi1 bin, matched by position (0.2"), the scores table (excess, S/N) of both, and where members appear / disappear.
Writes full/compare_members_v2p.csv, fig_compare_members_v2p.png."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
F = GD1_DIR / 'full'
A = pd.read_csv(F / 'select_final_v2/members.csv'); B = pd.read_csv(F / 'select_final_v2p/members.csv')
u = lambda d: np.c_[np.cos(np.radians(d.dec)) * np.cos(np.radians(d.ra)), np.cos(np.radians(d.dec)) * np.sin(np.radians(d.ra)), np.sin(np.radians(d.dec))]
r = 2 * np.sin(np.radians(0.2 / 3600) / 2)
A['in_new'] = np.isfinite(cKDTree(u(B)).query(u(A), distance_upper_bound=r)[0]); B['in_old'] = np.isfinite(cKDTree(u(A)).query(u(B), distance_upper_bound=r)[0])
bins = np.arange(-66, 6, 3); c = lambda d: np.histogram(d.phi1, bins)[0]
T = pd.DataFrame(dict(phi1_lo=bins[:-1], v2=c(A), v2p=c(B), lost=c(A[~A.in_new]), gained=c(B[~B.in_old])))
T.to_csv(F / 'compare_members_v2p.csv', index=False); print(T.to_string(index=False))
print(f'members v2 {len(A)}, v2p {len(B)}; common {int(A.in_new.sum())}; lost {int((~A.in_new).sum())}; gained {int((~B.in_old).sum())}')
for sd in ('select_final_v2', 'select_final_v2p'):
    s = pd.read_csv(F / sd / 'scores.csv'); s = s[s.subset == 'all'] if 'subset' in s else s
    print(sd, s.sort_values('SN', ascending=False).head(4)[['pm', 'phot', 'excess', 'sE', 'SN', 'N_on', 'bkg']].round(2).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5)); x = bins[:-1] + 1.5
ax[0].step(x, T.v2, where='mid', label='v2 (pre-fix)'); ax[0].step(x, T.v2p, where='mid', label='v2p (photometric calibration)')
ax[0].bar(x, -T.lost, width=2.6, alpha=0.4, color='C3', label='lost'); ax[0].bar(x, T.gained, width=2.6, alpha=0.4, color='C2', label='gained')
ax[0].axhline(0, c='k', lw=0.5); ax[0].set_xlabel('phi1 (deg)'); ax[0].set_ylabel('members per 3 deg'); ax[0].legend(fontsize=8)
ax[1].plot(A.phi1[A.in_new], A.phi2[A.in_new], '.', ms=2, c='0.6', label='both'); ax[1].plot(A.phi1[~A.in_new], A.phi2[~A.in_new], 'x', ms=3, c='C3', label='v2 only')
ax[1].plot(B.phi1[~B.in_old], B.phi2[~B.in_old], '+', ms=4, c='C2', label='v2p only'); ax[1].set_xlabel('phi1'); ax[1].set_ylabel('phi2'); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(F / 'fig_compare_members_v2p.png', dpi=120)
