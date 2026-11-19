"""CFHT two-epoch PMs vs Gaia DR3 PMs for stars with both. Validation uses the hash half of Gaia stars NOT used in
the per-CCD astrometric maps (calib_frame.fit_half). Pull = (mu_CFHT - mu_Gaia) / sqrt(C_CFHT + C_Gaia), whitened 2-D, by r magnitude."""
import glob, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))   # cfht_sextractor/scripts of this checkout
from val_common import whiten, robust
from gd1_common import G1      # $GROUND_WORK_ROOT/cfht_sextractor/gd1
M = Table.read(f'{G1}/analysis/master.fits').to_pandas()
g = pd.concat([pd.read_csv(f) for f in glob.glob(f'{G1}/gaia/p*.csv')]).drop_duplicates('source_id')
g = g[(g.astrometric_params_solved >= 31)]
X = M[(M.gaia_id > 0) & np.isfinite(M.pmra)].merge(g, left_on='gaia_id', right_on='source_id', suffixes=('', '_g'))
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__))); from calib_frame import fit_half
X['half'] = np.where(fit_half(X.source_id.values), 'fit', 'val')
X['mag'] = X.r
cg_xx = X.pmra_error ** 2; cg_yy = X.pmdec_error ** 2; cg_xy = X.pmra_pmdec_corr * X.pmra_error * X.pmdec_error
dx, dy = X.pmra_x if 'pmra_x' in X else None, None
dx = X['pmra'] if 'pmra_g' not in X else X['pmra'] - X['pmra_g']
dy = X['pmdec'] - X['pmdec_g']
z1, z2, _, _ = whiten(dx.values, dy.values, (X.pm_cxx + cg_xx).values, (X.pm_cyy + cg_yy).values, (X.pm_cxy + cg_xy).values)
X['z1'], X['z2'], X['dmu_ra'], X['dmu_dec'] = z1, z2, dx, dy
X['sig_cfht'] = np.sqrt((X.pm_cxx + X.pm_cyy) / 2); X['sig_gaia'] = np.sqrt((cg_xx + cg_yy) / 2)
X['pt'] = (X.spread - 2 * X.spreaderr < 0.003)
rows = []
for half in ('val', 'fit'):
    for lo in np.arange(15, 22, 1.0):
        b = (X.half == half) & (X.mag >= lo) & (X.mag < lo + 1) & X.pt & (X.ruwe < 1.4)
        if b.sum() < 10:
            continue
        m1, s1, c1, n = robust(X.z1[b]); m2, s2, c2, _ = robust(X.z2[b])
        rows.append(dict(half=half, r_lo=lo, n=n, mu_z1=m1, sig_z1=s1, mu_z2=m2, sig_z2=s2,
                         med_dmu_ra=np.median(X.dmu_ra[b]), med_dmu_dec=np.median(X.dmu_dec[b]),
                         rms_dmu=1.4826 * np.median(np.abs(np.r_[X.dmu_ra[b] - np.median(X.dmu_ra[b]), X.dmu_dec[b] - np.median(X.dmu_dec[b])])),
                         med_sig_cfht=np.median(X.sig_cfht[b]), med_sig_gaia=np.median(X.sig_gaia[b]), med_dt=np.median(X.dt[b])))
T = pd.DataFrame(rows); T.to_csv(f'{G1}/analysis/pm_validation.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string())
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
v = T[T.half == 'val']
ax[0].plot(v.r_lo + .5, v.sig_z1, 'o-', label='σ(z_α*)'); ax[0].plot(v.r_lo + .5, v.sig_z2, 's-', label='σ(z_δ)')
ax[0].plot(v.r_lo + .5, v.mu_z1, 'x:', label='μ(z_α*)'); ax[0].plot(v.r_lo + .5, v.mu_z2, '+:', label='μ(z_δ)')
ax[0].axhline(1, c='k', lw=.6); ax[0].axhline(0, c='grey', lw=.4); ax[0].set_xlabel('r'); ax[0].set_ylabel('pull (validation half)'); ax[0].legend(fontsize=7)
ax[1].plot(v.r_lo + .5, v.rms_dmu, 'o-', label='robust rms of Δμ (CFHT−Gaia)'); ax[1].plot(v.r_lo + .5, v.med_sig_cfht, 's--', label='median σ_CFHT')
ax[1].plot(v.r_lo + .5, v.med_sig_gaia, '^--', label='median σ_Gaia'); ax[1].set_yscale('log'); ax[1].set_xlabel('r'); ax[1].set_ylabel('mas/yr'); ax[1].legend(fontsize=7)
s = X[(X.half == 'val') & X.pt]
ax[2].scatter(s.pmra_g, s.pmra, s=2, alpha=.3); ax[2].plot([-40, 40], [-40, 40], 'k', lw=.5); ax[2].set_xlim(-30, 20); ax[2].set_ylim(-30, 20)
ax[2].set_xlabel('Gaia μα* (mas/yr)'); ax[2].set_ylabel('CFHT μα*')
fig.suptitle('CFHT two-epoch PMs vs Gaia DR3 (stars not used in the astrometric fits)'); fig.tight_layout(); fig.savefig(f'{G1}/analysis/fig_pm_validation.png', dpi=110)
