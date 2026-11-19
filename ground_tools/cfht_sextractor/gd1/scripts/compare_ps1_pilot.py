"""10-29 PS1 test: pilot strips built without / with PS1 DR2 epochs (calib_ps1.py, point sources) - same recipe otherwise
(v2 + provenance + photometric calibration).  Per r_0 bin and arm: sources with a PM, median PM error, and pulls of
(PM - Gaia DR3 PM) / sqrt(C + C_Gaia) for Gaia stars held out of every calibration (gaia_fit_half False; 5p/6p, RUWE < 1.4).
Writes full/compare_ps1_pilot.csv and fig_compare_ps1_pilot.png.  Usage: compare_ps1_pilot.py -18 -17 -16"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
F = GD1_DIR / 'full'; S = [int(s) for s in sys.argv[1:]]
ld = lambda d: pd.concat([pd.read_parquet(F / d / f'strip_{s:+04d}.parquet') for s in S], ignore_index=True)
import os; B_DIR = os.environ.get('PS1_DIR', 'strips_pilot_PS1'); TAGO = os.environ.get('PS1_TAG', '')
A, B = ld('strips_pilot_noPS1'), ld(B_DIR)
if not np.array_equal(A.mid.values, B.mid.values): sys.exit('different sources')
r0 = lambda d: np.where(np.isfinite(d.r_new), d.r_new, d.r_old) if 'r_old' in d else d.r_new.values
A['r'] = r0(A); B['r'] = r0(B); bins = [14, 17, 18, 19, 20, 20.5, 21, 21.5, 22, 22.5, 23, 24]; rows = []
cov_ps1 = B.n_det_ps1 > 0
for lab, D in (('noPS1', A), ('PS1', B)):
    pm = np.isfinite(D.pmra); e = np.sqrt(0.5 * (D.pm_cxx + D.pm_cyy))
    g = pm & (D.gaia_id > 0) & ~D.gaia_fit_half & D.gaia_astrometric_params_solved.isin([31, 95]) & (D.gaia_ruwe < 1.4)
    zx = (D.pmra - D.gaia_pmra) / np.sqrt(D.pm_cxx + D.gaia_pmra_error ** 2); zy = (D.pmdec - D.gaia_pmdec) / np.sqrt(D.pm_cyy + D.gaia_pmdec_error ** 2)
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (D.r >= lo) & (D.r < hi) & cov_ps1.values      # sources with PS1 detections in the PS1 arm (the PS1-covered area)
        kg = k & g; z = np.r_[zx[kg], zy[kg]]; zc = z[np.abs(z) < 5]
        rows.append(dict(arm=lab, r_lo=lo, r_hi=hi, n=int(k.sum()), n_pm=int((k & pm).sum()), med_pm_err=float(np.nanmedian(e[k & pm])) if (k & pm).any() else np.nan,
                         n_gaia_heldout=int(kg.sum()), pull_mu_x=float(np.mean(zx[kg])) if kg.any() else np.nan, pull_mu_y=float(np.mean(zy[kg])) if kg.any() else np.nan,
                         pull_sd=float(zc.std()) if len(zc) > 5 else np.nan, frac_gt5=float(np.mean(np.abs(z) >= 5)) if len(z) else np.nan))
R = pd.DataFrame(rows); R.to_csv(F / f'compare_ps1_pilot{TAGO}.csv', index=False)
print(R.pivot_table(index=['r_lo'], columns='arm', values=['n_pm', 'med_pm_err', 'pull_sd', 'n_gaia_heldout']).round(3).to_string())
print(R.pivot_table(index=['r_lo'], columns='arm', values=['pull_mu_x', 'pull_mu_y']).round(3).to_string())
print(f'sources {len(A)}; with PS1 detections {int(cov_ps1.sum())}; PM: noPS1 {int(np.isfinite(A.pmra).sum())}, PS1 {int(np.isfinite(B.pmra).sum())}; '
      f'pm_src classes (noPS1) among PS1-covered: {A.pm_src[cov_ps1].value_counts().head(6).to_dict()}')
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); x = lambda R_: 0.5 * (R_.r_lo + R_.r_hi)
for i, lab in enumerate(('noPS1', 'PS1')):
    w = R[R.arm == lab]; ax[0].plot(x(w), w.med_pm_err, 'o-', c=f'C{i}', label=lab); ax[1].plot(x(w), w.n_pm, 'o-', c=f'C{i}', label=lab)
    ax[2].plot(x(w), w.pull_sd, 'o-', c=f'C{i}', label=f'{lab} sd'); ax[2].plot(x(w), w.pull_mu_x, 's:', c=f'C{i}', alpha=0.6, label=f'{lab} mean x')
    ax[2].plot(x(w), w.pull_mu_y, '^:', c=f'C{i}', alpha=0.6, label=f'{lab} mean y')
ax[0].set_yscale('log'); ax[0].set_ylabel('median PM error (mas/yr)'); ax[1].set_ylabel('sources with a PM (PS1-covered area)')
ax[2].axhline(1, c='k', lw=0.6); ax[2].axhline(0, c='k', lw=0.4); ax[2].set_ylabel('pull vs Gaia DR3 (held-out stars)')
for a in ax: a.set_xlabel('r (CFHT, calibrated)'); a.legend(fontsize=7)
fig.suptitle(f'GD-1 pilot strips {S}: MegaCam + SDSS, without / with PS1 DR2 epochs (recalibrated to Gaia DR3)', fontsize=10)
fig.tight_layout(); fig.savefig(F / f'fig_compare_ps1_pilot{TAGO}.png', dpi=120)
