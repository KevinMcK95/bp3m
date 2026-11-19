#!/usr/bin/env python3
"""11-02 follow-up: per-star PM precision, Gaia DR3 vs our ground-based PMs (CFHT + SDSS + PS1), on HELD-OUT Gaia stars.
Held-out = calib_frame.fit_half False (30 %): never a calibrator of any CFHT frame (calib_frame_v3), SDSS field (calib_sdss) or PS1
exposure (calib_ps1 / calib_ps1_full), and no Gaia position / PM enters any ground PM fit (build_full_v3: 'no Gaia position/PM enters
the fit').  The CFHT error-model scale a(SNR) was fitted on held-out star-hash half 0 ((gaia_id // 3) % 2 == 0); the 'clean' subset
uses half 1 only (never touched by any fit).  (The CFHT shared-term and PS1 season correlations, ~10 global numbers, used held-out
residuals of both halves.)
Sample: footprint point sources (|dphi2| < 3) with a usable Gaia PM (5p/6p, RUWE < 1.4) and a ground PM (span >= 0.5 yr).
Per G bin (and r0 bin): N, median sigma_ground, sigma_Gaia (each sqrt of the mean of the two axis variances), median ratio, fraction
sigma_ground < sigma_Gaia, and the pulls z = (mu_ground - mu_Gaia) / sqrt(C_ground + C_Gaia) per axis (robust sd 1.4826 MAD, 5-sigma
clipped sd, mean) and the 2-d chi^2 (median / 1.386 should be 1).  Gaia errors as published.
Outputs full/diag_faint_track_1102/gaiacmp/: precision_G.csv, precision_r0.csv, and the talk figure
analysis/fig_gd1_talk_pm_precision_gaia_vs_ground{,_dark}.png (+ a diagnostic fig_gaiacmp_diag.png)."""
import sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
D = L.DIAG; OUT = D / 'gaiacmp'; OUT.mkdir(exist_ok=True); AN = L.G['G'] / 'analysis'
cols = ['gaia_id', 'gaia_fit_half', 'gok', 'gaia_phot_g_mean_mag', 'rr', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'gaia_pmra', 'gaia_pmdec',
        'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'span', 'n_season', 'useg']
T = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(str(D / 'ext/gaia_strip_*.parquet'))) if len(pd.read_parquet(f).columns)], ignore_index=True)
T = T.drop_duplicates('gaia_id')
T = T[T.gok & np.isfinite(T.pmra) & np.isfinite(T.pm_cxx) & np.isfinite(T.pm_cyy)].reset_index(drop=True)
T['G'] = T.gaia_phot_g_mean_mag; T['held'] = ~T.gaia_fit_half.astype(bool); T['clean'] = T.held & (((T.gaia_id // 3) % 2) == 1)
T['sg'] = np.sqrt((T.pm_cxx + T.pm_cyy) / 2); T['sG'] = np.sqrt((T.gaia_pmra_error ** 2 + T.gaia_pmdec_error ** 2) / 2)
cxx = T.pm_cxx + T.gaia_pmra_error ** 2; cyy = T.pm_cyy + T.gaia_pmdec_error ** 2; cxy = T.pm_cxy + T.gaia_pmra_pmdec_corr * T.gaia_pmra_error * T.gaia_pmdec_error
dx = T.pmra - T.gaia_pmra; dy = T.pmdec - T.gaia_pmdec
T['zx'] = dx / np.sqrt(cxx); T['zy'] = dy / np.sqrt(cyy); det = cxx * cyy - cxy ** 2
T['chi2'] = (cyy * dx ** 2 - 2 * cxy * dx * dy + cxx * dy ** 2) / det
print(f'Gaia-PM stars with a ground PM: {len(T)}; held-out {int(T.held.sum())} ({T.held.mean():.3f}); clean (held-out, error-model validation half) {int(T.clean.sum())}', flush=True)
rs = lambda z: 1.4826 * np.median(np.abs(z - np.median(z))) if len(z) else np.nan
def clip_sd(z):
    z = z[np.isfinite(z)]
    for _ in range(5):
        if not len(z): return np.nan
        s = z.std(); z = z[np.abs(z - z.mean()) < 5 * s]
    return z.std()
def table(S, key, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = S[(S[key] >= lo) & (S[key] < hi)]
        if len(x) < 20: continue
        rows.append(dict(bin_lo=lo, bin_hi=hi, n=len(x), sig_ground_med=x.sg.median(), sig_ground_q16=x.sg.quantile(.16), sig_ground_q84=x.sg.quantile(.84),
                         sig_gaia_med=x.sG.median(), sig_gaia_q16=x.sG.quantile(.16), sig_gaia_q84=x.sG.quantile(.84), ratio_med=(x.sg / x.sG).median(),
                         frac_ground_better=(x.sg < x.sG).mean(), pull_sd_ra=rs(x.zx.values), pull_sd_dec=rs(x.zy.values), pull_csd_ra=clip_sd(x.zx.values),
                         pull_csd_dec=clip_sd(x.zy.values), pull_mu_ra=np.median(x.zx), pull_mu_dec=np.median(x.zy), chi2_med_over_1386=np.median(x.chi2) / 1.386,
                         frac_useg=x.useg.mean(), span_med=x.span.median()))
    return pd.DataFrame(rows)
GE = np.arange(14, 21.01, 0.5); RE = np.array([16, 17, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22])
out = []
for sub in ('held', 'clean', 'fit'):
    S = T[T.held] if sub == 'held' else T[T.clean] if sub == 'clean' else T[~T.held]
    a = table(S, 'G', GE).assign(subset=sub, binning='G'); b = table(S, 'rr', RE).assign(subset=sub, binning='r0'); out += [a, b]
P = pd.concat(out, ignore_index=True); P[P.binning == 'G'].to_csv(OUT / 'precision_G.csv', index=False); P[P.binning == 'r0'].to_csv(OUT / 'precision_r0.csv', index=False)
pd.set_option('display.width', 250); print(P[P.subset.isin(['held', 'clean'])].round(3).to_string(index=False), flush=True)
# talk figure (held-out stars; clean subset overplotted for the pulls)
H = P[(P.subset == 'held') & (P.binning == 'G')]; C = P[(P.subset == 'clean') & (P.binning == 'G')]; x = 0.5 * (H.bin_lo + H.bin_hi)
for dark in (False, True):
    fg, bg = ('w', 'k') if dark else ('k', 'w')
    cg, cG = ('#ff8c69', '#7fb3ff') if dark else ('C3', 'C0')
    with plt.rc_context({'axes.facecolor': bg, 'figure.facecolor': bg, 'savefig.facecolor': bg, 'text.color': fg, 'axes.labelcolor': fg,
                         'xtick.color': fg, 'ytick.color': fg, 'axes.edgecolor': fg, 'font.size': 13}):
        fig, ax = plt.subplots(1, 2, figsize=(15, 6), layout='constrained', gridspec_kw=dict(width_ratios=[1.6, 1]))
        a = ax[0]
        a.fill_between(x, H.sig_gaia_q16, H.sig_gaia_q84, color=cG, alpha=0.25, lw=0); a.plot(x, H.sig_gaia_med, 'o-', c=cG, lw=2, label='Gaia DR3')
        a.fill_between(x, H.sig_ground_q16, H.sig_ground_q84, color=cg, alpha=0.25, lw=0); a.plot(x, H.sig_ground_med, 's-', c=cg, lw=2, label='CFHT + SDSS + PS1 (this work)')
        a.set_yscale('log'); a.set_xlabel('Gaia G (mag)'); a.set_ylabel('per-star PM uncertainty (mas/yr)'); a.legend(loc='upper left', frameon=False)
        a.set_title(f'Held-out stars (never used in any calibration): {int(T.held.sum()):,}', loc='left', fontsize=13)
        a2 = a.twinx(); a2.plot(x, H.frac_ground_better, ':', c=fg, lw=1.5); a2.set_ylim(0, 1); a2.set_ylabel('fraction where ours is more precise', fontsize=11)
        a = ax[1]
        for (q, lab, mk) in (('pull_sd_ra', 'RA', 'o'), ('pull_sd_dec', 'Dec', 's')):
            a.plot(x, H[q], mk + '-', c=cg if q == 'pull_sd_ra' else cG, lw=1.5, label=f'{lab}: all held-out')
            a.plot(0.5 * (C.bin_lo + C.bin_hi), C[q], mk + '--', c=cg if q == 'pull_sd_ra' else cG, lw=1, alpha=0.7, label=f'{lab}: never-fitted half')
        a.axhline(1, c=fg, lw=0.8); a.set_ylim(0.6, 1.6); a.set_xlabel('Gaia G (mag)'); a.set_ylabel('width of (ours $-$ Gaia) / combined error')
        a.set_title('Our uncertainties are right', loc='left', fontsize=13); a.legend(fontsize=10, frameon=False, loc='upper left')
        fig.savefig(AN / f'fig_gd1_talk_pm_precision_gaia_vs_ground{L.PSFX}{"_dark" if dark else ""}.png', dpi=150); plt.close(fig)
# diagnostic: r0 binning, held vs fit half, chi2
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), layout='constrained')
for sub, c in (('held', 'C3'), ('clean', 'C1'), ('fit', '0.5')):
    q = P[(P.subset == sub) & (P.binning == 'r0')]; xr = 0.5 * (q.bin_lo + q.bin_hi)
    ax[0].plot(xr, q.ratio_med, 'o-', c=c, label=sub); ax[1].plot(xr, q.pull_sd_ra, 'o-', c=c, label=f'{sub} RA'); ax[1].plot(xr, q.pull_sd_dec, 's--', c=c, label=f'{sub} Dec')
    ax[2].plot(xr, q.chi2_med_over_1386, 'o-', c=c, label=sub)
ax[0].axhline(1, c='k', lw=0.5); ax[0].set_yscale('log'); ax[0].set_ylabel('median sigma_ground / sigma_Gaia'); ax[0].set_xlabel('r0')
ax[1].axhline(1, c='k', lw=0.5); ax[1].set_ylabel('robust pull sd'); ax[1].set_xlabel('r0'); ax[2].axhline(1, c='k', lw=0.5); ax[2].set_ylabel('median chi2_2 / 1.386'); ax[2].set_xlabel('r0')
for a in ax: a.legend(fontsize=7)
fig.suptitle('Ground vs Gaia DR3 PMs per r0 bin: held-out (red), never-fitted half (orange), fit-half calibrators (grey; their ground PMs are pulled to Gaia)', fontsize=10)
fig.savefig(OUT / 'fig_gaiacmp_diag.png', dpi=110); plt.close(fig); print('done', flush=True)
