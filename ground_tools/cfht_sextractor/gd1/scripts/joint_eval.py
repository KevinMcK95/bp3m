"""GD-1 joint solve pilot: held-out Gaia validation of the arms (2026-10-30; design gd1/JOINT_SOLVE_DESIGN.md §5).
Held-out stars = core, Gaia-matched, fitstar (5p/6p, RUWE < 1.4, excess-noise sig < 2), NOT fit_half (never a prior, never a
calibrator in any arm), PM measured (span >= 0.5 yr).  Per G bin and arm: PM pull (mu - mu_Gaia) / sqrt(sigma^2 + sigma_Gaia^2) per
axis -> mean, sd, robust sd; median quoted sigma_mu; true error = quoted x pull sd; inverse-variance mean offset (frame bias).
Total covariance (conditional + frame samples) and conditional-only pulls for the joint arms.  v2p (production, includes SDSS epochs)
for reference, and A0 vs v2p on stars without SDSS epochs (reproduction check).
Output gd1/joint/<TAG>/eval.csv, eval_repro.json, fig_joint_eval.png.  Usage: joint_eval.py <TAG> [arms...]"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG = sys.argv[1]; ARMS = sys.argv[2:] or ['A0', 'A1', 'A1np', 'B0', 'B1']
OUTSFX = __import__('os').environ.get('JOINT_EVAL_SUFFIX', '')          # 11-02: write eval<sfx>.csv / fig_joint_eval<sfx>.png (keep the 10-30 files)
D = G / 'joint' / TAG
GB = [14, 17, 18, 19, 19.5, 20, 20.5, 21]
S = pd.read_parquet(D / 'stars.parquet')
R = {a: pd.read_parquet(D / a / 'stars.parquet') for a in ARMS if (D / a / 'stars.parquet').exists()}
ho = (S.core & S.g_fitstar & ~S.g_fit_half).to_numpy()
rob = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def rows(name, pm, cov, extra=None):
    out = []
    for lo, hi in zip(GB[:-1], GB[1:]):
        m = ho & (S.g_phot_g_mean_mag >= lo).to_numpy() & (S.g_phot_g_mean_mag < hi).to_numpy() & np.isfinite(pm[:, 0])
        if extra is not None: m &= extra
        if m.sum() < 10: continue
        r = {'arm': name, 'G_lo': lo, 'G_hi': hi, 'n': int(m.sum())}
        for k, (c, gc, ge) in enumerate((('ra', 'g_pmra', 'g_pmra_error'), ('dec', 'g_pmdec', 'g_pmdec_error'))):
            dlt = pm[m, k] - S[gc].to_numpy()[m]; s2 = cov[m, k]; sg2 = S[ge].to_numpy()[m] ** 2
            z = dlt / np.sqrt(s2 + sg2); w = 1 / (s2 + sg2)
            r.update({f'pull_mean_{c}': z.mean(), f'pull_sd_{c}': z.std(), f'pull_rsd_{c}': rob(z), f'sig_med_{c}': np.sqrt(np.median(s2)),
                      f'sigG_med_{c}': np.sqrt(np.median(sg2)), f'off_{c}': (dlt * w).sum() / w.sum(), f'off_err_{c}': 1 / np.sqrt(w.sum())})
            # true ground error: sqrt(var(dlt) - median Gaia var) robustly -> sigma_true / sigma_quoted
            r[f'true_{c}'] = np.sqrt(max(rob(dlt) ** 2 - np.median(sg2), 0.0))
        out.append(r)
    return out


T = []
v = np.c_[S.v2p_pmra, S.v2p_pmdec]; vc = np.c_[S.v2p_pm_cxx, S.v2p_pm_cyy]
T += rows('v2p', v, vc)
T += rows('v2p_nosdss', v, vc, extra=(S.v2p_n_det_sdss == 0).to_numpy())
for a, X in R.items():
    pm = np.c_[X.pmra, X.pmdec]
    T += rows(a, pm, np.c_[X.pm_cxx, X.pm_cyy])
    if a == 'A0':
        T += rows('A0_nosdss', pm, np.c_[X.pm_cxx, X.pm_cyy], extra=(S.v2p_n_det_sdss == 0).to_numpy())
    elif a not in ('B0',):
        T += rows(a + '_cond', pm, np.c_[X.pm_cxx_cond, X.pm_cyy_cond])
    if 'pmra_plx_cov' in X and a not in ('A0', 'B0', 'A1np'):
        # PM conditional on the held-out star's Gaia parallax (exact for the linear model; the parallax prior drops out)
        cv = X.plx_var.to_numpy(); k = np.c_[X.pmra_plx_cov, X.pmdec_plx_cov] / cv[:, None]
        dp = (S.g_parallax.to_numpy() - X.plx.to_numpy())[:, None]
        pmc = pm + k * dp; vc = np.c_[X.pm_cxx, X.pm_cyy] - k ** 2 * cv[:, None] + k ** 2 * (S.g_parallax_error.to_numpy() ** 2)[:, None]
        T += rows(a + '_plxG', pmc, vc)
T = pd.DataFrame(T); T.to_csv(D / f'eval{OUTSFX}.csv', index=False)
pd.set_option('display.width', 250)
print(T[['arm', 'G_lo', 'n', 'pull_mean_ra', 'pull_sd_ra', 'pull_mean_dec', 'pull_sd_dec', 'sig_med_ra', 'true_ra', 'sig_med_dec', 'true_dec',
         'off_ra', 'off_err_ra', 'off_dec', 'off_err_dec']].round(3).to_string(index=False))
rep = {}
for a0, extra in (('A0', (S.v2p_n_det_sdss == 0).to_numpy()), ('B0', np.ones(len(S), bool))):   # two-step reproductions of v2p
    if a0 not in R: continue
    X = R[a0]; m = (S.core & (S.v2p_match == 2)).to_numpy() & extra & np.isfinite(X.pmra.to_numpy()) & np.isfinite(S.v2p_pmra.to_numpy())
    dz = (X.pmra.to_numpy()[m] - S.v2p_pmra.to_numpy()[m]) / np.sqrt(S.v2p_pm_cxx.to_numpy()[m])
    rr = np.sqrt(X.pm_cxx.to_numpy()[m] / S.v2p_pm_cxx.to_numpy()[m])
    rep = dict(n=int(m.sum()), dpm_over_sig_p50=float(np.median(np.abs(dz))), dpm_over_sig_p99=float(np.percentile(np.abs(dz), 99)),
               sig_ratio_p50=float(np.median(rr)), sig_ratio_p1=float(np.percentile(rr, 1)), sig_ratio_p99=float(np.percentile(rr, 99)),
               n_pm_v2p=int(((S.core & np.isfinite(S.v2p_pmra) & (S.v2p_match == 2)).to_numpy() & extra).sum()))
    json.dump(rep, open(D / f'eval_repro_{a0}{OUTSFX}.json', 'w'), indent=1); print(f'{a0} vs v2p (same seed{", no SDSS" if a0 == "A0" else ""}):', rep)
# quoted PM error vs magnitude, all core stars with PMs (point-like)
mag = S.mag.to_numpy(); MB = np.arange(16, 24.6, 0.5)
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5)); ax = ax.ravel()
sty = {'v2p': ('k', '-'), 'A0': ('C0', '--'), 'A1': ('C3', '-'), 'A1np': ('C2', '-'), 'A1_cond': ('C3', ':'), 'A1np_cond': ('C2', ':'),
       'A1_plxG': ('C1', '-'), 'B0': ('C7', '--'), 'B1': ('C4', '-'), 'B1_plxG': ('C9', '-'), 'B1_cond': ('C4', ':'),
       'B1r3': ('C3', '-'), 'B1r3_plxG': ('C1', '-'), 'B1r3s': ('C2', '--'), 'B1r3s_plxG': ('C8', '--'), 'C1': ('C5', '-'), 'C1_plxG': ('C6', '-')}
xs = lambda w: 0.5 * (w.G_lo + w.G_hi)
for name in ['v2p', 'A0', 'A1', 'A1_cond', 'A1_plxG', 'A1np', 'B0', 'B1', 'B1_plxG', 'B1r3', 'B1r3_plxG', 'B1r3s', 'B1r3s_plxG', 'C1', 'C1_plxG']:
    w = T[T.arm == name]
    if not len(w): continue
    c, ls = sty[name]
    ax[0].plot(xs(w), 0.5 * (w.pull_sd_ra + w.pull_sd_dec), ls, c=c, marker='o', label=name)
    ax[1].plot(xs(w), 0.5 * (w.pull_mean_ra + w.pull_mean_dec), ls, c=c, marker='o', label=name)
    ax[2].plot(xs(w), 0.5 * (w.true_ra + w.true_dec), ls, c=c, marker='o', label=name)
    ax[3].plot(xs(w), 0.5 * (w.sig_med_ra + w.sig_med_dec), ls, c=c, marker='o', label=name)
    ax[4].errorbar(xs(w), w.off_ra, w.off_err_ra, fmt='o' + ls, c=c, label=name + ' RA*', ms=4); ax[4].errorbar(xs(w) + 0.05, w.off_dec, w.off_err_dec, fmt='s' + ls, c=c, alpha=0.5, ms=4)
ax[0].axhline(1, c='gray', lw=0.5); ax[0].set_ylabel('held-out PM pull sd (mean of axes)')
ax[1].axhline(0, c='gray', lw=0.5); ax[1].set_ylabel('held-out PM pull mean')
ax[2].set_ylabel('true ground PM error (mas/yr): sqrt(rob var(dmu) - Gaia var)'); ax[3].set_ylabel('median quoted ground PM error (mas/yr)')
ax[4].axhline(0, c='gray', lw=0.5); ax[4].set_ylabel('inverse-variance mean mu - mu_Gaia (mas/yr)')
for a in ax[:5]: a.set_xlabel('Gaia G'); a.legend(fontsize=7)
pt = (S.core & (np.abs(S.spread) < 0.005)).to_numpy()
v2s = np.sqrt(0.5 * (S.v2p_pm_cxx + S.v2p_pm_cyy)).to_numpy()
for name, X in [('v2p', None)] + list(R.items()):
    s_ = v2s if X is None else np.sqrt(0.5 * (X.pm_cxx + X.pm_cyy)).to_numpy()
    ok = pt & ~(S.g_fitstar & S.g_fit_half).to_numpy() & np.isfinite(s_) & (s_ < 50) & ((np.isfinite(S.v2p_pmra).to_numpy()) if X is None else np.isfinite(X.pmra.to_numpy()))   # Gaia-prior calibrators excluded (their PMs include Gaia)
    med = [np.median(s_[ok & (mag >= a) & (mag < a + 0.5)]) if (ok & (mag >= a) & (mag < a + 0.5)).sum() > 20 else np.nan for a in MB]
    c, ls = sty.get(name, ('C5', '-')); ax[5].semilogy(MB + 0.25, med, ls, c=c, label=f'{name} ({int(ok.sum())} with PM)')
ax[5].set_xlabel('MegaCam r (instrumental mean)'); ax[5].set_ylabel('median quoted PM error (mas/yr), point-like core, no Gaia prior'); ax[5].legend(fontsize=7)
fig.suptitle(f'GD-1 joint-solve pilot {TAG}: held-out Gaia stars (never priors/calibrators), core phi1 strips; v2p includes SDSS epochs', fontsize=10)
fig.tight_layout(); fig.savefig(D / f'fig_joint_eval{OUTSFX}.png', dpi=110)
