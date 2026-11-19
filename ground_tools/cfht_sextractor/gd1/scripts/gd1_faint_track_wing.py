#!/usr/bin/env python3
"""11-02 diag: is the broad new-star excess at phi1 -20..-10 (0.3 < |dphi2| < 1) members or background?  Two tests on the full sample:
(1) PM-space signature: q = chi^2 of the star's PM relative to the track with its own covariance (2 dof).  Members follow chi^2_2
    (median 1.39); contaminants fill the tboxe box (half-widths 2 x median sigma(r0)) and have larger q.  The excess's q histogram =
    region histogram - (B_region / N_ref) x histogram of the off-stream reference (1 < |dphi2| < 3, same phi1 range, = pure background).
(2) Off-stream background ratio rho = selected / control at fixed (r0 bin, sigma class) in DEEP vs SHALLOW cells, deep = 0.25-deg
    block with >= 300 PM stars per deg^2 at r0 22-23 (the deep CFHT pointings), all phi1 and phi1 -20..-10 only.
Outputs full/diag_faint_track_1102/wing_q.csv, wing_rho_deep.csv, fig_wing_tests.png."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
D = L.DIAG; CELL = 0.05
PM = pd.read_parquet(D / 'pm_stars.parquet'); p1 = (PM.cell1 + 0.5) * CELL; PM['d2c'] = (PM.cell2 + 0.5) * CELL - np.polyval(L.PHI2, p1); PM['p1c'] = p1
PM = PM[np.abs(PM.d2c) < 3].reset_index(drop=True)
PM['gaia_pm'] = (PM.gaia_id > 0) & PM.gaia_astrometric_params_solved.isin([31, 95]); PM['sel'] = PM.tboxe & PM.p_tol1u_all & (np.abs(PM.d2) < 3)
SIGE = np.array([0, 0.3, 0.75, 1.25, 1.75, 2.5]); PM['sc'] = np.clip(np.digitize(PM.sig, SIGE) - 1, 0, 4)
import glob
RJ = pd.concat([pd.read_parquet(f, columns=['ra', 'dec', 'sig', 'r12']).query('sig < 2.5')[['ra', 'dec', 'r12']] for f in sorted(glob.glob(str(D / 'stars/strip_*.parquet')))], ignore_index=True)
PM = PM.merge(L.dedup_keys(RJ, 'wing RJ'), on=['ra', 'dec'], how='left', validate='many_to_one'); del RJ   # 11-03: strip-boundary duplicates
r12 = np.clip(np.nan_to_num(PM.r12.values), -0.99, 0.99); z1 = PM.dmu1 / PM.s1; z2 = PM.dmu2 / PM.s2
PM['q'] = (z1 ** 2 + z2 ** 2 - 2 * r12 * z1 * z2) / (1 - r12 ** 2)
# depth tracer: PM stars at r0 22-23 per deg^2 in 0.25-deg blocks
AC = pd.read_parquet(D / 'allcounts.parquet'); AC['k1'] = np.floor(AC.cell1 / 5).astype(int); AC['k2'] = np.floor(AC.cell2 / 5).astype(int)
ncell = AC.groupby(['k1', 'k2']).apply(lambda x: x[['cell1', 'cell2']].drop_duplicates().shape[0], include_groups=False)
npm = AC[AC.mb == 7].groupby(['k1', 'k2']).n_pm.sum(); dep = (npm / (ncell * CELL ** 2)).reindex(ncell.index).fillna(0).rename('pm_dens_22_23')
PM['k1'] = np.floor(PM.cell1 / 5).astype(int); PM['k2'] = np.floor(PM.cell2 / 5).astype(int)
PM = PM.merge(dep, left_on=['k1', 'k2'], right_index=True, how='left'); PM['deep'] = PM.pm_dens_22_23 >= 300
S = PM[PM.sel & ~PM.gaia_pm]; CT = PM[PM.ctrl]
off = lambda d: (np.abs(d.d2c) > 0.75) & ~L.spur_mask(d.p1c.values, d.d2c.values)
# (2) rho deep vs shallow
rows = []
for rng, m_s, m_c in (('all phi1', np.ones(len(S), bool), np.ones(len(CT), bool)), ('phi1 -20..-10', S.p1c.between(-20, -10).values, CT.p1c.between(-20, -10).values)):
    s = S[m_s & off(S).values]; c = CT[m_c & off(CT).values]
    for mb in range(4, 9):
        for sc in range(5):
            for deep in (False, True):
                ns = int(((s.mb == mb) & (s.sc == sc) & (s.deep == deep)).sum()); nc = int(((c.mb == mb) & (c.sc == sc) & (c.deep == deep)).sum())
                rows.append(dict(range=rng, mb=mb, r0=f'{L.MBE[mb]}-{L.MBE[mb + 1]}', sc=sc, deep=deep, n_sel=ns, n_ctl=nc, rho=(ns + 0.5) / nc if nc else np.nan))
RD = pd.DataFrame(rows); RD.to_csv(D / 'wing_rho_deep.csv', index=False)
P_ = RD.pivot_table(index=['range', 'mb', 'sc'], columns='deep', values=['n_sel', 'n_ctl', 'rho']); P_.columns = [f'{a}_{"deep" if b else "shallow"}' for a, b in P_.columns]
P_ = P_[(P_.n_ctl_deep >= 30) & (P_.n_ctl_shallow >= 30)]; P_['ratio'] = P_.rho_deep / P_.rho_shallow
print(P_.round(4).to_string(), flush=True)
# pooled deep / shallow ratio at fixed (mb, sc): Mantel-Haenszel-like: sum over strata of expected deep selected under the shallow rho
for rng in ('all phi1', 'phi1 -20..-10'):
    x = P_.loc[rng]; exp = (x.n_ctl_deep * x.n_sel_shallow / x.n_ctl_shallow).sum(); obs = x.n_sel_deep.sum()
    print(f'{rng}: deep-cell selected off-stream {int(obs)} vs {exp:.1f} expected from shallow rho at the same (r0, sigma class): ratio {obs / exp:.2f} +- {np.sqrt(obs) / exp:.2f}', flush=True)
# (1) q distributions, phi1 -20..-10, new class
w = S[S.p1c.between(-20, -10)]; QB = np.array([0, 1, 2, 3, 4, 6, 9, 15, 40])
reg = dict(core=np.abs(w.d2c) < 0.25, wing=(np.abs(w.d2c) >= 0.3) & (np.abs(w.d2c) < 1.0), ref=(np.abs(w.d2c) >= 1.0) & off(w).values)
Hs = {k: np.histogram(w.q[m], QB)[0] for k, m in reg.items()}
# background expected in core / wing from the production-style per-control rho is replaced by the ref-normalised shape; the background count
# per region comes from arm_sf integrated.csv (full, new, Cs): core = 'on' restricted to phi1 -20..-10 is not stored -> use the ref ratio of control stars
cw = CT[CT.p1c.between(-20, -10)]   # new-class background uses all control (as the talk maps)
nct = {k: int(m.sum()) for k, m in dict(core=np.abs(cw.d2c) < 0.25, wing=(np.abs(cw.d2c) >= 0.3) & (np.abs(cw.d2c) < 1.0), ref=(np.abs(cw.d2c) >= 1.0) & off(cw).values).items()}
Q = []
for k in ('core', 'wing'):
    scale = nct[k] / nct['ref']; ex = Hs[k] - scale * Hs['ref']; ev = np.sqrt(Hs[k] + scale ** 2 * Hs['ref'])
    for lo, hi, e, v, n in zip(QB[:-1], QB[1:], ex, ev, Hs[k]): Q.append(dict(region=k, q_lo=lo, q_hi=hi, N=int(n), bkg_ref_scaled=scale * Hs['ref'][list(QB[:-1]).index(lo)], excess=e, err=v))
Q = pd.DataFrame(Q); Q['chi2_2_expected_frac'] = stats.chi2.cdf(Q.q_hi, 2) - stats.chi2.cdf(Q.q_lo, 2); Q.to_csv(D / 'wing_q.csv', index=False); print(Q.round(2).to_string(index=False), flush=True)
for k in ('core', 'wing'):
    x = Q[Q.region == k]; lowq = x[x.q_hi <= 3].excess.sum(); hiq = x[x.q_lo >= 3].excess.sum()
    print(f'{k}: excess q<3 {lowq:.1f}, q>=3 {hiq:.1f} (members expect q<3 fraction {stats.chi2.cdf(3, 2):.2f}); excess total {x.excess.sum():.1f}; control-scaled reference', flush=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
for k, c in (('core', 'C0'), ('wing', 'C3')):
    x = Q[Q.region == k]; tot = x.excess.sum(); ctr = 0.5 * (x.q_lo + x.q_hi)
    ax[0].errorbar(ctr, x.excess / (x.q_hi - x.q_lo) / max(tot, 1), yerr=x.err / (x.q_hi - x.q_lo) / max(tot, 1), fmt='o-', c=c, label=f'{k} excess ({tot:.0f})')
ref = Hs['ref'] / Hs['ref'].sum() / np.diff(QB); ax[0].plot(0.5 * (QB[:-1] + QB[1:]), ref, 'k--', label='off-stream reference (background)')
qq = np.linspace(0, 40, 400); ax[0].plot(qq, stats.chi2.pdf(qq, 2), 'g:', label='chi$^2_2$ (members)')
ax[0].set_xscale('symlog', linthresh=1); ax[0].set_yscale('log'); ax[0].set_xlabel('q = PM chi$^2$ w.r.t. track'); ax[0].set_ylabel('normalised density'); ax[0].legend(fontsize=8)
ax[0].set_title('phi1 -20..-10, new class: PM-space signature of the excess', fontsize=9)
for rng, c in (('all phi1', 'k'), ('phi1 -20..-10', 'C3')):
    x = P_.loc[rng].reset_index(); ax[1].errorbar(x.mb + 0.15 * x.sc - 0.3 + (0.04 if c == 'C3' else 0), x.ratio, yerr=x.ratio * np.sqrt(1 / (x.n_sel_deep + 0.5) + 1 / (x.n_sel_shallow + 0.5)), fmt='o', c=c, ms=3, label=rng)
ax[1].axhline(1, c='k', lw=0.5); ax[1].set_yscale('log'); ax[1].set_xticks(range(4, 9)); ax[1].set_xticklabels([f'{L.MBE[k]}-{L.MBE[k + 1]}' for k in range(4, 9)])
ax[1].set_xlabel('r0 bin (points within a bin: sigma classes)'); ax[1].set_ylabel('rho(deep) / rho(shallow)'); ax[1].legend(fontsize=8)
ax[1].set_title('off-stream background ratio, deep vs shallow 0.25-deg blocks, same (r0, sigma class)', fontsize=9)
fig.savefig(D / 'fig_wing_tests.png', dpi=120); plt.close(fig); print('done')
