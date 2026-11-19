"""11-02: figures for the PS1-colour diagnosis (inputs from gd1_ps1_colour_diag.py, full/diag_ps1_colours_1102/).
fig_ps1_halfwidth.png  per PS1 colour: (1) residual from the held-out locus vs r_0 for clean members (on-stream, tbox, passing every
                       LS / SDSS / Gaia colour) with the p1 half-width (median error of all point sources) and the own-error half-width;
                       (2) background-subtracted fraction of those members each cut rejects; (3) members' own colour error / the median
                       error used by p1; (4) raw colour - MIST vs the error of the redder band (err < 0.1 truncation).
fig_ps1_arm_scores.png held-out scores p0 / p1 / p2 (if select_final_v3ps1_ps1p2 exists): tbox + all (area norm) and tboxe + tol1u (ctrl)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; D = O / 'diag_ps1_colours_1102'
R = pd.read_parquet(D / 'rows_diag.parquet')
PSK = ['ps_gr', 'ps_ri', 'ps_iz', 'ps_zy']; RED = dict(ps_gr='r', ps_ri='i', ps_iz='z', ps_zy='y'); LAB = dict(ps_gr='g−r', ps_ri='r−i', ps_iz='i−z', ps_zy='z−y')
NON = ['ls_gr', 'ls_rz', 'ls_ri', 'ls_iz', 'sd_ug', 'sd_gr', 'sd_ri', 'ga_bprp']
H = np.stack([R[f'h_{k}_held'] for k in NON], 1); Ok = np.stack([R[f'o_{k}_held'] for k in NON], 1)
clean = R.pm_tbox.values & ((H & ~Ok).sum(1) == 0) & (H.sum(1) >= 2) & (R.Mr.values >= 4.0)   # on and off rows; W subtracts background
CB, CO = '#1f6fb4', '#e08214'   # own-error (blue) vs p1 median-error (orange)
RB = np.array([16, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22]); RCc = 0.5 * (RB[:-1] + RB[1:])
fig, ax = plt.subplots(4, 4, figsize=(17, 14), sharex='row')
for c, k in enumerate(PSK):
    m = clean & np.isfinite(R[f'res_{k}'].values); on = m & R.on.values; rr = R.rr.values
    hw_own = np.maximum(0.06, 3 * np.hypot(R[f'{k}_e'], R[f'sint_{k}'])).values; hw_med = R[f'hw_{k}'].values; res = R[f'res_{k}'].values
    a = ax[0, c]; a.scatter(rr[on], res[on], s=3, c='0.35', lw=0, alpha=0.6, rasterized=True)
    mo, mm = [], []
    for lo, hi in zip(RB[:-1], RB[1:]):
        b = on & (rr >= lo) & (rr < hi); mo.append(np.median(hw_own[b]) if b.sum() >= 10 else np.nan); mm.append(np.median(hw_med[b]) if b.sum() >= 10 else np.nan)
    for s_ in (1, -1):
        a.plot(RCc, s_ * np.array(mm), c=CO, lw=2, label='p1 half-width (median error at r$_0$)' if s_ == 1 else None)
        a.plot(RCc, s_ * np.array(mo), c=CB, lw=2, ls='--', label='own-error half-width (median)' if s_ == 1 else None)
    a.set_ylim(-0.45, 0.45); a.axhline(0, c='0.7', lw=0.5); a.set_title(f'PS1 {LAB[k]}', fontsize=12)
    if c == 0: a.set_ylabel('colour − locus (held-out loci)'); a.legend(fontsize=8, loc='upper left')
    a = ax[1, c]; W = R.w.values
    for hw, col, lab, mk in ((hw_med, CO, 'p1 cut (median error)', 'o'), (hw_own, CB, 'own-error cut', 's')):
        f = []
        for lo, hi in zip(RB[:-1], RB[1:]):
            b = m & (rr >= lo) & (rr < hi); den = (W[b]).sum(); f.append((W[b] * (np.abs(res[b]) > hw[b])).sum() / den if b[R.on.values].sum() >= 10 and den > 5 else np.nan)
        a.plot(RCc, f, marker=mk, c=col, lw=1.5, ms=6, label=lab)
    a.axhline(0.0027, c='0.5', lw=0.8, ls=':'); a.set_ylim(-0.02, 0.45)
    if c == 0: a.set_ylabel('members rejected\n(background-subtracted)'); a.legend(fontsize=8)
    a = ax[2, c]; rat = (R[f'{k}_e'] / R[f'med_{k}']).values; q = []
    for lo, hi in zip(RB[:-1], RB[1:]):
        b = on & (rr >= lo) & (rr < hi); q.append(np.percentile(rat[b], [16, 50, 84]) if b.sum() >= 10 else [np.nan] * 3)
    q = np.array(q); a.fill_between(RCc, q[:, 0], q[:, 2], color=CB, alpha=0.2, lw=0); a.plot(RCc, q[:, 1], c=CB, lw=2)
    a.axhline(1, c='0.3', lw=0.8, ls=':'); a.set_ylim(0, 3.5); a.set_xlabel('r$_0$ (mag)')
    if c == 0: a.set_ylabel('member colour error /\nmedian error of all point sources')
    a = ax[3, c]; e = R[f'ps_{RED[k]}_err'].values; raw = res + 0   # residual vs redder-band error, and the raw offset from MIST
    EB = np.array([0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.085, 0.1]); EC = 0.5 * (EB[:-1] + EB[1:]); y1 = []
    for lo, hi in zip(EB[:-1], EB[1:]):
        b = on & (e >= lo) & (e < hi); y1.append(np.median(res[b]) if b.sum() >= 15 else np.nan)
    a.scatter(e[on], res[on], s=3, c='0.35', lw=0, alpha=0.5, rasterized=True); a.plot(EC, y1, c=CB, lw=2, marker='s', ms=5, label='median (held-out locus)')
    a.axhline(0, c='0.7', lw=0.5); a.set_ylim(-0.3, 0.3); a.set_xlabel(f'PS1 {RED[k]} error (mag; cut at 0.1)')
    if c == 0: a.set_ylabel('colour − locus'); a.legend(fontsize=8)
fig.suptitle('Why the PS1 colours lose GD-1 members: clean members = on-stream, PM tbox, passing every LS / SDSS / Gaia colour (held-out loci)', fontsize=12)
fig.tight_layout(); fig.savefig(D / 'fig_ps1_halfwidth.png', dpi=110); plt.close(fig)

# ---------- arm scores
arms = [('p0 (no PS1 colours)', 'select_final_v3ps1', '0.45'), ('p1 (PS1, median-error cuts)', 'select_final_v3ps1_ps1p', CO),
        ('p2 (PS1, own errors, joint χ²)', 'select_final_v3ps1_ps1p2', CB)]
arms = [a for a in arms if (O / a[1] / 'scores.csv').exists()]
fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
for r_, (pm, ph, norm) in enumerate((('tbox', 'all', 'area'), ('tboxe', 'tol1u', 'ctrl'))):
    for c_, (q, lab) in enumerate((('excess', 'held-out excess'), ('SN', 'S/N'), ('purity', 'purity'), ('eff', 'efficiency E(PM&phot)/E(PM)'))):
        a = ax[r_, c_]
        for j, (name, sd, col) in enumerate(arms):
            T = pd.read_csv(O / sd / 'scores.csv'); s = T[(T.norm == norm) & (T.pm == pm) & (T.phot == ph) & (T.score == 'heldout')].set_index('subset').loc[['all', 'bright', 'faint']]
            err = s.sE if q == 'excess' else (s.s_eff if q == 'eff' else None)
            a.errorbar(np.arange(3) + (j - 1) * 0.22, s[q], yerr=err, fmt='o', ms=7, c=col, label=name, capsize=2)
        a.set_xticks(range(3)); a.set_xticklabels(['all', 'bright (r$_0$<21)', 'faint']); a.set_title(f'{pm} + {ph} ({norm} norm): {lab}', fontsize=10); a.grid(axis='y', lw=0.3)
ax[0, 0].legend(fontsize=9); fig.suptitle('GD-1 v3ps1: held-out split-half scores by PS1-colour arm', fontsize=12)
fig.tight_layout(); fig.savefig(D / 'fig_ps1_arm_scores.png', dpi=110); plt.close(fig)
print('saved', D / 'fig_ps1_halfwidth.png', D / 'fig_ps1_arm_scores.png')
