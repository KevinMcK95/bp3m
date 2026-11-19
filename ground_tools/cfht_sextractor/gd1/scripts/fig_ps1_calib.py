"""10-29 summary figure of calib_ps1.py (M3ri, point-source error model with s(m)): (1) per-axis robust rms of cross-fitted held-out
calibrator residuals vs detection mag per filter (M0 raw vs M3ri) with the median centroid error, (2) held-out Gaia pull sd vs mag,
(3) point-source repeat-pair (half 1) pull sd vs mag, (4) colour trend of the Dec residual (M2 vs M3ri) per filter."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
Q = GD1_DIR / 'calib_ps1'
mb = pd.read_csv(Q / 'cv_magbins_s010.csv'); V = pd.read_csv(Q / 'validation.csv'); cb = pd.read_csv(Q / 'cv_colourbins_s010.csv')
fig, ax = plt.subplots(1, 4, figsize=(23, 5)); x = lambda d: 0.5 * (d.m_lo + d.m_hi)
for i, f in enumerate('grizy'):
    for mdl, ls in (('M0', ':'), ('M3ri', '-')):
        w = mb[(mb.model == mdl) & (mb.filt == f)]; ax[0].plot(x(w), 0.5 * (w.mad_x + w.mad_y), ls, marker='o', ms=3, c=f'C{i}', label=f'{f} {mdl}' if mdl == 'M3ri' else None)
    w = mb[(mb.model == 'M3ri') & (mb.filt == f)]; ax[0].plot(x(w), w.sig_c, '--', c=f'C{i}', alpha=0.4)
    for j, (t, a) in enumerate((('heldout_gaia', ax[1]), ('repeat_pairs_half1_point', ax[2]))):
        w = V[(V.test == t) & (V.filt == f)]; a.plot(x(w), w.pull_sd, 'o-', c=f'C{i}', label=f)
    w = cb[(cb.filt == f) & cb.kind.isin(['M2', 'M3ri'])]
    for k, ls in (('M2', ':'), ('M3ri', '-')):
        u = w[w.kind == k]; c = u.cb.str.strip('(]').str.split(', ', expand=True).astype(float).mean(1)
        ax[3].plot(c, u.med_ry, ls, marker='o', ms=3, c=f'C{i}', label=f'{f} {k}')
ax[0].set_yscale('log'); ax[0].set_xlabel('PS1 detection PSF mag'); ax[0].set_ylabel('robust rms per axis (mas)'); ax[0].legend(fontsize=7, ncol=2)
ax[0].set_title('held-out calibrator residuals: M0 (dotted) vs M3ri; dashed = centroid error', fontsize=9)
for a, t in ((ax[1], 'held-out Gaia stars (30 %): pull sd'), (ax[2], 'point-source repeat pairs, half 1: pull sd')):
    a.axhline(1, c='k', lw=0.7); a.set_ylim(0.5, 1.5); a.set_xlabel('PS1 detection PSF mag'); a.set_title(t, fontsize=9); a.legend(fontsize=7)
ax[3].axhline(0, c='k', lw=0.5); ax[3].set_xlabel('Gaia BP-RP'); ax[3].set_ylabel('median Dec residual (mas)'); ax[3].legend(fontsize=6, ncol=2)
ax[3].set_title('DCR: M2 (no colour term, dotted) vs M3ri', fontsize=9)
fig.suptitle('PS1 DR2 pilot (GD-1, 11.4M detections) recalibrated to Gaia DR3: per-image quadratic + per-exposure g-r, r-i terms', fontsize=11)
fig.tight_layout(); fig.savefig(Q / 'fig_ps1_calib.png', dpi=110); print('ok')
