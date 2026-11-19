#!/usr/bin/env python3
"""11-07 summary figure: PS1 seeing error scale (es1) + parameter term (_pc).  (a) held-out Gaia chi2/2 vs G for the 2x2 arms
(validate_cov h0, n-weighted over bands); (b) repeat-pair pull sd vs seeing quintile before / after es1 (errscale_seeing M0 rows);
(c) per (visit, detector) shift of bright (<16) minus faint (18.5-20) calibrators: total and detector-persistent rms (vd_struct, arm without es1)."""
import re, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from gxy.gt_paths import work_root
R = work_root('ground_xycal'); E = R / 'errscale'; L = R / 'logs'
C1, C2, INK, MUT = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e'
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
gb = [(0, 17), (17, 18), (18, 19), (19, 20), (20, 21)]; gx = [16.5, 17.5, 18.5, 19.5, 20.5]  # G < 17 plotted at 16.5
for tag, col in (('', C1), ('_ps1_es1', C2)):
    V = pd.read_csv(E / f'validate_cov_ps1_I3E2{tag}_h0.csv')
    for arm, ls in (('no_param', '--'), ('param', '-')):
        S = V[V.arm == arm]; y = [np.average(S[f'chi2_half_G{lo}_{hi}'], weights=S.n) for lo, hi in gb]
        ax[0].plot(gx, y, ls, color=col, lw=2, marker='o', ms=7, label=f'{"seeing scale" if tag else "no scale"}, {"+ param term" if arm == "param" else "no param term"}')
ax[0].axhline(1, color=MUT, lw=1, ls=':'); ax[0].set_yscale('log'); ax[0].set_yticks([0.5, 0.7, 1, 1.5, 2, 3], ['0.5', '0.7', '1', '1.5', '2', '3']); ax[0].minorticks_off(); ax[0].set_xlabel('Gaia G (first point: G < 17)'); ax[0].set_ylabel('held-out mean χ²/2 (all bands)')
ax[0].set_title('(a) PS1 held-out Gaia calibrators (fold 0)', fontsize=11, loc='left'); ax[0].legend(fontsize=8, frameon=False)
def pulls(fn):
    out = {}
    for b, l in re.findall(r'=== ps1 (\w):.*?\n  M0 .*?by seeing quintile ([\d. ]+) \|', open(fn).read()): out[b] = list(map(float, l.split()))
    return out
P0, P1 = pulls(L / 'errscale_seeing_ps1.log'), pulls(L / 'errscale_seeing_ps1_es1_pc.log'); q = np.arange(1, 6)
for b in 'grizy':
    ax[1].plot(q, P0[b], '--', color=C1, lw=1.5, marker='o', ms=6); ax[1].plot(q, P1[b], '-', color=C2, lw=1.5, marker='o', ms=6)
    ax[1].text(5.12, P0[b][-1] + {'i': 0.03, 'y': -0.03}.get(b, 0), b, color=INK, fontsize=9, va='center')
ax[1].plot([], [], '--', color=C1, marker='o', label='before: no scale'); ax[1].plot([], [], '-', color=C2, marker='o', label='after: seeing scale + refit floors')
ax[1].axhline(1, color=MUT, lw=1, ls=':'); ax[1].set_xticks(q, ['best', '2', '3', '4', 'worst']); ax[1].set_xlabel('seeing quintile'); ax[1].set_ylabel('repeat-pair pull sd (held-out objects)')
ax[1].set_title('(b) non-Gaia repeat pairs, 3 PS1 fields', fontsize=11, loc='left'); ax[1].legend(fontsize=8, frameon=False, loc='upper left')
T = pd.read_csv(E / 'vd_shift_ps1.csv'); xb = np.arange(len(T)); w = 0.38
ax[2].bar(xb - w / 2 - 0.01, T.total, w, color=C1, label='total (per chip-exposure)'); ax[2].bar(xb + w / 2 + 0.01, T.persistent, w, color=C2, label='same chip, all exposures')
ax[2].set_xticks(xb, T.band); ax[2].set_ylabel('rms of bright − faint shift [mas]'); ax[2].set_xlabel('band')
ax[2].set_title('(c) bright (<16) − faint (18.5–20) per chip-exposure', fontsize=11, loc='left'); ax[2].legend(fontsize=8, frameon=False)
for a in ax: a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.25, lw=0.6)
fig.tight_layout(); fig.savefig(R / 'figures' / 'ps1_errscale_bright_1107.png', dpi=130)
