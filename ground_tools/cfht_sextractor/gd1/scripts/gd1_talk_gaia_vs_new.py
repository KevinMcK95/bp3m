#!/usr/bin/env python3
"""Talk figure (user 11-02): GD-1 production candidates (release r1, sel_candidate = tboxe + tol1u, |dphi2| < 3 deg) split by
Gaia DR3 proper motion (user 11-02: Gaia stars only if they HAVE a Gaia PM).  Top: candidates with a Gaia DR3 5p/6p
solution; bottom: everything else = new PMs (no Gaia counterpart, or a Gaia 2p position-only counterpart).
Same sky frame / colour scale as the top panel of full/select_final_v2p/fig_final_map.png (which is left unchanged).
Counts per panel: candidates and on-stream (|dphi2| < 0.25 deg = sel_member) stars; Gaia matches without a Gaia PM (2p) noted.
Output: analysis/fig_gd1_talk_gaia_vs_new.png (+ _dark.png) and analysis/gd1_gaia_vs_new_counts.csv.
11-02 evening: input via GD1_TALK_INPUT (gd1_talk_input.py; default v3ps1 = strips_v3ps1 build, p0 arm); outputs carry the input's
suffix (_v3ps1); GD1_TALK_INPUT=r1 reproduces the r1 files above.  Figure code unchanged."""
import numpy as np, pandas as pd, pyarrow.dataset as ds, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).parent)); from gd1_talk_input import candidates, SFX
from gd1_common import GD1_DIR as G   # $GROUND_WORK_ROOT/cfht_sextractor/gd1
G = Path(G); OUT = G / 'analysis'
ON, SKY = 0.25, 3.0
from matplotlib.colors import ListedColormap
CMAP_DARK = ListedColormap(plt.cm.viridis_r(np.linspace(0, 0.62, 256)))   # dark slides: drop the darkest purples
C = candidates()      # r1: asserts 7520 / 2296 = summary_r1.json; v3ps1: pm_rows + strips, checked against members.csv
C['gaia'] = C.gaia_id >= 0
C['gaia_pm'] = C.gaia & C.gaia_astrometric_params_solved.isin([31, 95])
C['gaia_2p'] = C.gaia & ~C.gaia_pm
rows = []
for lab, d in (('gaia_pm', C[C.gaia_pm]), ('new', C[~C.gaia_pm])):
    m = d[d.sel_member]
    rows.append(dict(group=lab, candidates=len(d), members=len(m), members_r0_ge_21=int((m.sel_r0 >= 21).sum()),
                     members_gaia_2p=int(m.gaia_2p.sum()), r0_median_members=float(m.sel_r0.median())))
N = pd.DataFrame(rows); N.to_csv(OUT / f'gd1_gaia_vs_new_counts{SFX}.csv', index=False); print(N.to_string(index=False))
ng, nn = N.set_index('group').loc['gaia_pm'], N.set_index('group').loc['new']

for dark in (False, True):
    fg, bg = ('w', 'k') if dark else ('k', 'w')
    with plt.rc_context({'axes.facecolor': bg, 'figure.facecolor': bg, 'savefig.facecolor': bg, 'text.color': fg,
                         'axes.labelcolor': fg, 'xtick.color': fg, 'ytick.color': fg, 'axes.edgecolor': fg, 'font.size': 13}):
        fig, ax = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True, layout='constrained')
        for a, (sel, title) in zip(ax, ((C.gaia_pm, f'With Gaia DR3 proper motions: {int(ng.members):,} stars on the stream track'),
                                        (~C.gaia_pm, f'No Gaia proper motion (new): {int(nn.members):,} stars on the stream track '
                                                     f'({int(nn.members_gaia_2p)} have a Gaia position only)'))):
            d = C[sel].sort_values('sel_r0', ascending=False)
            sc = a.scatter(d.phi1, d.sel_dphi2, c=d.sel_r0, s=4, lw=0, cmap=CMAP_DARK if dark else 'viridis_r', vmin=16, vmax=24.5, rasterized=True)
            a.set_ylim(-SKY, SKY); a.set_ylabel('$\\Delta\\varphi_2$ (deg)'); a.set_title(title, loc='left', fontsize=13)
            for y in (ON, -ON): a.axhline(y, c=fg, lw=0.4, ls=':', alpha=0.6)
        ax[1].set_xlabel('$\\varphi_1$ (deg)'); ax[1].set_xlim(-65, 3)
        fig.colorbar(sc, ax=ax, pad=0.01, label='r$_0$ (mag)', aspect=30)
        fig.savefig(OUT / f'fig_gd1_talk_gaia_vs_new{SFX}{"_dark" if dark else ""}.png', dpi=150); plt.close(fig)
print('saved', OUT / f'fig_gd1_talk_gaia_vs_new{SFX}.png')
