"""GD-1 MegaCam baseline map (from analysis/gd1_megacam_baseline_grid.csv) with the literature substructure overlaid:
spur ~(-33, +1) spanning phi1 -36..-28 (Price-Whelan & Bonaca 2018; Bonaca+2019), blob ~(-14, -1) (Bonaca+2019),
gaps at phi1 ~ -40 and ~ -20 (PWB18), and the cocoon: Malhan+2019 (-10 < phi1 < 0), DESI EDR (Valluri+2024) broad
component (FWHM ~2.9 deg in phi2) over -30 < phi1 < 2, possibly to -38.  Output analysis/fig_gd1_megacam_baseline_features.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; g = pd.read_csv(G / 'analysis/gd1_megacam_baseline_grid.csv').sort_values('baseline_yr')
mem = pd.read_csv(G / 'analysis/gd1_members_pwb18box_footprint_DM14.5.csv')
fig, ax = plt.subplots(figsize=(16, 5.2))
sc = ax.scatter(g.phi1, g.phi2, c=g.baseline_yr, s=2.2, marker='s', cmap='viridis', vmin=0, vmax=19, lw=0, rasterized=True)
cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.02, shrink=0.75); cb.set_label('max MegaCam baseline (yr)')
ax.scatter(mem.phi1, mem.phi2, s=4, c='red', lw=0, label='prototype GD-1 members', zorder=4)
hw = 2.9 / 2
ax.add_patch(Rectangle((-30, -hw), 32, 2 * hw, fill=False, ec='orange', lw=1.6, ls='-', zorder=5, label='cocoon, DESI EDR (FWHM 2.9 deg, -30 < phi1 < 2)'))
ax.add_patch(Rectangle((-38, -hw), 8, 2 * hw, fill=False, ec='orange', lw=1.2, ls=':', zorder=5, label='cocoon, possible extension to -38'))
ax.add_patch(Rectangle((-10, -hw - 0.15), 10, 2 * hw + 0.3, fill=False, ec='gold', lw=1.2, ls='--', zorder=5, label='cocoon, Malhan+2019 detection (-10 < phi1 < 0)'))
ax.add_patch(Rectangle((-36, 0.5), 8, 1.3, fill=False, ec='magenta', lw=2, zorder=6, label='spur (PWB18; Bonaca+2019 centre (-33, +1))'))
ax.add_patch(Ellipse((-14, -1), 2, 2, fill=False, ec='cyan', lw=2, zorder=6, label='blob (Bonaca+2019, (-14, -1))'))
for x in (-40, -20): ax.annotate('gap', (x, -1.9), xytext=(x, -3.1), ha='center', fontsize=9, color='k', arrowprops=dict(arrowstyle='->', color='k'), zorder=6)
ax.axhline(0, color='0.3', ls='--', lw=0.7); ax.set_xlim(-67, 9); ax.set_ylim(-6, 6); ax.set_aspect('equal'); ax.set_facecolor('0.93')
ax.set_xlabel(r'$\phi_1$ (deg)'); ax.set_ylabel(r'$\phi_2$ (deg)')
ax.plot([-38.5, 2.5, 2.5, -38.5, -38.5], [-3, -3, 3, 3, -3], color='0.25', lw=0.9, ls='-.', zorder=5, label='+-3 deg extension')
ax.set_title('GD-1 MegaCam coverage and longest baseline incl. the +-3 deg spur/cocoon extension (2,799 frames)', fontsize=10)
ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.2), ncol=3, fontsize=8, frameon=False)
fig.savefig(G / 'analysis/fig_gd1_megacam_baseline_features.png', dpi=150, bbox_inches='tight'); print('written')
