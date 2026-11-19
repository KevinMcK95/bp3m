"""11-02 (user: the completeness-corrected GD-1 maps seem to wipe out the spur).  Diagnostic companion to fig_gd1_talk_maps_gaia_vs_new_v3ps1_sf:
same arm (LS-PSF sample, Csd background, injection selection function) but showing what the corrected density map cannot: (1) the per-pixel
significance Z (unchanged by dividing by S), (2) the smoothed selection function S with the S = 0.1 mask edge, and the spur box.
Reads full/diag_faint_track_1102/arm_sf/maps.npz (gd1_faint_track_arm.py); writes arm_sf/fig_sf_spur_snr.png.  No new fitting."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
import os; D = GD1_DIR / 'full' / {'v3ps1': 'diag_faint_track_1102', 'v4ps1': 'diag_faint_track_v4ps1'}[os.environ.get('GD1_FT_BUILD', 'v3ps1')] / 'arm_sf'; z = np.load(D / 'maps.npz'); ext = z['ext']   # 11-03 build setting (GD1_FT_BUILD)
fig, ax = plt.subplots(3, 2, figsize=(16, 9.5), sharex=True, sharey=True, layout='constrained')
for j, (c, lab) in enumerate((('gaia_pm', 'With Gaia DR3 PMs (r$_0$ < 21)'), ('new', 'No Gaia PM (new, r$_0$ < 23)'))):
    k = f'lspsf_{c}_Csd_sel'; d, Z, S = z[k + '_dens'], z[k + '_Z'], z[k + '_Sbar']
    vm = np.nanpercentile(np.abs(d), 99)
    for i, (q, cm, lo, hi, cl) in enumerate(((d, 'RdBu_r', -vm, vm, 'members / deg$^2$ (corrected)'), (Z, 'RdBu_r', -4, 4, 'significance Z'), (S, 'viridis', 0, 1, 'selection probability S'))):
        a = ax[i, j]; im = a.imshow(q, origin='lower', aspect='auto', extent=ext, cmap=cm, vmin=lo, vmax=hi)
        if i < 2: a.contour(np.nan_to_num(Z, nan=0), levels=[3, 5], colors='k', linewidths=[0.6, 1.2], extent=ext, origin='lower')
        else: a.contour(np.nan_to_num(S, nan=0), levels=[0.1], colors='w', linewidths=0.8, extent=ext, origin='lower')
        a.add_patch(plt.Rectangle((-36, 0.5), 10, 1.1, fill=False, ec='k' if i < 2 else 'w', lw=1.2, ls='--'))
        fig.colorbar(im, ax=a, pad=0.01, label=cl)
        if i == 0: a.set_title(lab, loc='left', fontsize=13)
for a in ax[:, 0]: a.set_ylabel(r'$\Delta\varphi_2$ (deg)')
for a in ax[-1]: a.set_xlabel(r'$\varphi_1$ (deg)')
ax[0, 0].set_xlim(-65, 3); ax[0, 0].set_ylim(-3, 3)
fig.suptitle('GD-1 selection-function arm: corrected density (top), per-pixel significance (middle), selection probability (bottom); dashed box = spur', fontsize=13)
fig.savefig(D / 'fig_sf_spur_snr.png', dpi=130); print('wrote', D / 'fig_sf_spur_snr.png')
