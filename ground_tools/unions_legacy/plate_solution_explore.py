"""
Polynomial plate solutions (3rd and 4th order) for a CFHT/UNIONS MegaCam
photcal.cat file.

For each polynomial order we fit per-CCD:
    xi(x,y)  = sum_{i+j <= p} c_ij * x^i * y^j
    eta(x,y) = sum_{i+j <= p} d_ij * x^i * y^j

where (xi, eta) are gnomonic-projected tangent-plane coords (arcsec) and
(x, y) are local CCD pixel coords normalised to [-1, 1].
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
CAT  = data_root('CFHT', 'UNIONS', 'cat_files', '1796233p.photcal.cat')   # read only
OUT  = work_root('CFHT', 'UNIONS')

# ── 1. Load catalog ───────────────────────────────────────────────────────────

cat = pd.read_csv(CAT, comment='#', sep=r'\s+', header=None,
                  names=['ra','dec','x','y','ext','mag','magerr','flux_radius',
                         'flags','photflags'])

good = (cat['flags'] == 0) & ((cat['photflags'] & 2) == 0) & (cat['magerr'] < 0.5)
cat  = cat[good].copy()
print(f'Stars after quality cuts: {len(cat)}  ({cat["ext"].nunique()} CCDs)')

cat['sigma_pos'] = cat['flux_radius'] * cat['magerr'] / 1.28
MEGACAM_SCALE = 0.187  # arcsec/px nominal

# ── 2. Gnomonic projection ────────────────────────────────────────────────────

ra0  = np.median(cat['ra'].values)
dec0 = np.median(cat['dec'].values)
print(f'Tangent point: RA0={ra0:.5f}  Dec0={dec0:.5f}')

r2d = np.pi / 180
ra_r  = cat['ra'].values  * r2d
dec_r = cat['dec'].values * r2d
ra0_r = ra0  * r2d
dec0_r = dec0 * r2d

denom = (np.sin(dec0_r)*np.sin(dec_r)
         + np.cos(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r))

cat['xi']  = (np.cos(dec_r)*np.sin(ra_r - ra0_r) / denom) / r2d * 3600
cat['eta'] = ((np.cos(dec0_r)*np.sin(dec_r)
               - np.sin(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r)) / denom) / r2d * 3600

# ── 3. Polynomial helpers ─────────────────────────────────────────────────────

def poly_terms(x, y, order):
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            cols.append(x**i * y**(p - i))
    return np.column_stack(cols)

def n_terms(order):
    return (order + 1) * (order + 2) // 2

def fit_poly(x, y, xi, eta, weights, order):
    A  = poly_terms(x, y, order)
    sw = np.sqrt(weights)[:, None]
    Aw = A * sw
    cx = np.linalg.lstsq(Aw, xi  * sw[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(Aw, eta * sw[:, 0], rcond=None)[0]
    rxi  = xi  - A @ cx
    reta = eta - A @ cy
    return rxi, reta, cx, cy

# ── 4. Fit per-CCD for orders 3 and 4 ────────────────────────────────────────

ORDERS = [3, 4]
ORDER_LABELS = {3: 'Cubic (20p/CCD)', 4: 'Quartic (30p/CCD)'}

results = {}

for order in ORDERS:
    res_xi_all  = np.full(len(cat), np.nan)
    res_eta_all = np.full(len(cat), np.nan)
    npar = n_terms(order)

    for ext in sorted(cat['ext'].unique()):
        mask = (cat['ext'] == ext).values
        sub  = cat[mask]

        x0 = sub['x'].mean();  y0 = sub['y'].mean()
        xs = (sub['x'].max() - sub['x'].min()) / 2 or 1
        ys = (sub['y'].max() - sub['y'].min()) / 2 or 1
        xc = (sub['x'].values - x0) / xs
        yc = (sub['y'].values - y0) / ys

        sigma_as = sub['sigma_pos'].values * MEGACAM_SCALE
        w = 1.0 / np.clip(sigma_as, 0.002, np.inf)**2

        if len(sub) < npar * 2:
            continue

        rxi, reta, _, _ = fit_poly(xc, yc, sub['xi'].values, sub['eta'].values, w, order)
        res_xi_all[mask]  = rxi
        res_eta_all[mask] = reta

    df_res = cat.copy()
    df_res['res_xi']  = res_xi_all
    df_res['res_eta'] = res_eta_all
    df_res['res_tot'] = np.sqrt(res_xi_all**2 + res_eta_all**2)
    results[order] = df_res

    ok = ~np.isnan(res_xi_all)
    rms_xi  = np.sqrt(np.nanmean(res_xi_all[ok]**2))
    rms_eta = np.sqrt(np.nanmean(res_eta_all[ok]**2))
    rms_tot = np.sqrt(rms_xi**2 + rms_eta**2)
    print(f'Order {order} ({npar} terms/coord/CCD):  '
          f'RMS xi={rms_xi*1e6:.2f} µas  eta={rms_eta*1e6:.2f} µas  '
          f'total={rms_tot*1e6:.2f} µas')

# ── 5. Plate scale and rotation from cubic linear terms ───────────────────────
# poly_terms order: [const, y, x, ...] → cx[1]=∂ξ/∂yc, cx[2]=∂ξ/∂xc
# Jacobian at chip centre (xc=yc=0):
#   J = [[cx[2]/xs, cx[1]/ys], [cy[2]/xs, cy[1]/ys]]
# plate_scale = sqrt(|det(J)|),  rotation = atan2(cy[2]/xs, cx[2]/xs)

scales, rotations = [], []
for ext in sorted(cat['ext'].unique()):
    sub = cat[cat['ext'] == ext]
    x0 = sub['x'].mean(); y0 = sub['y'].mean()
    xs = (sub['x'].max() - sub['x'].min()) / 2 or 1
    ys = (sub['y'].max() - sub['y'].min()) / 2 or 1
    xc = (sub['x'].values - x0) / xs
    yc = (sub['y'].values - y0) / ys
    sigma_as = sub['sigma_pos'].values * MEGACAM_SCALE
    w = 1.0 / np.clip(sigma_as, 0.002, np.inf)**2
    if len(sub) < n_terms(3): continue
    _, _, cx, cy = fit_poly(xc, yc, sub['xi'].values, sub['eta'].values, w, 3)
    dxi_dx  = cx[2] / xs;  dxi_dy  = cx[1] / ys
    deta_dx = cy[2] / xs;  deta_dy = cy[1] / ys
    det_J = dxi_dx * deta_dy - dxi_dy * deta_dx
    scales.append(np.sqrt(abs(det_J)))
    rotations.append(np.degrees(np.arctan2(deta_dx, dxi_dx)))

print(f'\nFrom cubic linear terms (plate scale & rotation per CCD):')
print(f'  Plate scale: {np.median(scales)*1000:.2f} ± {np.std(scales)*1000:.2f} mas/px')
print(f'  Rotation:    {np.median(rotations):.4f} ± {np.std(rotations):.4f} deg')

# ── 6. Residual plots (µas scale) ────────────────────────────────────────────

fig = plt.figure(figsize=(14, 10))
fig.suptitle('CFHT/UNIONS 1796233p — Plate solution residuals\n'
             f'Tangent point: RA={ra0:.4f}° Dec={dec0:.4f}°', fontsize=13)

nrow, ncol = len(ORDERS), 3
gs = gridspec.GridSpec(nrow, ncol, figure=fig, hspace=0.45, wspace=0.35)

vlim_uas = 30   # µas colour scale

for row, order in enumerate(ORDERS):
    df  = results[order]
    ok  = df['res_xi'].notna()
    label = ORDER_LABELS[order]
    rms_xi  = np.sqrt(np.nanmean(df['res_xi']**2))
    rms_eta = np.sqrt(np.nanmean(df['res_eta']**2))

    res_xi_uas  = df.loc[ok, 'res_xi']  * 1e6
    res_eta_uas = df.loc[ok, 'res_eta'] * 1e6
    res_tot_uas = df.loc[ok, 'res_tot'] * 1e6

    # Panel 1: residuals on sky
    ax1 = fig.add_subplot(gs[row, 0])
    sc = ax1.scatter(df.loc[ok,'xi'], df.loc[ok,'eta'],
                     c=res_tot_uas, s=2, cmap='RdYlGn_r',
                     vmin=0, vmax=vlim_uas, rasterized=True)
    plt.colorbar(sc, ax=ax1, label='|resid| (µas)')
    ax1.set_xlabel('ξ (arcsec)')
    ax1.set_ylabel('η (arcsec)')
    ax1.set_title(f'{label}\nRMS: ξ={rms_xi*1e6:.1f} η={rms_eta*1e6:.1f} µas')
    ax1.set_aspect('equal')

    # Panel 2: residuals vs magnitude
    ax2 = fig.add_subplot(gs[row, 1])
    mag_bins = np.arange(17, 24, 0.5)
    bin_rms, bin_cen = [], []
    for m0, m1 in zip(mag_bins[:-1], mag_bins[1:]):
        sel = ok & df['mag'].between(m0, m1)
        if sel.sum() > 5:
            bin_rms.append(np.sqrt(np.mean(df.loc[sel,'res_tot']**2)) * 1e6)
            bin_cen.append((m0+m1)/2)
    ax2.scatter(df.loc[ok,'mag'], res_tot_uas, s=2, alpha=0.3,
                color='steelblue', rasterized=True)
    ax2.plot(bin_cen, bin_rms, 'ro-', ms=5, label='binned RMS')
    ax2.set_xlabel('MAG_PHOT')
    ax2.set_ylabel('|resid| (µas)')
    ax2.set_ylim(0, 50)
    ax2.set_xlim(17, 24)
    ax2.legend(fontsize=8)
    ax2.set_title('Residual vs magnitude')

    # Panel 3: histogram of residuals
    ax3 = fig.add_subplot(gs[row, 2])
    bins = np.linspace(-40, 40, 60)
    ax3.hist(res_xi_uas,  bins=bins, alpha=0.6,
             label=f'ξ σ={np.std(res_xi_uas):.1f} µas',  color='steelblue')
    ax3.hist(res_eta_uas, bins=bins, alpha=0.6,
             label=f'η σ={np.std(res_eta_uas):.1f} µas', color='tomato')
    ax3.set_xlabel('Residual (µas)')
    ax3.set_ylabel('N')
    ax3.legend(fontsize=8)
    ax3.set_title('Residual distribution')

plt.savefig(OUT / 'plate_solution_residuals.png', dpi=150, bbox_inches='tight')
print(f'\nSaved: {OUT}/plate_solution_residuals.png')

# ── 7. Per-CCD RMS summary ────────────────────────────────────────────────────

print('\nPer-CCD RMS (µas):')
print(f"{'CCD':>4}  {'N':>5}  ord3_ξ  ord3_η  ord4_ξ  ord4_η")
for ext in sorted(cat['ext'].unique()):
    n = (cat['ext']==ext).sum()
    parts = [f'{ext:4d}', f'{n:5d}']
    for order in ORDERS:
        df  = results[order]
        sel = df['ext'] == ext
        rxi  = np.sqrt(np.nanmean(df.loc[sel,'res_xi']**2))
        reta = np.sqrt(np.nanmean(df.loc[sel,'res_eta']**2))
        parts.append(f'{rxi*1e6:6.1f} {reta*1e6:6.1f}')
    print('  '.join(parts))

# ── 8. Histogram of plate scale and rotation per CCD ─────────────────────────

scales_arr = np.array(scales) * 1000   # mas/px
rots_arr   = np.array(rotations)

fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle('CFHT/UNIONS 1796233p — Per-CCD plate scale and rotation (cubic fit)', fontsize=12)

ax = axes[0]
ax.hist(scales_arr, bins=20, color='steelblue', edgecolor='white')
ax.axvline(np.median(scales_arr), color='tomato', lw=2, linestyle='--',
           label=f'Median = {np.median(scales_arr):.2f} mas/px')
ax.set_xlabel('Plate scale (mas/px)')
ax.set_ylabel('N CCDs')
ax.set_title(f'Plate scale across {len(scales_arr)} CCDs\n'
             f'Median = {np.median(scales_arr):.2f} ± {np.std(scales_arr):.2f} mas/px')
ax.legend(fontsize=9)

ax = axes[1]
pop0   = rots_arr[np.abs(rots_arr) < 90]
pop180 = rots_arr[np.abs(rots_arr) > 90]
ax.hist(rots_arr, bins=np.linspace(-180, 180, 37), color='steelblue', edgecolor='white')
if len(pop0) > 0:
    ax.axvline(np.median(pop0), color='tomato', lw=2, linestyle='--',
               label=f'Pop ~0°: {np.median(pop0):.2f}° (n={len(pop0)})')
if len(pop180) > 0:
    ax.axvline(np.median(pop180), color='darkorange', lw=2, linestyle='--',
               label=f'Pop ~180°: {np.median(pop180):.2f}° (n={len(pop180)})')
ax.set_xlabel('Rotation (deg)')
ax.set_ylabel('N CCDs')
ax.set_title(f'Rotation across {len(rots_arr)} CCDs\n(two populations from MegaCam CCD flip)')
ax.set_xlim(-180, 180)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT / 'per_ccd_scale_rotation.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT}/per_ccd_scale_rotation.png')
