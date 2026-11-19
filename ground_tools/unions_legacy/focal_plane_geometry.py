"""
focal_plane_geometry.py

Two analyses using the solved cubic WCS polynomials:

1. CCD pixel-space geometry (PA-independent)
   For each image, compute the sky position of ext 23's chip centre from its WCS.
   Project that sky position into pixel space on every other CCD using their WCS.
   The resulting pixel offset from each CCD's own centre should be a CONSTANT
   VECTOR for a rigid camera, regardless of camera PA.

   Implementation: use the reference-pixel-evaluated xi values (not cx0) so the
   star-centroid noise cancels exactly.

2. Pointing stability
   Project (RA0,Dec0) = (xi=0,eta=0) into pixel space on each CCD.
   The offset from the chip centre should be a fixed vector.
   Here we again use the reference-pixel correction to avoid centroid noise.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
BASE    = work_root('CFHT', 'UNIONS')   # detector table (cfht_unions_build_catalog.py) + figures
DET_CSV = BASE / 'cfht_unions_detectors.csv'
OUT_DIR = BASE

# ── Load ──────────────────────────────────────────────────────────────────────
print('Loading detectors …')
det = pd.read_csv(DET_CSV)
print(f'  {len(det):,} rows  {det["expnum"].nunique():,} images  {det["ext"].nunique()} CCDs')

CX = [f'cx{k}' for k in range(10)]
CY = [f'cy{k}' for k in range(10)]

# ── Reference pixel per CCD: median chip centre across all 21,200 images ─────
ext_x0_ref = det.groupby('ext')['x0'].median()
ext_y0_ref = det.groupby('ext')['y0'].median()
ext_xs_ref = det.groupby('ext')['xs'].median()
ext_ys_ref = det.groupby('ext')['ys'].median()
det['x0_ref'] = det['ext'].map(ext_x0_ref)
det['y0_ref'] = det['ext'].map(ext_y0_ref)
det['xs_ref'] = det['ext'].map(ext_xs_ref)
det['ys_ref'] = det['ext'].map(ext_ys_ref)

# Normalised coords of the reference pixel in each image's polynomial frame
det['xc_ref'] = (det['x0_ref'] - det['x0']) / det['xs']
det['yc_ref'] = (det['y0_ref'] - det['y0']) / det['ys']

# ── Evaluate polynomial at reference pixel ─────────────────────────────────────
# xi_cen = tangent-plane ξ (arcsec) at chip centre for each CCD in each image.
# The centroid-noise in cx0 cancels: xi_cen ≈ true focal-plane ξ of that pixel.
xc = det['xc_ref'].values;  yc = det['yc_ref'].values
cx = det[CX].values;        cy = det[CY].values

def eval_cubic(xc, yc, c):
    return (c[:,0]
            + c[:,1]*yc + c[:,2]*xc
            + c[:,3]*yc**2 + c[:,4]*xc*yc + c[:,5]*xc**2
            + c[:,6]*yc**3 + c[:,7]*xc*yc**2 + c[:,8]*xc**2*yc + c[:,9]*xc**3)

det['xi_cen']  = eval_cubic(xc, yc, cx)   # arcsec
det['eta_cen'] = eval_cubic(xc, yc, cy)

# ── Identify central CCD ──────────────────────────────────────────────────────
ext_xi_med  = det.groupby('ext')['xi_cen'].median()
ext_eta_med = det.groupby('ext')['eta_cen'].median()
fp_r = np.sqrt(ext_xi_med**2 + ext_eta_med**2)
ext_mid = int(fp_r.idxmin())
print(f'\nCentral CCD: ext {ext_mid}  (r = {fp_r[ext_mid]/60:.2f} arcmin from pointing)')

# Join ext 23 xi/eta values per image
mid_vals = (det.loc[det['ext']==ext_mid, ['expnum','xi_cen','eta_cen']]
              .rename(columns={'xi_cen':'xi_mid','eta_cen':'eta_mid'}))
det = det.merge(mid_vals, on='expnum', how='left')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ANALYSIS 1: pixel-space inter-CCD geometry (PA-independent)
#
# For each image and each CCD k, find the pixel offset from k's chip centre
# (x0_ref_k, y0_ref_k) to where ext 23's chip centre maps in CCD k's pixel frame.
#
# Algorithm:
#   dxi  = xi_mid  - xi_cen_k   (tangent-plane ξ of ext23 centre minus CCD k centre)
#   deta = eta_mid - eta_cen_k
#   Solve linearised polynomial: [cx2, cx1; cy2, cy1] [δxc; δyc]^T = [dxi; deta]^T
#   dx_to_23 = δxc × xs_i   (physical pixels from x0_ref_k)
#   dy_to_23 = δyc × ys_i
#
# The centroid noise in xi_cen cancels: both xi_mid and xi_cen_k are evaluated
# at their respective CCD reference pixels, so the difference is purely the
# focal-plane separation corrected for each image's star-centroid offsets.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
dxi  = (det['xi_mid']  - det['xi_cen']).values
deta = (det['eta_mid'] - det['eta_cen']).values

a11 = det['cx2'].values;  a12 = det['cx1'].values
a21 = det['cy2'].values;  a22 = det['cy1'].values
detM = a11*a22 - a12*a21
dxc = (a22*dxi  - a12*deta) / detM
dyc = (a11*deta - a21*dxi)  / detM

det['dx_to_23'] = dxc * det['xs'].values   # pixels from chip centre
det['dy_to_23'] = dyc * det['ys'].values
det['r_to_23']  = np.sqrt(det['dx_to_23']**2 + det['dy_to_23']**2)

# Per-CCD median geometry (the calibration constants)
ext_dx_med = det.groupby('ext')['dx_to_23'].median()
ext_dy_med = det.groupby('ext')['dy_to_23'].median()
ext_r_med  = det.groupby('ext')['r_to_23'].median()

# Residual scatter (per-image deviation from the calibrated offset)
det['dx_resid'] = det['dx_to_23'] - det['ext'].map(ext_dx_med)
det['dy_resid'] = det['dy_to_23'] - det['ext'].map(ext_dy_med)
det['dr_resid'] = det['r_to_23']  - det['ext'].map(ext_r_med)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ANALYSIS 2: pointing centre (xi=0, eta=0) projected into pixel space
#
# Solve: [cx2, cx1; cy2, cy1] [δxc; δyc] = [0 - xi_cen; 0 - eta_cen]
# dx_pt = δxc × xs  (pixels from chip centre x0_ref)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Using reference-pixel-corrected xi_cen rather than cx0 to avoid centroid noise
b1 = -det['xi_cen'].values
b2 = -det['eta_cen'].values
xc_p = (a22*b1 - a12*b2) / detM
yc_p = (a11*b2 - a21*b1) / detM
det['dx_pt'] = xc_p * det['xs'].values   # pixels from chip centre
det['dy_pt'] = yc_p * det['ys'].values
det['r_pt']  = np.sqrt(det['dx_pt']**2 + det['dy_pt']**2)

ext_dx_pt_med = det.groupby('ext')['dx_pt'].median()
ext_dy_pt_med = det.groupby('ext')['dy_pt'].median()
ext_dx_pt_std = det.groupby('ext')['dx_pt'].std()
ext_dy_pt_std = det.groupby('ext')['dy_pt'].std()
det['dx_pt_resid'] = det['dx_pt'] - det['ext'].map(ext_dx_pt_med)
det['dy_pt_resid'] = det['dy_pt'] - det['ext'].map(ext_dy_pt_med)
det['dr_pt_resid'] = np.sqrt(det['dx_pt_resid']**2 + det['dy_pt_resid']**2)

# ── Print summary ─────────────────────────────────────────────────────────────
exts = sorted(det['ext'].unique())

print('\n━━━ Inter-CCD pixel-space geometry (median pointing from ext 23 centre) ━━━')
print(f'  {"ext":>3}  {"Δx(px)":>8}  {"Δy(px)":>8}  {"r(px)":>7}  '
      f'{"r(arcmin)":>9}  {"σΔx(px)":>8}  {"σΔy(px)":>8}')
hi200 = det[det['n_stars'] > 200]
for e in exts:
    s = hi200[hi200['ext']==e]
    print(f'  {e:3d}  {ext_dx_med[e]:+8.1f}  {ext_dy_med[e]:+8.1f}  '
          f'{ext_r_med[e]:7.0f}  '
          f'{ext_r_med[e]*0.187/60:9.2f}  '
          f'{s["dx_resid"].std():8.2f}  {s["dy_resid"].std():8.2f}')

print(f'\n  Overall residual σ (n>200, all CCDs):')
nm = hi200[hi200['ext'] != ext_mid]
print(f'    σ(Δx) = {nm["dx_resid"].std():.2f} px = {nm["dx_resid"].std()*0.187*1000:.0f} mas')
print(f'    σ(Δy) = {nm["dy_resid"].std():.2f} px = {nm["dy_resid"].std()*0.187*1000:.0f} mas')
print(f'    σ(Δr) = {nm["dr_resid"].std():.2f} px = {nm["dr_resid"].std()*0.187*1000:.0f} mas')

print('\n━━━ Pointing centre pixel-space stability ━━━')
print(f'  {"ext":>3}  {"Δx(px)":>8}  {"Δy(px)":>8}  {"σΔx(px)":>8}  {"σΔy(px)":>8}  inside?')
for e in exts:
    dx, dy = ext_dx_pt_med[e], ext_dy_pt_med[e]
    sdx    = ext_dx_pt_std[e]
    sdy    = ext_dy_pt_std[e]
    inside = abs(dx/ext_xs_ref[e]) < 1 and abs(dy/ext_ys_ref[e]) < 1
    print(f'  {e:3d}  {dx:+8.1f}  {dy:+8.1f}  {sdx:8.2f}  {sdy:8.2f}  '
          + ('YES ← pointing inside chip' if inside else ''))

# ── Colour palette ────────────────────────────────────────────────────────────
_palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
ext_col  = {e: _palette[i] for i, e in enumerate(exts)}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 1: Focal-plane layout
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('MegaCam focal-plane layout — CCD-centre (ξ,η) positions\n'
             '(median over 21,200 UNIONS images; reference-pixel-corrected WCS)',
             fontsize=12)

ax = axes[0]
for e in exts:
    ax.scatter(ext_xi_med[e]/60, ext_eta_med[e]/60,
               color=ext_col[e], s=80, zorder=3, edgecolors='k', lw=0.4)
    ax.annotate(str(e), (ext_xi_med[e]/60, ext_eta_med[e]/60),
                fontsize=6.5, ha='center', va='bottom')
ax.scatter(0, 0, marker='+', s=300, color='k', zorder=5, label='pointing (ξ=η=0)')
ax.set_xlabel('ξ (arcmin)'); ax.set_ylabel('η (arcmin)')
ax.set_title('CCD-centre positions in gnomonic projection')
ax.set_aspect('equal'); ax.legend(fontsize=9); ax.grid(True, lw=0.3, alpha=0.4)

ax = axes[1]
for e in exts:
    xc0  = ext_xi_med[e] / 60;  yc0  = ext_eta_med[e] / 60
    hw_x = ext_xs_ref[e] * 0.187 / 60
    hw_y = ext_ys_ref[e] * 0.187 / 60
    rect = plt.Rectangle((xc0-hw_x, yc0-hw_y), 2*hw_x, 2*hw_y,
                          facecolor=ext_col[e], edgecolor='k', lw=0.5, alpha=0.6)
    ax.add_patch(rect)
    ax.annotate(str(e), (xc0, yc0), fontsize=6, ha='center', va='center',
                fontweight='bold')
ax.scatter(0, 0, marker='+', s=300, color='k', zorder=5, label='pointing')
ax.scatter(ext_xi_med[ext_mid]/60, ext_eta_med[ext_mid]/60,
           marker='*', s=200, color='gold', zorder=6, edgecolors='k', lw=0.5,
           label=f'ext {ext_mid} (reference CCD)')
ax.set_xlim(-38, 38); ax.set_ylim(-32, 32)
ax.set_xlabel('ξ (arcmin)'); ax.set_ylabel('η (arcmin)')
ax.set_title('CCD footprints  (xs,ys × 0.187″/px)')
ax.set_aspect('equal'); ax.grid(True, lw=0.3, alpha=0.4); ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_geo_layout.png', dpi=150, bbox_inches='tight')
plt.close()
print('\nSaved: fp_geo_layout.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 2: Inter-CCD pixel-space geometry and stability
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig = plt.figure(figsize=(17, 10))
fig.suptitle(f'Pixel-space position of ext {ext_mid} centre on every CCD\n'
             f'(Δx,Δy from chip physical centre; should be constant for rigid camera)',
             fontsize=12)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# Top-left: focal-plane map with arrows showing where ext23 centre maps on each CCD
ax = fig.add_subplot(gs[0, 0])
for e in exts:
    xc0 = ext_xi_med[e]/60;   yc0  = ext_eta_med[e]/60
    # Arrow from chip centre to the pixel where ext23 maps
    dx_as = ext_dx_med[e] * 0.187 / 60   # arcsec → arcmin
    dy_as = ext_dy_med[e] * 0.187 / 60
    if abs(dx_as) < 40 and abs(dy_as) < 40:   # stay on plot
        ax.annotate('', xy=(xc0+dx_as, yc0+dy_as), xytext=(xc0, yc0),
                    arrowprops=dict(arrowstyle='->', color=ext_col[e], lw=1.0))
    ax.scatter(xc0, yc0, color=ext_col[e], s=30, zorder=3, edgecolors='k', lw=0.3)
ax.scatter(ext_xi_med[ext_mid]/60, ext_eta_med[ext_mid]/60,
           marker='*', s=200, color='gold', zorder=6, edgecolors='k', lw=0.5)
ax.set_xlabel('ξ (arcmin)'); ax.set_ylabel('η (arcmin)')
ax.set_title(f'Arrows: chip centre → pixel where ext {ext_mid} centre maps\n'
             '(arrowhead = fixed focal-plane offset)')
ax.set_aspect('equal'); ax.grid(True, lw=0.3, alpha=0.4)
ax.set_xlim(-38, 38); ax.set_ylim(-32, 32)

# Top-centre: Δx vs n_stars
ax = fig.add_subplot(gs[0, 1])
for e in exts:
    s = det[det['ext']==e]
    ax.scatter(s['n_stars'], s['dx_to_23'], s=0.5, alpha=0.12,
               color=ext_col[e], rasterized=True)
# median per ext as horizontal lines
for e in exts:
    ax.axhline(ext_dx_med[e], color=ext_col[e], lw=0.5, alpha=0.6)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel(f'Δx to ext {ext_mid} centre (pixels from chip centre)')
ax.set_title(f'x-pixel offset to ext {ext_mid} centre\n(horizontal lines = calibrated median)')

# Top-right: Δy vs n_stars
ax = fig.add_subplot(gs[0, 2])
for e in exts:
    s = det[det['ext']==e]
    ax.scatter(s['n_stars'], s['dy_to_23'], s=0.5, alpha=0.12,
               color=ext_col[e], rasterized=True)
for e in exts:
    ax.axhline(ext_dy_med[e], color=ext_col[e], lw=0.5, alpha=0.6)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel(f'Δy to ext {ext_mid} centre (pixels)')
ax.set_title(f'y-pixel offset to ext {ext_mid} centre')

# Bottom-left: Δx residual vs n_stars
ax = fig.add_subplot(gs[1, 0])
yv = det['dx_resid'].values * 0.187 * 1000;  nv = det['n_stars'].values
for e in exts:
    mask = det['ext'].values == e
    ax.scatter(nv[mask], yv[mask], s=0.5, alpha=0.12, color=ext_col[e], rasterized=True)
bins = np.geomspace(nv[nv>0].min(), nv.max(), 25)
bc   = np.sqrt(bins[:-1]*bins[1:])
bv   = [yv[(nv>=lo)&(nv<hi)].std() for lo,hi in zip(bins[:-1],bins[1:])]
ax.plot(bc, bv, 'k-o', ms=3.5, lw=1.5, label='σ per bin', zorder=5)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Δx residual (mas)  [after per-CCD bias removal]')
ax.set_title('Δx stability: scatter from atmospheric effects + WCS noise')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.legend(fontsize=8)

# Bottom-centre: Δy residual vs n_stars
ax = fig.add_subplot(gs[1, 1])
yv2 = det['dy_resid'].values * 0.187 * 1000
for e in exts:
    mask = det['ext'].values == e
    ax.scatter(nv[mask], yv2[mask], s=0.5, alpha=0.12, color=ext_col[e], rasterized=True)
bv2 = [yv2[(nv>=lo)&(nv<hi)].std() for lo,hi in zip(bins[:-1],bins[1:])]
ax.plot(bc, bv2, 'k-o', ms=3.5, lw=1.5, label='σ per bin', zorder=5)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Δy residual (mas)')
ax.set_title('Δy stability')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.legend(fontsize=8)

# Bottom-right: (Δx_resid, Δy_resid) 2D for high-n
ax = fig.add_subplot(gs[1, 2])
hi_mask = det['n_stars'] > 500
for e in exts:
    s = det[hi_mask & (det['ext']==e)]
    ax.scatter(s['dx_resid']*0.187*1000, s['dy_resid']*0.187*1000,
               s=1, alpha=0.15, color=ext_col[e], rasterized=True)
ax.set_xlabel('Δx residual (mas)'); ax.set_ylabel('Δy residual (mas)')
ax.set_title('2D residuals (n>500)  — should cluster at (0,0)\n'
             'spread ≈ atmospheric DCR + flexure floor')
ax.set_aspect('equal')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.axvline(0, color='k', lw=0.5, ls='--')
qv = det.loc[hi_mask, ['dx_resid','dy_resid']].abs().values.max() * 0.187 * 1000
q99 = np.nanpercentile(np.hypot(det.loc[hi_mask,'dx_resid'],
                                det.loc[hi_mask,'dy_resid']) * 0.187 * 1000, 99)
ax.set_xlim(-q99, q99); ax.set_ylim(-q99, q99)

plt.savefig(OUT_DIR / 'fp_geo_inter_ccd.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_geo_inter_ccd.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 3: Pointing centre pixel-space stability
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig = plt.figure(figsize=(17, 10))
fig.suptitle('Pointing centre (RA0,Dec0) projected into pixel space on each CCD\n'
             'Δ(x,y) from chip physical centre  —  constant for rigid camera',
             fontsize=12)
gs2 = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# Top-left: focal-plane map — colour by pointing-offset magnitude
ax = fig.add_subplot(gs2[0, 0])
for e in exts:
    xc0 = ext_xi_med[e]/60;  yc0 = ext_eta_med[e]/60
    dx_as = ext_dx_pt_med[e] * 0.187 / 60
    dy_as = ext_dy_pt_med[e] * 0.187 / 60
    ax.scatter(xc0, yc0, color=ext_col[e], s=60, zorder=3, edgecolors='k', lw=0.3)
    ax.annotate(str(e), (xc0, yc0), fontsize=6, ha='center', va='bottom')
    # Mark where pointing lands on this CCD (in sky coords ≈ chip-centre + offset in sky)
    # pointing is always at (xi=0, eta=0) so just mark (0,0)
ax.scatter(0, 0, marker='+', s=300, color='k', zorder=5, label='pointing (0,0)')
ax.set_xlabel('ξ (arcmin)'); ax.set_ylabel('η (arcmin)')
ax.set_title('CCD layout — pointing at (0,0)')
ax.set_aspect('equal'); ax.legend(fontsize=9); ax.grid(True, lw=0.3, alpha=0.4)
ax.set_xlim(-38, 38); ax.set_ylim(-32, 32)

# Top-centre: Δx from chip centre vs n_stars for all CCDs
ax = fig.add_subplot(gs2[0, 1])
for e in exts:
    s = det[det['ext']==e]
    ax.scatter(s['n_stars'], s['dx_pt'] / ext_xs_ref[e], s=0.5, alpha=0.12,
               color=ext_col[e], rasterized=True)
for e in exts:
    ax.axhline(ext_dx_pt_med[e]/ext_xs_ref[e], color=ext_col[e], lw=0.5, alpha=0.6)
ax.axhline(1,  color='r', lw=0.7, ls=':', label='chip edge')
ax.axhline(-1, color='r', lw=0.7, ls=':')
ax.axhline(0,  color='k', lw=0.5, ls='--', label='chip centre')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Pointing Δx / chip half-width')
ax.set_title('Pointing x-offset (normalised)\n±1 = chip edge')
ax.legend(fontsize=8)

# Top-right: Δy from chip centre vs n_stars
ax = fig.add_subplot(gs2[0, 2])
for e in exts:
    s = det[det['ext']==e]
    ax.scatter(s['n_stars'], s['dy_pt'] / ext_ys_ref[e], s=0.5, alpha=0.12,
               color=ext_col[e], rasterized=True)
for e in exts:
    ax.axhline(ext_dy_pt_med[e]/ext_ys_ref[e], color=ext_col[e], lw=0.5, alpha=0.6)
ax.axhline(1,  color='r', lw=0.7, ls=':'); ax.axhline(-1, color='r', lw=0.7, ls=':')
ax.axhline(0,  color='k', lw=0.5, ls='--')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Pointing Δy / chip half-height')
ax.set_title('Pointing y-offset (normalised)')

# Bottom-left: Δx_resid vs n_stars
ax = fig.add_subplot(gs2[1, 0])
yv = det['dx_pt_resid'].values * 0.187 * 1000;  nv = det['n_stars'].values
for e in exts:
    mask = det['ext'].values == e
    ax.scatter(nv[mask], yv[mask], s=0.5, alpha=0.12, color=ext_col[e], rasterized=True)
bins = np.geomspace(nv[nv>0].min(), nv.max(), 25)
bc   = np.sqrt(bins[:-1]*bins[1:])
bv   = [yv[(nv>=lo)&(nv<hi)].std() for lo,hi in zip(bins[:-1],bins[1:])]
ax.plot(bc, bv, 'k-o', ms=3.5, lw=1.5, label='σ per bin', zorder=5)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Pointing Δx residual (mas)')
ax.set_title('Pointing x-stability (per-CCD bias removed)')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.legend(fontsize=8)

# Bottom-centre: Δy_resid vs n_stars
ax = fig.add_subplot(gs2[1, 1])
yv2 = det['dy_pt_resid'].values * 0.187 * 1000
for e in exts:
    mask = det['ext'].values == e
    ax.scatter(nv[mask], yv2[mask], s=0.5, alpha=0.12, color=ext_col[e], rasterized=True)
bv2 = [yv2[(nv>=lo)&(nv<hi)].std() for lo,hi in zip(bins[:-1],bins[1:])]
ax.plot(bc, bv2, 'k-o', ms=3.5, lw=1.5, label='σ per bin', zorder=5)
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Pointing Δy residual (mas)')
ax.set_title('Pointing y-stability (per-CCD bias removed)')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.legend(fontsize=8)

# Bottom-right: (dx_resid, dy_resid) 2D — pointing uncertainty
ax = fig.add_subplot(gs2[1, 2])
hi_mask = det['n_stars'] > 500
for e in exts:
    s = det[hi_mask & (det['ext']==e)]
    ax.scatter(s['dx_pt_resid']*0.187*1000, s['dy_pt_resid']*0.187*1000,
               s=1, alpha=0.15, color=ext_col[e], rasterized=True)
ax.set_xlabel('Δx pointing residual (mas)'); ax.set_ylabel('Δy pointing residual (mas)')
ax.set_title('2D pointing residuals (n>500)')
ax.set_aspect('equal')
ax.axhline(0, color='k', lw=0.5, ls='--'); ax.axvline(0, color='k', lw=0.5, ls='--')
qp = np.nanpercentile(np.hypot(det.loc[hi_mask,'dx_pt_resid'],
                               det.loc[hi_mask,'dy_pt_resid']) * 0.187 * 1000, 99)
ax.set_xlim(-qp, qp); ax.set_ylim(-qp, qp)

plt.savefig(OUT_DIR / 'fp_geo_pointing.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_geo_pointing.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 4: Per-CCD residual bar chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Per-CCD inter-CCD geometry scatter (n>200 stars, bias removed)', fontsize=12)

ax = axes[0]
ext_dx_rms = hi200.groupby('ext')['dx_resid'].std() * 0.187 * 1000
ext_dy_rms = hi200.groupby('ext')['dy_resid'].std() * 0.187 * 1000
w = 0.4
ax.bar(np.array(exts) - w/2, [ext_dx_rms[e] for e in exts], w,
       color=[ext_col[e] for e in exts], alpha=0.9, label='σ(Δx)')
ax.bar(np.array(exts) + w/2, [ext_dy_rms[e] for e in exts], w,
       color=[ext_col[e] for e in exts], alpha=0.4, label='σ(Δy)', hatch='//')
ax.axhline(ext_dx_rms.median(), color='k', lw=1.2, ls='--',
           label=f'σ(Δx) median = {ext_dx_rms.median():.0f} mas')
ax.set_xlabel('ext'); ax.set_ylabel('Residual scatter (mas)')
ax.set_title('Per-CCD stability of ext23→CCD pixel offset')
ax.legend(fontsize=8)

ax = axes[1]
ext_dr_rms = hi200.groupby('ext')['dx_pt_resid'].std() * 0.187 * 1000
ax2_dy_rms = hi200.groupby('ext')['dy_pt_resid'].std() * 0.187 * 1000
ax.bar(np.array(exts) - w/2, [ext_dr_rms[e] for e in exts], w,
       color=[ext_col[e] for e in exts], alpha=0.9, label='σ(Δx pointing)')
ax.bar(np.array(exts) + w/2, [ax2_dy_rms[e] for e in exts], w,
       color=[ext_col[e] for e in exts], alpha=0.4, label='σ(Δy pointing)', hatch='//')
ax.axhline(ext_dr_rms.median(), color='k', lw=1.2, ls='--',
           label=f'σ(Δx pt) median = {ext_dr_rms.median():.0f} mas')
ax.set_xlabel('ext'); ax.set_ylabel('Pointing residual scatter (mas)')
ax.set_title('Per-CCD stability of pointing pixel offset')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_geo_stability_bars.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_geo_stability_bars.png')
