"""
Focal-plane stability analysis — MegaCam / UNIONS (21,200 images).

For each CCD and each image we have cubic polynomial coefficients (cx0..cx9,
cy0..cy9), plus plate scale, rotation (from Jacobian), and fit RMS.

Plots requested:
  1. Each parameter vs n_stars, coloured by ext, log x-axis
     - Plate scale (absolute value)
     - Rotation, Δoffset (relative to the central CCD in that image)
     - Higher-order / skew polynomial terms (absolute, range of values)
     - Fit RMS (rms_xi_uas, rms_eta_uas) for outlier flagging
  2. Per-CCD median layout for the fixed-geometry context
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
BASE    = work_root('CFHT', 'UNIONS')   # detector table (cfht_unions_build_catalog.py) + figures
DET_CSV = BASE / 'cfht_unions_detectors.csv'
OUT_DIR = BASE

# ── Load ──────────────────────────────────────────────────────────────────────
print('Loading detectors table …')
det = pd.read_csv(DET_CSV)
n_img = det['expnum'].nunique()
print(f'  {len(det):,} rows  {n_img:,} images  {det["ext"].nunique()} CCDs')

CX = [f'cx{k}' for k in range(10)]
CY = [f'cy{k}' for k in range(10)]

# ── Rotation population assignment ─────────────────────────────────────────────
ext_rot_med = det.groupby('ext')['rotation_deg'].median()
det['is_flip']   = det['ext'].map(lambda e: abs(ext_rot_med[e]) > 90)
det['flip_sign'] = det['ext'].map(lambda e: np.sign(ext_rot_med[e]))

# Standardise atan2 aliases: anomalous images have rotation with wrong sign
# For flip_sign=-1 (near -180°): anomalous images show +179.5° → subtract 360°
# For flip_sign=+1 (near +180°): anomalous images show -179.5° → add 360°
# Correct: rot_adj = rotation - 360 × sign(rotation)  for anomalous images
det['rot_adj'] = det['rotation_deg'].copy()
alias_mask = det['is_flip'] & (np.sign(det['rotation_deg']) != det['flip_sign'])
det.loc[alias_mask, 'rot_adj'] = (det.loc[alias_mask, 'rotation_deg']
                                   - 360.0 * np.sign(det.loc[alias_mask, 'rotation_deg']))
print(f'  atan2 aliases corrected: {alias_mask.sum():,} rows ({alias_mask.mean()*100:.2f}%)')

# ── Per-image PA estimate (from non-flip CCDs) ────────────────────────────────
img_pa = (det.loc[~det['is_flip']]
            .groupby('expnum')['rot_adj']
            .median()
            .rename('pa_deg'))
det = det.join(img_pa, on='expnum')

# Relative rotation of each CCD = rotation − expected(PA)
# Non-flip: expected = PA
# Flip:     expected = PA + 180 × flip_sign
det['rot_rel_deg'] = np.where(
    det['is_flip'],
    det['rot_adj'] - det['pa_deg'] - 180.0 * det['flip_sign'],
    det['rot_adj'] - det['pa_deg']
)
det['rot_rel_as'] = det['rot_rel_deg'] * 3600

# ── Find central CCD (smallest focal-plane radius) ────────────────────────────
ext_cx0_med = det.groupby('ext')['cx0'].median()
ext_cy0_med = det.groupby('ext')['cy0'].median()
fp_r = np.sqrt(ext_cx0_med**2 + ext_cy0_med**2)
ext_mid = int(fp_r.idxmin())
print(f'\nCentral CCD (closest to focal-plane origin): ext {ext_mid}')
print(f'  cx0={ext_cx0_med[ext_mid]:.1f} arcsec, cy0={ext_cy0_med[ext_mid]:.1f} arcsec')

# ── Relative offset (per image: CCD offset MINUS central CCD offset) ──────────
# cx0_mid, cy0_mid per image (central CCD values)
mid_cx0 = det.loc[det['ext'] == ext_mid, ['expnum','cx0','cy0']].rename(
    columns={'cx0':'cx0_mid','cy0':'cy0_mid'})
det = det.merge(mid_cx0, on='expnum', how='left')
det['dxi']  = (det['cx0'] - det['cx0_mid']) * 1000   # mas
det['deta'] = (det['cy0'] - det['cy0_mid']) * 1000

# Per-CCD fixed bias (the expected focal-plane offset from the central CCD)
ext_dxi_med  = det.groupby('ext')['dxi'].median()
ext_deta_med = det.groupby('ext')['deta'].median()
det['dxi_resid']  = det['dxi']  - det['ext'].map(ext_dxi_med)
det['deta_resid'] = det['deta'] - det['ext'].map(ext_deta_med)

# ── Relative plate scale ───────────────────────────────────────────────────────
img_scale_med = det.groupby('expnum')['plate_scale_mas_px'].median()
det['scale_rel'] = det['plate_scale_mas_px'] - det['expnum'].map(img_scale_med)

# ── Colourmap by ext ───────────────────────────────────────────────────────────
exts    = sorted(det['ext'].unique())
# 40 distinct colours: tab20 (20 colours) + tab20b (20 colours)
_palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
ext_col  = {e: _palette[i] for i, e in enumerate(exts)}

def scatter_by_ext(ax, col, subset=None, y_transform=None, **scatter_kw):
    """Scatter of col vs n_stars, one colour per ext."""
    df = det if subset is None else det[subset]
    for e in exts:
        sub = df[df['ext'] == e]
        y = sub[col] if y_transform is None else y_transform(sub[col])
        ax.scatter(sub['n_stars'], y, s=0.5, alpha=0.15,
                   color=ext_col[e], rasterized=True, **scatter_kw)

def add_running_rms(ax, col, subset=None, y_transform=None):
    """Running RMS in n_stars bins."""
    df = det if subset is None else det[subset]
    y_col = df[col] if y_transform is None else y_transform(df[col])
    n_col = df['n_stars']
    bins  = np.geomspace(n_col.min()+1, n_col.max(), 25)
    bc, bv = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (n_col >= lo) & (n_col < hi)
        if mask.sum() > 100:
            bc.append(np.sqrt(lo*hi))
            bv.append(y_col[mask].std())
    ax.plot(bc, bv, 'k-o', ms=4, lw=1.5, label='RMS per bin', zorder=5)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 1: Plate scale and fit RMS vs n_stars
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Plate scale and fit RMS vs n_stars  (coloured by ext)', fontsize=12)

ax = axes[0]
scatter_by_ext(ax, 'plate_scale_mas_px')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Plate scale (mas/px)')
ax.set_title('Plate scale (absolute)')

ax = axes[1]
scatter_by_ext(ax, 'scale_rel')
add_running_rms(ax, 'scale_rel')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Plate scale − per-image mean (mas/px)')
ax.set_title('Relative plate scale (per-image mean removed)')
ax.legend(fontsize=8)

ax = axes[2]
for e in exts:
    sub = det[det['ext']==e]
    ax.scatter(sub['n_stars'], sub['rms_xi_uas'],  s=0.5, alpha=0.15,
               color=ext_col[e], marker='o', rasterized=True)
    ax.scatter(sub['n_stars'], sub['rms_eta_uas'], s=0.5, alpha=0.15,
               color=ext_col[e], marker='^', rasterized=True)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Fit RMS (µas)')
ax.set_title('Within-CCD cubic fit RMS\n(circle=ξ, triangle=η; use to flag bad fits)')
ax.axhline(50,  color='k', lw=0.5, ls='--'); ax.text(20, 52, '50 µas', fontsize=8)
ax.axhline(100, color='k', lw=0.5, ls='--'); ax.text(20, 103,'100 µas', fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_scale_rms_vs_n.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_scale_rms_vs_n.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 2: Rotation and offset vs n_stars (relative to central CCD)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f'Rotation and offset relative to ext {ext_mid} (central CCD)  '
             'coloured by ext', fontsize=12)

ax = axes[0]
scatter_by_ext(ax, 'rot_rel_as')
add_running_rms(ax, 'rot_rel_as')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('Relative rotation (arcsec)')
ax.set_title(f'Rotation relative to per-image mean PA\n(fold-corrected for ±180° CCDs)')
ax.legend(fontsize=8)

ax = axes[1]
scatter_by_ext(ax, 'dxi_resid')
add_running_rms(ax, 'dxi_resid')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel(f'Δξ residual vs ext {ext_mid} (mas)')
ax.set_title(f'ξ offset residual (cx0_CCD − cx0_ext{ext_mid})\nminus per-CCD median')
ax.legend(fontsize=8)

ax = axes[2]
scatter_by_ext(ax, 'deta_resid')
add_running_rms(ax, 'deta_resid')
ax.set_xscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel(f'Δη residual vs ext {ext_mid} (mas)')
ax.set_title(f'η offset residual (cy0_CCD − cy0_ext{ext_mid})\nminus per-CCD median')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_rot_offset_vs_n.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_rot_offset_vs_n.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 3: Higher-order / skew polynomial coefficients vs n_stars
# Normalised by xs/ys to give physical units (arcsec per arcsec = dimensionless)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# The interesting non-trivial terms (excluding const/linear):
# cx[3]=y², cx[4]=xy, cx[5]=x²  (quadratic)
# cx[6]=y³, cx[7]=xy², cx[8]=x²y, cx[9]=x³  (cubic)
# cy same
# Normalise by xs^i * ys^j to get the physical amplitude (arcsec of sky distortion
# over the CCD half-width — independent of normalisation choice)

det['xs2'] = det['xs']**2;  det['xs3'] = det['xs']**3
det['ys2'] = det['ys']**2;  det['ys3'] = det['ys']**3

# Quadratic xi terms (in arcsec)
det['cx3_phys'] = det['cx3'] / det['ys2']   # y² coefficient, unit: arcsec/py²
det['cx5_phys'] = det['cx5'] / det['xs2']   # x² coefficient

# Cubic xi terms
det['cx6_phys'] = det['cx6'] / det['ys3']
det['cx9_phys'] = det['cx9'] / det['xs3']

# Skew terms (cross-terms)
det['cx4_phys'] = det['cx4'] / (det['xs']*det['ys'])  # xy
det['cx7_phys'] = det['cx7'] / (det['xs']*det['ys2'])  # xy²
det['cx8_phys'] = det['cx8'] / (det['xs2']*det['ys'])  # x²y

# cy equivalents
det['cy3_phys'] = det['cy3'] / det['ys2']
det['cy5_phys'] = det['cy5'] / det['xs2']
det['cy4_phys'] = det['cy4'] / (det['xs']*det['ys'])

higher_terms = [
    ('cx5_phys', 'cx5/xs² (ξ curvature in x)',      'steelblue'),
    ('cx3_phys', 'cx3/ys² (ξ curvature in y)',       'tomato'),
    ('cx4_phys', 'cx4/(xs·ys) (ξ skew xy)',          'mediumseagreen'),
    ('cx9_phys', 'cx9/xs³ (ξ cubic x)',              'mediumpurple'),
    ('cy5_phys', 'cy5/xs² (η curvature in x)',       'darkorange'),
    ('cy3_phys', 'cy3/ys² (η curvature in y)',       'crimson'),
    ('cy4_phys', 'cy4/(xs·ys) (η skew xy)',          'teal'),
]

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
axes = axes.ravel()
fig.suptitle('Higher-order polynomial terms vs n_stars  (coloured by ext)', fontsize=12)

for ax, (col, lbl, color) in zip(axes, higher_terms):
    for e in exts:
        sub = det[det['ext']==e]
        ax.scatter(sub['n_stars'], sub[col]*1e6, s=0.5, alpha=0.15,
                   color=ext_col[e], rasterized=True)
    # running median (not std) to show the central value
    y_col = det[col]*1e6;  n_col = det['n_stars']
    bins  = np.geomspace(n_col.min()+1, n_col.max(), 20)
    bc, bv = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (n_col >= lo) & (n_col < hi)
        if mask.sum() > 100:
            bc.append(np.sqrt(lo*hi)); bv.append(y_col[mask].median())
    ax.plot(bc, bv, 'k-o', ms=3, lw=1.2)
    ax.set_xscale('log')
    ax.set_xlabel('n_stars'); ax.set_ylabel('Coefficient (µas/px_norm²)')
    ax.set_title(lbl, fontsize=9)
    ax.axhline(0, color='k', lw=0.5, ls='--')

# Last panel: fit RMS vs n (log-log)
ax = axes[len(higher_terms)]
for e in exts:
    sub = det[det['ext']==e]
    ax.scatter(sub['n_stars'], sub['rms_xi_uas'], s=0.5, alpha=0.15,
               color=ext_col[e], rasterized=True)
add_running_rms(ax, 'rms_xi_uas')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('n_stars'); ax.set_ylabel('rms_xi (µas)')
ax.set_title('Fit RMS (ξ) — outlier flagging')
ax.legend(fontsize=8)

for ax in axes[len(higher_terms)+1:]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_poly_terms_vs_n.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_poly_terms_vs_n.png')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Figure 4: Focal plane layout + per-CCD summary
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Focal-plane geometry from 21,200 UNIONS images', fontsize=12)

ext_stats = det.groupby('ext').agg(
    cx0_med  = ('cx0',              'median'),
    cy0_med  = ('cy0',              'median'),
    scale    = ('plate_scale_mas_px','median'),
    scale_rms= ('scale_rel',        'std'),
    rot_rms  = ('rot_rel_as',       'std'),
    n_med    = ('n_stars',          'median'),
).reset_index()
ext_stats['is_flip'] = ext_stats['ext'].map(lambda e: abs(ext_rot_med[e]) > 90)

ax = axes[0]
sc = ax.scatter(ext_stats['cx0_med']/60, ext_stats['cy0_med']/60,
                c=ext_stats['scale'], cmap='RdBu_r',
                s=100, vmin=183, vmax=188, zorder=3)
plt.colorbar(sc, ax=ax, label='Plate scale (mas/px)')
for _, r in ext_stats.iterrows():
    ax.annotate(str(int(r['ext'])),
                (r['cx0_med']/60, r['cy0_med']/60),
                fontsize=6.5, ha='center', va='bottom')
ax.set_xlabel('cx0 (arcmin)'); ax.set_ylabel('cy0 (arcmin)')
ax.set_title('Focal-plane layout\n(colour = plate scale)'); ax.set_aspect('equal')

ax = axes[1]
ax.bar(ext_stats['ext'], ext_stats['scale_rms'],
       color=['tomato' if f else 'steelblue' for f in ext_stats['is_flip']], alpha=0.8)
ax.axhline(ext_stats['scale_rms'].median(), color='k', lw=1, ls='--',
           label=f'median={ext_stats["scale_rms"].median():.4f} mas/px')
ax.set_xlabel('ext'); ax.set_ylabel('σ(plate scale vs mean) (mas/px)')
ax.set_title('Per-CCD scale scatter'); ax.legend(fontsize=9)

ax = axes[2]
ax.bar(ext_stats['ext'], ext_stats['rot_rms'],
       color=['tomato' if f else 'steelblue' for f in ext_stats['is_flip']], alpha=0.8)
ax.axhline(ext_stats.loc[~ext_stats['is_flip'],'rot_rms'].median(),
           color='steelblue', lw=1, ls='--',
           label=f'non-flip median={ext_stats.loc[~ext_stats["is_flip"],"rot_rms"].median():.1f} arcsec')
ax.set_xlabel('ext'); ax.set_ylabel('σ(relative rotation) (arcsec)')
ax.set_title('Per-CCD rotation scatter'); ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fp_layout_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: fp_layout_summary.png')

# ── Numerical summary ─────────────────────────────────────────────────────────
nonflip = ext_stats.loc[~ext_stats['is_flip']]
arm_px = 1024; arm_as = arm_px * 0.187

print(f'\n━━━ Stability summary ━━━')
print(f'  Plate scale (all images):          {det["plate_scale_mas_px"].mean():.2f} ± {det["plate_scale_mas_px"].std():.3f} mas/px')
print(f'  Per-CCD fixed scale bias range:    {ext_stats["scale"].min():.2f} to {ext_stats["scale"].max():.2f} mas/px')
print(f'  Relative scale RMS (non-flip):     {nonflip["scale_rms"].median():.4f} mas/px  '
      f'= {nonflip["scale_rms"].median()/185.6*1e6:.0f} ppm')
print(f'\n  Relative rotation RMS (non-flip):  {nonflip["rot_rms"].median():.1f} arcsec  '
      f'→ {nonflip["rot_rms"].median()/3600*np.pi/180*arm_as*1000:.1f} mas at CCD edge')
print(f'\n  Central CCD: ext {ext_mid}')
print(f'  Offset scatter Δξ (per-CCD residual) — still dominated by centroid noise')
print(f'    see fp_rot_offset_vs_n.png for the n_stars dependence')
