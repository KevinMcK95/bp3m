"""
Comprehensive analysis comparing CFHT cross-match vs BP3M alignment.

Compares transformation parameters (A, B, C, D, scale, rotation, skew, offsets)
and residuals across all 21200 exposures × 40 detectors.

Output: analysis_results.csv, diagnostic figures
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
XMATCH_ROOT  = work_root('CFHT', 'UNIONS') / 'Gaia_xmatch'
RESULTS_ROOT = work_root('CFHT', 'UNIONS') / 'bp3m_results'
ANALYSIS_DIR = work_root('CFHT', 'UNIONS') / 'analysis'
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading all transformation data...")
rows = []
n_success = 0
n_fail = 0

for res_dir in sorted(RESULTS_ROOT.iterdir()):
    if not res_dir.is_dir() or not res_dir.name.startswith('cfht_'):
        continue
    try:
        expnum = int(res_dir.name.replace('cfht_', ''))
    except ValueError:
        continue

    # Load BP3M transformations
    bp3m_trans_path = res_dir / 'all_transformations.csv'
    if not bp3m_trans_path.exists():
        n_fail += 1
        continue

    try:
        bp3m_trans = pd.read_csv(bp3m_trans_path)
    except:
        n_fail += 1
        continue

    # Load cross-match transformations
    xm_trans_path = XMATCH_ROOT / f'cfht_{expnum}' / 'xmatch' / 'all_transformations.csv'
    if not xm_trans_path.exists():
        n_fail += 1
        continue

    try:
        xm_raw = pd.read_csv(xm_trans_path)
        # Pivot xmatch format: (ext, parameter, value) → wide format
        # Filter out 'ext' parameter (it's redundant with the index)
        xm_raw = xm_raw[xm_raw['parameter'] != 'ext']
        xm_wide = xm_raw.pivot_table(index='ext', columns='parameter', values='value', aggfunc='first')
        xm_wide = xm_wide.reset_index()
        xm_wide.columns.name = None
        xm_wide['ext'] = xm_wide['ext'].astype(int)
    except Exception as e:
        n_fail += 1
        continue

    # Merge on detector
    for _, bp3m_row in bp3m_trans.iterrows():
        ext = int(bp3m_row['ext'])
        xm_matches = xm_wide[xm_wide['ext'] == ext]
        if len(xm_matches) == 0:
            continue
        xm_row = xm_matches.iloc[0]

        # Extract parameters
        A_bp3m, B_bp3m = float(bp3m_row['A']), float(bp3m_row['B'])
        C_bp3m, D_bp3m = float(bp3m_row['C']), float(bp3m_row['D'])
        dx_bp3m, dy_bp3m = float(bp3m_row['dx']), float(bp3m_row['dy'])

        try:
            A_xm, B_xm = float(xm_row['A']), float(xm_row['B'])
            C_xm, D_xm = float(xm_row['C']), float(xm_row['D'])
            dx_xm, dy_xm = float(xm_row['dx']), float(xm_row['dy'])
        except:
            continue

        # Compute derived parameters
        scale_bp3m = np.sqrt(A_bp3m**2 + B_bp3m**2)
        scale_xm = np.sqrt(A_xm**2 + B_xm**2)

        rot_bp3m = np.degrees(np.arctan2(B_bp3m, A_bp3m))
        rot_xm = np.degrees(np.arctan2(B_xm, A_xm))

        # Skew: on-diagonal vs off-diagonal
        skew_on_bp3m = (A_bp3m - D_bp3m) / 2
        skew_off_bp3m = (B_bp3m + C_bp3m) / 2
        skew_on_xm = (A_xm - D_xm) / 2
        skew_off_xm = (B_xm + C_xm) / 2

        rows.append(dict(
            expnum=expnum,
            ext=ext,
            # Transformation matrix params
            dA=A_bp3m - A_xm,
            dB=B_bp3m - B_xm,
            dC=C_bp3m - C_xm,
            dD=D_bp3m - D_xm,
            # Offsets (mas)
            ddx_mas=dx_bp3m - dx_xm,
            ddy_mas=dy_bp3m - dy_xm,
            # Scale (ppm)
            scale_xm=scale_xm,
            scale_bp3m=scale_bp3m,
            dscale_ppm=(scale_bp3m - scale_xm) * 1e6,
            # Rotation (mas)
            rot_xm_deg=rot_xm,
            rot_bp3m_deg=rot_bp3m,
            drot_mas=(rot_bp3m - rot_xm) * 3.6e6,
            # Skew (mas)
            skew_on_xm_pix=skew_on_xm,
            skew_off_xm_pix=skew_off_xm,
            skew_on_bp3m_pix=skew_on_bp3m,
            skew_off_bp3m_pix=skew_off_bp3m,
            dskew_on_mas=skew_on_bp3m - skew_on_xm,
            dskew_off_mas=skew_off_bp3m - skew_off_xm,
        ))
        n_success += 1

print(f"[{datetime.now().strftime('%H:%M:%S')}] Processed {n_success} detectors ({n_fail} failed)")

df = pd.DataFrame(rows)
df.to_csv(ANALYSIS_DIR / 'alignment_comparison.csv', index=False)

# ── Summary statistics ───────────────────────────────────────────────────────
print("\n=== BP3M alignment change: cross-match → BP3M ===")
print(f"N detector-visits: {len(df)}\n")

for col, label, unit in [
    ('drot_mas',        'Δrotation',              'mas'),
    ('ddx_mas',         'Δdx (ξ offset)',         'mas'),
    ('ddy_mas',         'Δdy (η offset)',         'mas'),
    ('dscale_ppm',      'Δscale',                 'ppm'),
    ('dskew_on_mas',    'Δskew (on-diag)',        'mas'),
    ('dskew_off_mas',   'Δskew (off-diag)',       'mas'),
]:
    if col not in df.columns:
        continue
    v = df[col]
    p16, p50, p84 = np.percentile(v, [16, 50, 84])
    print(f"  {label:25s} [{unit:4s}]:  "
          f"med={p50:+9.3f}  rms={v.std():8.3f}  "
          f"[p16,p84]=[{p16:+9.3f}, {p84:+9.3f}]  "
          f"range=[{v.min():+9.3f}, {v.max():+9.3f}]")

# ── Residual distributions ───────────────────────────────────────────────────
print("\n=== Cross-match transformation distributions ===")
for col, label, unit in [
    ('scale_xm',        'Scale',                  '—'),
    ('rot_xm_deg',      'Rotation',               'deg'),
    ('skew_on_xm_pix',  'Skew (on-diag)',         'pix'),
    ('skew_off_xm_pix', 'Skew (off-diag)',        'pix'),
]:
    if col not in df.columns:
        continue
    v = df[col]
    p16, p50, p84 = np.percentile(v, [16, 50, 84])
    print(f"  {label:25s} [{unit:4s}]:  "
          f"med={p50:+9.3f}  rms={v.std():8.3f}  "
          f"[p16,p84]=[{p16:+9.3f}, {p84:+9.3f}]")

print("\n=== BP3M final transformation distributions ===")
for col, label, unit in [
    ('scale_bp3m',      'Scale',                  '—'),
    ('rot_bp3m_deg',    'Rotation',               'deg'),
    ('skew_on_bp3m_pix','Skew (on-diag)',         'pix'),
    ('skew_off_bp3m_pix','Skew (off-diag)',       'pix'),
]:
    if col not in df.columns:
        continue
    v = df[col]
    p16, p50, p84 = np.percentile(v, [16, 50, 84])
    print(f"  {label:25s} [{unit:4s}]:  "
          f"med={p50:+9.3f}  rms={v.std():8.3f}  "
          f"[p16,p84]=[{p16:+9.3f}, {p84:+9.3f}]")

# ── Figures ──────────────────────────────────────────────────────────────────
print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Creating figures...")

# Figure 1: Transformation changes (6-panel)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('BP3M alignment change: cross-match → final', fontsize=14, fontweight='bold')

for (ax, col, label, unit) in zip(
    axes.flat,
    ['drot_mas', 'ddx_mas', 'ddy_mas', 'dscale_ppm', 'dskew_on_mas', 'dskew_off_mas'],
    ['Rotation', 'ξ offset', 'η offset', 'Scale', 'Skew (on-diag)', 'Skew (off-diag)'],
    ['mas', 'mas', 'mas', 'ppm', 'mas', 'mas']
):
    if col not in df.columns:
        continue
    v = df[col]
    ax.hist(v, bins=50, edgecolor='k', alpha=0.7, color='C0')
    ax.axvline(v.median(), color='r', ls='--', lw=2, label=f'median: {v.median():.2f}')
    ax.set_xlabel(f'{label} [{unit}]')
    ax.set_ylabel('N detectors')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'transform_changes.png', dpi=150, bbox_inches='tight')
print(f"  Saved: transform_changes.png")
plt.close()

# Figure 2: Cross-match vs BP3M scale/rotation scatter
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Scale and rotation: cross-match vs BP3M', fontsize=13, fontweight='bold')

axes[0].scatter(df['scale_xm'], df['scale_bp3m'], s=1, alpha=0.5)
axes[0].plot([df['scale_xm'].min(), df['scale_xm'].max()],
             [df['scale_xm'].min(), df['scale_xm'].max()],
             'r--', lw=1, label='1:1')
axes[0].set_xlabel('Cross-match scale')
axes[0].set_ylabel('BP3M scale')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(df['rot_xm_deg'], df['rot_bp3m_deg'], s=1, alpha=0.5)
axes[1].plot([df['rot_xm_deg'].min(), df['rot_xm_deg'].max()],
             [df['rot_xm_deg'].min(), df['rot_xm_deg'].max()],
             'r--', lw=1, label='1:1')
axes[1].set_xlabel('Cross-match rotation [deg]')
axes[1].set_ylabel('BP3M rotation [deg]')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'scale_rotation_comparison.png', dpi=150, bbox_inches='tight')
print(f"  Saved: scale_rotation_comparison.png")
plt.close()

# Figure 3: Offset changes (2-panel)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Astrometric offset changes', fontsize=13, fontweight='bold')

axes[0].hist(df['ddx_mas'], bins=50, edgecolor='k', alpha=0.7, color='C1')
axes[0].axvline(df['ddx_mas'].median(), color='r', ls='--', lw=2,
                label=f'median: {df["ddx_mas"].median():.2f} mas')
axes[0].set_xlabel('Δdx [mas]')
axes[0].set_ylabel('N detectors')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(df['ddy_mas'], bins=50, edgecolor='k', alpha=0.7, color='C2')
axes[1].axvline(df['ddy_mas'].median(), color='r', ls='--', lw=2,
                label=f'median: {df["ddy_mas"].median():.2f} mas')
axes[1].set_xlabel('Δdy [mas]')
axes[1].set_ylabel('N detectors')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'offset_changes.png', dpi=150, bbox_inches='tight')
print(f"  Saved: offset_changes.png")
plt.close()

# Figure 4: 2D scatter - scale vs rotation change
fig, ax = plt.subplots(figsize=(8, 8))
scatter = ax.scatter(df['dscale_ppm'], df['drot_mas'],
                     c=df['ext'], cmap='tab20', s=5, alpha=0.6)
ax.axhline(0, color='k', ls='-', lw=0.5, alpha=0.5)
ax.axvline(0, color='k', ls='-', lw=0.5, alpha=0.5)
ax.set_xlabel('Δscale [ppm]')
ax.set_ylabel('Δrotation [mas]')
ax.set_title('Scale vs rotation changes (colored by detector)')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Detector ext')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'scale_rotation_scatter.png', dpi=150, bbox_inches='tight')
print(f"  Saved: scale_rotation_scatter.png")
plt.close()

# Figure 5: Detector trends
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Trends across detectors', fontsize=13, fontweight='bold')

det_stats = df.groupby('ext').agg({
    'dscale_ppm': 'std',
    'drot_mas': 'std',
    'ddx_mas': 'std',
    'ddy_mas': 'std',
}).reset_index()

axes[0,0].plot(det_stats['ext'], det_stats['dscale_ppm'], 'o-', markersize=4)
axes[0,0].set_xlabel('Detector')
axes[0,0].set_ylabel('σ(Δscale) [ppm]')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(det_stats['ext'], det_stats['drot_mas'], 'o-', markersize=4, color='C1')
axes[0,1].set_xlabel('Detector')
axes[0,1].set_ylabel('σ(Δrotation) [mas]')
axes[0,1].grid(True, alpha=0.3)

axes[1,0].plot(det_stats['ext'], det_stats['ddx_mas'], 'o-', markersize=4, color='C2')
axes[1,0].set_xlabel('Detector')
axes[1,0].set_ylabel('σ(Δdx) [mas]')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].plot(det_stats['ext'], det_stats['ddy_mas'], 'o-', markersize=4, color='C3')
axes[1,1].set_xlabel('Detector')
axes[1,1].set_ylabel('σ(Δdy) [mas]')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(ANALYSIS_DIR / 'detector_trends.png', dpi=150, bbox_inches='tight')
print(f"  Saved: detector_trends.png")
plt.close()

print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Analysis complete!")
print(f"Results saved to: {ANALYSIS_DIR}")
