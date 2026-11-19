"""First check of the external photometry on the GD-1 prototype region (10-24): cross-match the MegaCam master catalogue
(analysis/master.fits) to Legacy Surveys DR10 and SDSS DR17 (external/*/tile_*.parquet) within 0.7", compare the
dereddened g-r of MegaCam (Elixir ZPs, SFD as in the pipeline) with LS (mw_transmission) for point sources, fit the
colour transformation, and look at where the prototype GD-1 members fall in LS colours.  Output analysis/
fig_gd1_external_proto.png and analysis/gd1_proto_external_xmatch.parquet."""
import sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from astropy.table import Table
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import ebv_sfd
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
m = Table.read(G / 'analysis/master.fits').to_pandas(); m = m[np.isfinite(m.ra) & np.isfinite(m.dec)].reset_index(drop=True)
ra0, ra1, de0, de1 = m.ra.min(), m.ra.max(), m.dec.min(), m.dec.max()
def load(sub):
    fs = [f for f in glob.glob(str(G / f'external/{sub}/tile_*.parquet'))
          if ra0 - 0.5 <= float(Path(f).stem.split('_')[1]) <= ra1 and de0 - 0.5 <= float(Path(f).stem.split('_')[2]) <= de1]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
ls = load('ls_dr10'); sd = load('sdss_dr17'); print(f'master {len(m)}; LS {len(ls)}; SDSS {len(sd)}')
xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
def match(cat, rc, dc, rad=0.7):
    dist, idx = cKDTree(xyz(cat[rc], cat[dc])).query(xyz(m.ra, m.dec), distance_upper_bound=2 * np.sin(np.radians(rad / 3600) / 2)); ok = np.isfinite(dist); return np.where(ok, idx, -1)
il = match(ls, 'ra', 'dec'); isd = match(sd, 'ra', 'dec')
for b in 'grz':
    f = ls[f'flux_{b}'].to_numpy(float); tr = ls[f'mw_transmission_{b}'].to_numpy(float)
    m[f'ls_{b}0'] = np.where(il >= 0, 22.5 - 2.5 * np.log10(np.clip(f[il] / tr[il], 1e-6, None)), np.nan)
    m[f'ls_{b}0'] = np.where((il >= 0) & (f[il] > 0), m[f'ls_{b}0'], np.nan)
    fi = ls[f'flux_ivar_{b}'].to_numpy(float); m[f'ls_{b}err'] = np.where(il >= 0, 1.0857 / np.clip(f[il] * np.sqrt(fi[il]), 1e-3, None), np.nan)
m['ls_type'] = np.where(il >= 0, ls.type.to_numpy()[il], ''); m['ls_release'] = np.where(il >= 0, ls.release.to_numpy()[il], -1)
for b in 'ugriz':
    m[f'sd_{b}0'] = np.where(isd >= 0, sd[f'psfMag_{b}'].to_numpy(float)[isd] - sd[f'extinction_{b}'].to_numpy(float)[isd], np.nan)
m['sd_type'] = np.where(isd >= 0, sd.type.to_numpy()[isd], -1)
ebv = ebv_sfd(m.ra.to_numpy(), m.dec.to_numpy()); m['ebv'] = ebv
m['cf_g0'] = m.g - 3.172 * ebv * 1.0; m['cf_r0'] = m.r - 2.271 * ebv     # CFHT MegaCam A/E(B-V) (Schlafly & Finkbeiner 2011, Rv 3.1)
print(f"matched: LS {np.mean(il >= 0) * 100:.0f} % (PSF {np.mean(m.ls_type == 'PSF') * 100:.0f} %), SDSS {np.mean(isd >= 0) * 100:.0f} %; LS releases {pd.Series(m.ls_release[il >= 0]).value_counts().to_dict()}")
st = (m.ls_type == 'PSF') & np.isfinite(m.cf_g0) & np.isfinite(m.cf_r0) & np.isfinite(m.ls_g0) & np.isfinite(m.ls_r0) & (m.ls_r0 < 21.5) & (m.gerr < 0.05) & (m.rerr < 0.05)
dgr = (m.cf_g0 - m.cf_r0) - (m.ls_g0 - m.ls_r0); x = (m.ls_g0 - m.ls_r0)
st = st & (dgr.abs() < 0.5)          # drop mismatches / bad g (5 % tail to -2 mag)
c = np.polyfit(x[st], dgr[st], 1); res = dgr[st] - np.polyval(c, x[st])
print(f'point sources r0<21.5 with good photometry: {st.sum()}; (g-r)_CFHT - (g-r)_LS = {c[1]:+.3f} + {c[0]:+.3f} (g-r)_LS; scatter {1.4826 * np.median(np.abs(res - np.median(res))):.3f}')
for b, cb in (('g', 'cf_g0'), ('r', 'cf_r0')):
    d = (m[cb] - m[f'ls_{b}0'])[st]; print(f'  {b}: CFHT - LS median {np.median(d):+.3f} (MAD sigma {1.4826 * np.median(np.abs(d - np.median(d))):.3f})')
mem = pd.read_csv(G / 'analysis/gd1_members_pwb18box_footprint_DM14.5.csv'); mm = m.set_index('mid').loc[mem.mid[mem.mid.isin(m.mid)]]
print(f'members {len(mem)}: LS-matched {np.isfinite(mm.ls_r0).sum()}, PSF {(mm.ls_type == "PSF").sum()}, with SDSS u {np.isfinite(mm.sd_u0).sum()}')
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
ax[0].scatter(x[st], dgr[st], s=1, c='0.5', alpha=0.3, rasterized=True); xx = np.linspace(-0.3, 1.8, 10); ax[0].plot(xx, np.polyval(c, xx), 'r-')
ax[0].set_xlabel('(g-r)_0 LS DR10'); ax[0].set_ylabel('(g-r)_0 CFHT - LS'); ax[0].set_ylim(-0.5, 0.5); ax[0].set_xlim(-0.3, 1.8); ax[0].set_title(f'point sources r0 < 21.5 ({st.sum()}): offset {c[1]:+.3f} + {c[0]:+.3f} (g-r)', fontsize=9)
bg = (m.ls_type == 'PSF') & np.isfinite(m.ls_g0) & np.isfinite(m.ls_r0)
ax[1].scatter(m.ls_g0[bg] - m.ls_r0[bg], m.ls_r0[bg], s=0.3, c='0.75', rasterized=True, label='LS point sources'); ok = np.isfinite(mm.ls_g0) & np.isfinite(mm.ls_r0)
ax[1].scatter((mm.ls_g0 - mm.ls_r0)[ok], mm.ls_r0[ok], s=14, c='r', label=f'prototype members ({ok.sum()})'); ax[1].set_xlim(-0.3, 1.6); ax[1].set_ylim(24.5, 16); ax[1].set_xlabel('(g-r)_0 LS'); ax[1].set_ylabel('r_0 LS'); ax[1].legend(fontsize=8, loc='lower left')
ax[1].set_title('CMD in Legacy Surveys DR10 colours', fontsize=9)
ok2 = np.isfinite(mm.ls_g0) & np.isfinite(mm.cf_g0)
ax[2].scatter((mm.cf_g0 - mm.cf_r0)[ok2], (mm.ls_g0 - mm.ls_r0)[ok2], c=mm.ls_r0[ok2], s=16, cmap='viridis'); ax[2].plot([-0.2, 1.4], [-0.2, 1.4], 'k:')
ax[2].set_xlabel('(g-r)_0 CFHT (prototype)'); ax[2].set_ylabel('(g-r)_0 LS'); ax[2].set_title('members: CFHT vs LS colour (colour = r0)', fontsize=9)
fig.tight_layout(); fig.savefig(G / 'analysis/fig_gd1_external_proto.png', dpi=130)
m.to_parquet(G / 'analysis/gd1_proto_external_xmatch.parquet', index=False); print('written')
