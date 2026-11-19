"""Talk figures for the GD-1 CFHT prototype (10-23): (A) per-star PM precision vs magnitude, CFHT two-epoch PMs vs Gaia DR3,
(B) on-stream CMD with the PM-selected members (new faint members beyond Gaia highlighted) against the scaled off-stream
field, (C) sky distribution of the members in the GD-1 frame.  Selection identical to gd1_test.py (track, DM, PM window,
isochrone mask, footprint) read from analysis/gd1_track.json.  usage: gd1_talk_figures.py [DM]"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
import os; sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # gd1/scripts of this checkout
from gd1_common import G1, to_gd1, ebv_sfd, RCOEF, load_iso, iso_mask
A = f'{G1}/analysis'; DM = float(sys.argv[1]) if len(sys.argv) > 1 else 14.5
tr = json.load(open(f'{A}/gd1_track.json')); ON, OFF, SIGMAX = 0.25, (1.5, 6.0), 2.5
tr2 = lambda p1: np.polyval(tr['phi2_poly'], p1); tm1 = lambda p1: np.polyval(tr['mu1_poly'], p1); tm2 = lambda p1: np.polyval(tr['mu2_poly'], p1)
CSHIFT = tr.get('cshift', 0.0); PMSCALE = tr.get('pm_err_scale', 1.0)
# ---- Gaia in the region (as gd1_test.py)
g = pd.concat([pd.read_csv(f) for f in sorted(__import__('glob').glob(f'{G1}/gaia/p*.csv'))]).drop_duplicates('source_id').reset_index(drop=True)
C = np.stack([np.stack([g.pmra_error ** 2, g.pmra_error * g.pmdec_error * g.pmra_pmdec_corr], -1), np.stack([g.pmra_error * g.pmdec_error * g.pmra_pmdec_corr, g.pmdec_error ** 2], -1)], -2)
g['phi1'], g['phi2'], g['mu1'], g['mu2'], Cg = to_gd1(g.ra.values, g.dec.values, g.pmra.values, g.pmdec.values, C); g['sig_mu'] = np.sqrt((Cg[:, 0, 0] + Cg[:, 1, 1]) / 2)
g['ebv'] = ebv_sfd(g.ra.values, g.dec.values); g['G0'] = g.phot_g_mean_mag - RCOEF['G'] * g.ebv if 'phot_g_mean_mag' in g else g.gmag - RCOEF['G'] * g.ebv
g['d2'] = g.phi2 - tr2(g.phi1); g['pmok'] = np.hypot(g.mu1 - tm1(g.phi1), g.mu2 - tm2(g.phi1)) < 2
# ---- CFHT master
M = Table.read(f'{A}/master.fits').to_pandas(); M = M[np.isfinite(M.ra)].reset_index(drop=True)
Cm = np.stack([np.stack([M.pm_cxx, M.pm_cxy], -1), np.stack([M.pm_cxy, M.pm_cyy], -1)], -2) * PMSCALE ** 2
M['phi1'], M['phi2'], M['mu1'], M['mu2'], Cc = to_gd1(M.ra.values, M.dec.values, np.nan_to_num(M.pmra.values), np.nan_to_num(M.pmdec.values), np.nan_to_num(Cm))
M.loc[~np.isfinite(M.pmra), ['mu1', 'mu2']] = np.nan; M['sig_mu'] = np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
M['ebv'] = ebv_sfd(M.ra.values, M.dec.values); M['g0'] = M.g - RCOEF['g'] * M.ebv; M['r0'] = M.r - RCOEF['r'] * M.ebv; M['gr0'] = M.g0 - M.r0; M['grerr'] = np.hypot(M.gerr, M.rerr)
M['pt'] = (M.spread - 2 * M.spreaderr < 0.003); M['d2'] = M.phi2 - tr2(M.phi1)
cell = 0.05; b1 = np.arange(-47, -32, cell); b2 = np.arange(-7, 7.001, cell)
Hfp, _, _ = np.histogram2d(M.phi1[np.isfinite(M.mu1)], M.phi2[np.isfinite(M.mu1)], bins=[b1, b2]); fp = Hfp >= 8
def infp(p1, p2):
    i = np.clip(np.digitize(p1, b1) - 1, 0, len(b1) - 2); j = np.clip(np.digitize(p2, b2) - 1, 0, len(b2) - 2)
    return fp[i, j] & (p1 >= b1[0]) & (p1 < b1[-1]) & (p2 >= b2[0]) & (p2 < b2[-1])
M['fp'] = infp(M.phi1.values, M.phi2.values); g['fp'] = infp(g.phi1.values, g.phi2.values)
P1c, P2c = np.meshgrid((b1[:-1] + b1[1:]) / 2, (b2[:-1] + b2[1:]) / 2, indexing='ij'); dcell = P2c - tr2(P1c); cA = cell ** 2 * np.cos(np.radians(P2c))
A_on = (cA * (fp & (np.abs(dcell) < ON))).sum(); A_off = (cA * (fp & (np.abs(dcell) > OFF[0]) & (np.abs(dcell) < OFF[1]))).sum()
isos = load_iso(); M['cmd'] = np.isfinite(M.gr0) & iso_mask(M.gr0.values, M.r0.values, isos, DM, color_err=M.grerr.values, cshift=CSHIFT)
dmu = np.hypot(M.mu1 - tm1(M.phi1), M.mu2 - tm2(M.phi1)); M['pmok'] = (M.sig_mu < SIGMAX) & (dmu < np.maximum(2.0, 2 * M.sig_mu))
mem = M[M.fp & M.cmd & M.pt & M.pmok & (np.abs(M.d2) < ON)]; off = M[M.fp & M.cmd & M.pt & M.pmok & (np.abs(M.d2) > OFF[0]) & (np.abs(M.d2) < OFF[1])]
gsel = g.fp & g.pmok & (g.G0 < 20.5) & ((g.parallax - 3 * g.parallax_error < 0.12) if 'parallax' in g else True)
gmem = g[gsel & (np.abs(g.d2) < ON)]
n_new = int((mem.r0 >= 21).sum()); n_bright = int((mem.r0 < 21).sum()); bkg_new = (off.r0 >= 21).sum() * A_on / A_off; bkg_b = (off.r0 < 21).sum() * A_on / A_off
print(f'on-stream members: r0<21 {n_bright} (expected background {bkg_b:.1f}), r0>=21 {n_new} (background {bkg_new:.1f}); Gaia-only on-stream {len(gmem)}')
# ---- figure
fig = plt.figure(figsize=(17, 5.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1.4])
ax = fig.add_subplot(gs[0]); pm = M[np.isfinite(M.sig_mu) & M.pt]
ax.hexbin(pm.r0, pm.sig_mu, gridsize=(60, 40), extent=(16, 25, 0, 6), bins='log', cmap='Greys', mincnt=1)
gg = g[g.fp & np.isfinite(g.sig_mu)]; ax.scatter(gg.G0, gg.sig_mu, s=3, c='tab:blue', alpha=0.5, label='Gaia DR3 (G)')
ax.scatter(mem.r0, mem.sig_mu, s=16, c=np.where(mem.r0 >= 21, 'tab:red', 'tab:orange'), edgecolor='k', lw=0.3, label='GD-1 members (CFHT PM)')
ax.axvline(21, color='tab:blue', ls=':', lw=1); ax.text(21.05, 5.6, 'Gaia limit', color='tab:blue', fontsize=8)
ax.set_xlim(16, 25); ax.set_ylim(0, 6); ax.set_xlabel('r$_0$ (CFHT)  /  G$_0$ (Gaia)'); ax.set_ylabel('proper-motion error per star (mas/yr)'); ax.set_title('(A) PM precision: CFHT 2003-2019 two-epoch vs Gaia DR3', fontsize=10); ax.legend(fontsize=7, loc='upper left')
ax = fig.add_subplot(gs[1]); sub = off.sample(n=min(len(off), int(round(len(off) * A_on / max(A_off, 1e-9)))), random_state=1)
base_on = M[M.fp & M.pt & M.pmok & (np.abs(M.d2) < ON)]
ax.scatter(base_on.gr0, base_on.r0, s=5, c='0.75', label='on-stream, PM window')
ax.scatter(sub.gr0, sub.r0, s=14, marker='x', c='0.4', label=f'off-stream, scaled to {A_on:.2f} deg$^2$')
for d in isos: ax.plot(d.CFHT_g - d.CFHT_r + CSHIFT, d.CFHT_r + DM, lw=0.9, color='tab:green')
ax.scatter(mem.gr0[mem.r0 < 21], mem.r0[mem.r0 < 21], s=22, c='tab:orange', edgecolor='k', lw=0.3, label=f'members r$_0$<21 ({n_bright})')
ax.scatter(mem.gr0[mem.r0 >= 21], mem.r0[mem.r0 >= 21], s=22, c='tab:red', edgecolor='k', lw=0.3, label=f'members r$_0$$\\geq$21, beyond Gaia ({n_new})')
ax.set_xlim(-0.3, 1.5); ax.set_ylim(24.5, 16); ax.set_xlabel('(g$-$r)$_0$'); ax.set_ylabel('r$_0$'); ax.set_title(f'(B) CMD on-stream (|$\\Delta\\varphi_2$|<{ON}$^\\circ$), MIST [Fe/H]=$-$2/$-$2.5, DM={DM}', fontsize=10); ax.legend(fontsize=7, loc='lower left')
ax = fig.add_subplot(gs[2]); ax.pcolormesh(b1, b2, np.where(fp, 1, np.nan).T, cmap='Greys', vmin=0, vmax=5, alpha=0.6)
ax.plot(b1, tr2(b1), color='tab:blue', lw=0.8); ax.plot(b1, tr2(b1) + ON, color='tab:blue', ls=':', lw=0.6); ax.plot(b1, tr2(b1) - ON, color='tab:blue', ls=':', lw=0.6)
allm = M[M.fp & M.cmd & M.pt & M.pmok]
ax.scatter(allm.phi1[allm.r0 < 21], allm.phi2[allm.r0 < 21], s=10, c='tab:orange', label='CFHT PM + CMD, r$_0$<21')
ax.scatter(allm.phi1[allm.r0 >= 21], allm.phi2[allm.r0 >= 21], s=10, c='tab:red', label='CFHT PM + CMD, r$_0$$\\geq$21')
gon = g[gsel]; ax.scatter(gon.phi1, gon.phi2, s=40, facecolor='none', edgecolor='tab:blue', lw=0.7, label='Gaia DR3 PM + parallax, G$<20.5')
ax.set_xlim(-46.5, -33); ax.set_ylim(-6.5, 6.5); ax.set_xlabel('$\\varphi_1$ (deg)'); ax.set_ylabel('$\\varphi_2$ (deg)'); ax.set_title('(C) GD-1 candidates in the CFHT two-epoch footprint (grey)', fontsize=10); ax.legend(fontsize=7, loc='lower left')
fig.suptitle('GD-1 with CFHT MegaCam two-epoch proper motions (prototype 10-14: 84 frames, per-CCD Gaia calibration)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_talk_DM{DM:.1f}.png', dpi=150); print('written', f'{A}/fig_gd1_talk_DM{DM:.1f}.png')
