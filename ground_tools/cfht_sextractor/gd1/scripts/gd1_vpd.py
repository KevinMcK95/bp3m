"""GD-1 vector-point diagrams in stream coordinates (Koposov+10 frame, as gala's GD1Koposov10 and Price-Whelan & Bonaca 2018),
solar-reflex-corrected (astropy Galactocentric defaults, every star put at the GD-1 distance 10^(DM/5+1) pc).
Member selection follows PWB18: proper motions inside the box -9 < mu_phi1,sun < -4.5, -1.7 < mu_phi2,sun < 1 mas/yr
(their first-pass polygon), AND the MIST isochrone mask (as gd1_test.py), AND on-stream |Delta phi2| < ON.
Panels: (A) VPD of all on-stream point sources with CFHT PMs (grey), members coloured by r0, Gaia DR3 stars (G0 < 20.5)
in blue, the PWB18 box; (B) the same for the off-stream control, scaled; (C) sky in (phi1, phi2) with the members.
usage: gd1_vpd.py [DM]"""
import sys, json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, Galactic, CartesianRepresentation
import os; sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # gd1/scripts of this checkout
from gd1_common import G1, to_gd1, ebv_sfd, RCOEF, load_iso, iso_mask
A = f'{G1}/analysis'; DM = float(sys.argv[1]) if len(sys.argv) > 1 else 14.5; D_KPC = 10 ** (DM / 5 + 1) / 1e3
tr = json.load(open(f'{A}/gd1_track.json')); ON, OFF, SIGMAX = 0.25, (1.5, 6.0), 2.5; CSHIFT = tr.get('cshift', 0.0); PMSCALE = tr.get('pm_err_scale', 1.0)
tr2 = lambda p1: np.polyval(tr['phi2_poly'], p1)
BOX = dict(mu1=(-9.0, -4.5), mu2=(-1.7, 1.0))      # PWB18 first-pass selection (reflex-corrected GD-1 frame)
K = 4.740470463                                      # km/s per (mas/yr kpc)


def reflex_pm(ra, dec, d_kpc=D_KPC):
    """solar reflex proper motion (mas/yr, ICRS east/north) induced by v_sun (astropy Galactocentric default) at distance d"""
    gc = Galactocentric(); vs = gc.galcen_v_sun; v = (vs.d_xyz if hasattr(vs, 'd_xyz') else vs.xyz).to_value(u.km / u.s)     # Galactocentric cartesian (U, V, W)
    # Galactocentric cartesian velocity axes coincide with Galactic (U, V, W) for the solar velocity
    vg = SkyCoord(CartesianRepresentation(v[0], v[1], v[2], unit=u.km / u.s), frame=Galactic).icrs.cartesian.xyz.to_value(u.km / u.s)
    a, d = np.radians(ra), np.radians(dec)
    e_east = np.array([-np.sin(a), np.cos(a), np.zeros_like(a)]); e_north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    # the star appears to move opposite to the Sun's tangential velocity
    return -(vg @ e_east) / (K * d_kpc), -(vg @ e_north) / (K * d_kpc)


def corrected(ra, dec, pmra, pmdec, cov):
    rx, ry = reflex_pm(ra, dec); return to_gd1(ra, dec, pmra - rx, pmdec - ry, cov)


# ---- Gaia
g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{G1}/gaia/p*.csv'))]).drop_duplicates('source_id').reset_index(drop=True)
g = g[np.isfinite(g.pmra) & np.isfinite(g.pmdec)].reset_index(drop=True)
C = np.stack([np.stack([g.pmra_error ** 2, g.pmra_error * g.pmdec_error * g.pmra_pmdec_corr], -1), np.stack([g.pmra_error * g.pmdec_error * g.pmra_pmdec_corr, g.pmdec_error ** 2], -1)], -2)
g['phi1'], g['phi2'], g['mu1'], g['mu2'], _ = corrected(g.ra.values, g.dec.values, g.pmra.values, g.pmdec.values, C)
g['ebv'] = ebv_sfd(g.ra.values, g.dec.values); gcol = 'phot_g_mean_mag' if 'phot_g_mean_mag' in g else 'gmag'; g['G0'] = g[gcol] - RCOEF['G'] * g.ebv; g['d2'] = g.phi2 - tr2(g.phi1)
# ---- CFHT master
M = Table.read(f'{A}/master.fits').to_pandas(); M = M[np.isfinite(M.ra) & np.isfinite(M.pmra)].reset_index(drop=True)
Cm = np.stack([np.stack([M.pm_cxx, M.pm_cxy], -1), np.stack([M.pm_cxy, M.pm_cyy], -1)], -2) * PMSCALE ** 2
M['phi1'], M['phi2'], M['mu1'], M['mu2'], Cc = corrected(M.ra.values, M.dec.values, M.pmra.values, M.pmdec.values, Cm); M['sig_mu'] = np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
M['ebv'] = ebv_sfd(M.ra.values, M.dec.values); M['g0'] = M.g - RCOEF['g'] * M.ebv; M['r0'] = M.r - RCOEF['r'] * M.ebv; M['gr0'] = M.g0 - M.r0; M['grerr'] = np.hypot(M.gerr, M.rerr)
M['pt'] = (M.spread - 2 * M.spreaderr < 0.003); M['d2'] = M.phi2 - tr2(M.phi1)
cell = 0.05; b1 = np.arange(-47, -32, cell); b2 = np.arange(-7, 7.001, cell)
Hfp, _, _ = np.histogram2d(M.phi1, M.phi2, bins=[b1, b2]); fp = Hfp >= 8
def infp(p1, p2):
    i = np.clip(np.digitize(p1, b1) - 1, 0, len(b1) - 2); j = np.clip(np.digitize(p2, b2) - 1, 0, len(b2) - 2)
    return fp[i, j] & (p1 >= b1[0]) & (p1 < b1[-1]) & (p2 >= b2[0]) & (p2 < b2[-1])
M['fp'] = infp(M.phi1.values, M.phi2.values); g['fp'] = infp(g.phi1.values, g.phi2.values)
P1c, P2c = np.meshgrid((b1[:-1] + b1[1:]) / 2, (b2[:-1] + b2[1:]) / 2, indexing='ij'); dcell = P2c - tr2(P1c); cA = cell ** 2 * np.cos(np.radians(P2c))
A_on = (cA * (fp & (np.abs(dcell) < ON))).sum(); A_off = (cA * (fp & (np.abs(dcell) > OFF[0]) & (np.abs(dcell) < OFF[1]))).sum()
isos = load_iso(); M['cmd'] = np.isfinite(M.gr0) & iso_mask(M.gr0.values, M.r0.values, isos, DM, color_err=M.grerr.values, cshift=CSHIFT)
inbox = lambda t: (t.mu1 > BOX['mu1'][0]) & (t.mu1 < BOX['mu1'][1]) & (t.mu2 > BOX['mu2'][0]) & (t.mu2 < BOX['mu2'][1])
M['pmbox'] = inbox(M) & (M.sig_mu < SIGMAX); g['pmbox'] = inbox(g)
on = M.fp & M.pt & (np.abs(M.d2) < ON); off = M.fp & M.pt & (np.abs(M.d2) > OFF[0]) & (np.abs(M.d2) < OFF[1])
mem = M[on & M.pmbox & M.cmd]; ctl = M[off & M.pmbox & M.cmd]
gcmd = set(M.gaia_id[M.cmd & np.isfinite(M.gaia_id)].astype(np.int64)) if 'gaia_id' in M else set(); g['cmd'] = g.source_id.astype(np.int64).isin(gcmd)
gon = g[g.fp & (g.G0 < 20.5) & (np.abs(g.d2) < ON)]; gmem = gon[gon.pmbox & gon.cmd]
# where does our empirical (uncorrected) PM peak land after the reflex correction?  (consistency check with PWB18's (-8, 0))
p1x = -40.0; ra_t, dec_t = None, None
print(f'DM {DM}: d = {D_KPC:.2f} kpc; PWB18 box {BOX}')
print(f'on-stream members (PM box + CMD): {len(mem)} (r0<21: {(mem.r0 < 21).sum()}, r0>=21: {(mem.r0 >= 21).sum()}); scaled control {len(ctl) * A_on / A_off:.1f}; Gaia G0<20.5 on-stream in box: {len(gmem)}')
print(f'median corrected PM of the CFHT members: ({mem.mu1.median():+.2f}, {mem.mu2.median():+.2f}); of the Gaia box stars on-stream: ({gmem.mu1.median():+.2f}, {gmem.mu2.median():+.2f})')
mem.to_csv(f'{A}/gd1_members_pwb18box_DM{DM:.1f}.csv', index=False)
# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
def vpd(a, S, G, title, show_members):
    a.scatter(S.mu1, S.mu2, s=4, c='0.75', label='CFHT PM, point sources (non-members)' if show_members is not None else 'CFHT PM, point sources')
    a.scatter(G.mu1, G.mu2, s=7, c='tab:blue', alpha=0.6, label='Gaia DR3, G$_0$<20.5')
    if show_members is not None:
        sc = a.scatter(show_members.mu1, show_members.mu2, s=26, c=show_members.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.3, zorder=5, label='members: PM box + CMD')
        plt.colorbar(sc, ax=a, label='r$_0$ of member')
    a.add_patch(plt.Rectangle((BOX['mu1'][0], BOX['mu2'][0]), BOX['mu1'][1] - BOX['mu1'][0], BOX['mu2'][1] - BOX['mu2'][0], fill=False, ec='k', lw=1.2, ls='--', zorder=6))
    a.set_xlim(-20, 8); a.set_ylim(-12, 10); a.set_xlabel('$\\mu_{\\varphi_1,\\odot}$ (mas/yr, reflex-corrected)'); a.set_ylabel('$\\mu_{\\varphi_2,\\odot}$ (mas/yr)'); a.set_title(title, fontsize=10); a.legend(fontsize=7, loc='lower left')
vpd(ax[0], M[on], gon, f'(A) on-stream |$\\Delta\\varphi_2$|<{ON}$^\\circ$ ({A_on:.2f} deg$^2$): {len(mem)} members', mem)
ctl_s = M[off].sample(n=min(int(off.sum()), int(round(off.sum() * A_on / A_off))), random_state=1); goff = g[g.fp & (g.G0 < 20.5) & (np.abs(g.d2) > OFF[0]) & (np.abs(g.d2) < OFF[1])]
ctl_m = ctl.sample(n=min(len(ctl), int(round(len(ctl) * A_on / A_off))), random_state=2)
vpd(ax[1], ctl_s, goff.sample(n=min(len(goff), int(round(len(goff) * A_on / A_off))), random_state=1), f'(B) off-stream control, subsampled to the on-stream area: {len(ctl_m)} of {len(ctl)} box+CMD stars', ctl_m if len(ctl_m) else None)
a = ax[2]; a.pcolormesh(b1, b2, np.where(fp, 1, np.nan).T, cmap='Greys', vmin=0, vmax=5, alpha=0.6)
a.plot(b1, tr2(b1), color='tab:blue', lw=0.8); a.plot(b1, tr2(b1) + ON, color='tab:blue', ls=':', lw=0.6); a.plot(b1, tr2(b1) - ON, color='tab:blue', ls=':', lw=0.6)
allm = M[M.fp & M.pt & M.pmbox & M.cmd]; sc = a.scatter(allm.phi1, allm.phi2, s=14, c=allm.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.2, zorder=5, label='CFHT PM box + CMD')
gall = g[g.fp & (g.G0 < 20.5) & g.pmbox & g.cmd]; a.scatter(gall.phi1, gall.phi2, s=40, facecolor='none', edgecolor='tab:blue', lw=0.7, label='Gaia DR3 PM box + CFHT CMD, G$_0$<20.5')
plt.colorbar(sc, ax=a, label='r$_0$'); a.set_xlim(-46.5, -33); a.set_ylim(-6.5, 6.5); a.set_xlabel('$\\varphi_1$ (deg)'); a.set_ylabel('$\\varphi_2$ (deg)'); a.set_title('(C) sky, GD-1 (Koposov+10) frame; CFHT two-epoch footprint in grey', fontsize=10); a.legend(fontsize=7, loc='lower left')
fig.suptitle(f'GD-1 with CFHT two-epoch PMs: reflex-corrected VPD in the stream frame, PWB18 selection box, MIST isochrone DM={DM} (d={D_KPC:.1f} kpc)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_vpd_DM{DM:.1f}.png', dpi=150); print('written', f'{A}/fig_gd1_vpd_DM{DM:.1f}.png')
