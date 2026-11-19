"""GD-1 summary figure (sky / VPD / CMD, no on-off split; member = PWB18 PM box + CMD mask).  Derived from gd1_vpd.py.\n"""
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
isos = load_iso(); NSIG = 3.0
# CMD selection half-width as a function of r0: max(0.06, NSIG x median sigma(g-r) of the point sources in 0.25-mag bins), the SAME
# rule for the per-star mask and for the band drawn in the figure (a per-star sigma would make the drawn band and the mask differ)
_pt = M[M.pt & np.isfinite(M.gr0)]; rb = np.arange(16, 24.6, 0.25); rc_ = 0.5 * (rb[:-1] + rb[1:])
med_e = np.array([np.nanmedian(_pt.grerr[(_pt.r0 >= lo) & (_pt.r0 < hi)]) for lo, hi in zip(rb[:-1], rb[1:])]); okb = np.isfinite(med_e)
halfw_of = lambda r: np.maximum(0.06, NSIG * np.interp(r, rc_[okb], med_e[okb]))
M['cmd'] = np.isfinite(M.gr0) & iso_mask(M.gr0.values, M.r0.values, isos, DM, color_err=halfw_of(M.r0.values) / NSIG, cshift=CSHIFT, nsig=NSIG)

inbox = lambda t: (t.mu1 > BOX['mu1'][0]) & (t.mu1 < BOX['mu1'][1]) & (t.mu2 > BOX['mu2'][0]) & (t.mu2 < BOX['mu2'][1])
M['pmbox'] = inbox(M) & (M.sig_mu < SIGMAX); g['pmbox'] = inbox(g)
# ---- empirical stellar locus (user 10-23): the PM-selected stars inside the isochrone band define a colour offset vs r0 relative
# to the [Fe/H] = -2.0 isochrone (main-sequence branch, no global shift); binned medians (0.75 mag), quadratic in r0, flat beyond
# the outermost bins; the band is then redrawn around locus = isochrone + offset(r0) and the selection iterated twice.
d0 = isos[0]; c0 = (d0.CFHT_g - d0.CFHT_r).values; m0 = d0.CFHT_r.values + DM; kto = np.argmin(c0); o0 = np.argsort(m0[:kto + 1])
iso_ms = lambda r: np.interp(r, m0[:kto + 1][o0], c0[:kto + 1][o0], left=np.nan, right=np.nan)       # MS colour at r0 (NaN above the turnoff)
R_LO = float(np.nanmin(m0[:kto + 1])) + 0.1
def fit_offset(sel):
    dd = sel.gr0.values - iso_ms(sel.r0.values); ok = np.isfinite(dd); rb_ = np.arange(np.floor(R_LO * 4) / 4, 24.6, 0.75); rows = []
    for lo, hi in zip(rb_[:-1], rb_[1:]):
        m = ok & (sel.r0.values >= lo) & (sel.r0.values < hi)
        if m.sum() >= 3: rows.append((0.5 * (lo + hi), np.median(dd[m]), 1.2533 * 1.4826 * np.median(np.abs(dd[m] - np.median(dd[m]))) / np.sqrt(m.sum()) + 0.005, int(m.sum())))
    T = np.array(rows); cf = np.polyfit(T[:, 0], T[:, 1], 2, w=1 / T[:, 2]) if len(T) >= 4 else np.array([0, 0, np.median(T[:, 1])])
    off = lambda r: np.polyval(cf, np.clip(r, T[:, 0].min(), T[:, 0].max())); return off, T
locus_sel = M[M.pt & M.pmbox & M.cmd & (M.r0 >= R_LO)]
for it_ in range(2):
    off_of, offT = fit_offset(locus_sel); locus = lambda r: iso_ms(r) + off_of(r)
    M['cmd'] = np.isfinite(M.gr0) & np.where(M.r0 >= R_LO, np.abs(M.gr0 - locus(M.r0.values)) < halfw_of(M.r0.values),
                                             iso_mask(M.gr0.values, M.r0.values, isos, DM, color_err=halfw_of(M.r0.values) / NSIG, cshift=CSHIFT, nsig=NSIG))
    locus_sel = M[M.pt & M.pmbox & M.cmd & (M.r0 >= R_LO)]
print('empirical locus: colour offset vs the [Fe/H]=-2.0 isochrone MS (bin centre r0, median offset, err, n):'); [print(f'  {t[0]:5.2f} {t[1]:+.3f} +- {t[2]:.3f} [{int(t[3])}]') for t in offT]
pd.DataFrame(dict(r0=np.linspace(R_LO, 24.5, 200), gr0_locus=locus(np.linspace(R_LO, 24.5, 200)), halfwidth=halfw_of(np.linspace(R_LO, 24.5, 200)))).to_csv(f'{A}/gd1_empirical_locus_DM{DM:.1f}.csv', index=False)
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
# ---- figure: sky (top, full width), VPD + CMD (bottom).  Members = PM box + CMD mask anywhere in the two-epoch footprint
memb = M[M.fp & M.pt & M.pmbox & M.cmd]; base = M[M.fp & M.pt]; gm = g[g.fp & (g.G0 < 20.5) & g.pmbox & g.cmd]
print(f'members in the footprint (PM box + CMD, no on/off split): {len(memb)} (r0<21: {(memb.r0 < 21).sum()}, r0>=21: {(memb.r0 >= 21).sum()}); Gaia box+CMD: {len(gm)}')
memb.to_csv(f'{A}/gd1_members_pwb18box_footprint_DM{DM:.1f}.csv', index=False)
fig = plt.figure(figsize=(14, 12.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
a = fig.add_subplot(gs[0, :]); a.pcolormesh(b1, b2, np.where(fp, 1, np.nan).T, cmap='Greys', vmin=0, vmax=5, alpha=0.6)
a.plot(b1, tr2(b1), color='tab:blue', lw=0.8, label='GD-1 track')
sc = a.scatter(memb.phi1, memb.phi2, s=22, c=memb.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.3, zorder=5, label=f'CFHT PM + CMD members ({len(memb)})')
a.scatter(gm.phi1, gm.phi2, s=55, facecolor='none', edgecolor='tab:blue', lw=0.8, zorder=4, label=f'Gaia DR3 PM + CMD, G$_0$<20.5 ({len(gm)})')
plt.colorbar(sc, ax=a, label='r$_0$', pad=0.01); a.set_xlim(-46.5, -33); a.set_ylim(-6.5, 6.5); a.set_xlabel('$\\varphi_1$ (deg)'); a.set_ylabel('$\\varphi_2$ (deg)')
a.set_title('GD-1 (Koposov+10 frame): CFHT two-epoch footprint (grey) and proper-motion + CMD selected stars', fontsize=11); a.legend(fontsize=8, loc='lower left')
a = fig.add_subplot(gs[1, 0]); cmd_only = base[base.cmd & ~base.pmbox]; pm_only = base[base.pmbox & ~base.cmd]; neither = base[~base.cmd & ~base.pmbox]
a.add_patch(plt.Rectangle((BOX['mu1'][0], BOX['mu2'][0]), BOX['mu1'][1] - BOX['mu1'][0], BOX['mu2'][1] - BOX['mu2'][0], fill=True, fc='#ffe9a8', ec='k', lw=1.3, ls='--', zorder=0, alpha=0.9, label='PM selection: PWB18 box'))
a.scatter(neither.mu1, neither.mu2, s=3, c='0.80', label='fails both cuts', rasterized=True)
a.scatter(cmd_only.mu1, cmd_only.mu2, s=3, c='tab:green', alpha=0.4, label=f'passes CMD mask only ({len(cmd_only)})', rasterized=True)
a.scatter(pm_only.mu1, pm_only.mu2, s=16, facecolor='none', edgecolor='k', lw=0.5, zorder=4, label=f'passes PM box only ({len(pm_only)})')
sc = a.scatter(memb.mu1, memb.mu2, s=30, c=memb.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.4, zorder=5, label=f'members: PM box AND CMD mask ({len(memb)})')
a.set_xlim(-20, 8); a.set_ylim(-12, 10); a.set_xlabel('$\\mu_{\\varphi_1,\\odot}$ (mas/yr, solar reflex removed)'); a.set_ylabel('$\\mu_{\\varphi_2,\\odot}$ (mas/yr)'); a.set_title('vector-point diagram, stream frame (solar reflex removed)', fontsize=11); a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
a = fig.add_subplot(gs[1, 1])
# the CMD selection region drawn like the VPD box: half-width at each r0 = max(0.06, 2 x median sigma(g-r) of the point sources
# in that magnitude bin), interpolated in r0, around each isochrone (the per-star mask uses the star's own sigma; this band is
# its typical extent).  Outlined with the same dashed black line as the PM box.
rr = np.linspace(R_LO, 24.5, 200); halfw = halfw_of(rr); cl = locus(rr)
a.fill_betweenx(rr, cl - halfw, cl + halfw, color='#f5c542', alpha=0.35, zorder=3, lw=0, label=f'CMD selection: empirical locus $\\pm$ max(0.06, {NSIG:.0f} x median $\\sigma_{{g-r}}$ at r$_0$)')
a.plot(cl - halfw, rr, 'k--', lw=0.9, zorder=6); a.plot(cl + halfw, rr, 'k--', lw=0.9, zorder=6); a.plot(cl, rr, 'k-', lw=1.2, zorder=6, label='empirical locus (isochrone + offset(r$_0$) from the members)')
rr2 = np.linspace(16, R_LO, 60); hw2 = halfw_of(rr2)
for k_, d_ in enumerate(isos):
    c_ = (d_.CFHT_g - d_.CFHT_r).values + CSHIFT; m_ = d_.CFHT_r.values + DM; o_ = np.argsort(m_); ci = np.interp(rr2, m_[o_], c_[o_], left=np.nan, right=np.nan)
    a.fill_betweenx(rr2, ci - hw2, ci + hw2, color='#f5c542', alpha=0.35, zorder=3, lw=0); a.plot(ci - hw2, rr2, 'k--', lw=0.9, zorder=6); a.plot(ci + hw2, rr2, 'k--', lw=0.9, zorder=6)
ins = a.inset_axes([0.60, 0.60, 0.37, 0.22]); ins.errorbar(offT[:, 0], offT[:, 1], yerr=offT[:, 2], fmt='o', ms=3, color='k'); ins.plot(rr, off_of(rr), color='tab:red', lw=1.2)
ins.axhline(0, color='0.6', lw=0.6); ins.set_xlabel('r$_0$', fontsize=7); ins.set_ylabel('$\\Delta$(g$-$r) vs isochrone', fontsize=7); ins.tick_params(labelsize=6); ins.set_title('member colour offset', fontsize=7)
a.scatter(neither.gr0, neither.r0, s=3, c='0.80', label='fails both cuts', rasterized=True)
a.scatter(cmd_only.gr0, cmd_only.r0, s=3, c='tab:green', alpha=0.35, label=f'passes CMD mask only ({len(cmd_only)})', rasterized=True)
a.scatter(pm_only.gr0, pm_only.r0, s=16, facecolor='none', edgecolor='k', lw=0.5, zorder=4, label=f'passes PM box only ({len(pm_only)})')
for d_, lab in zip(isos, (f'MIST 12.6 Gyr [Fe/H] = $-$2.0 (+{CSHIFT:.2f})', f'MIST 12.6 Gyr [Fe/H] = $-$2.5 (+{CSHIFT:.2f})')): a.plot(d_.CFHT_g - d_.CFHT_r + CSHIFT, d_.CFHT_r + DM, lw=0.8, color='tab:green', alpha=0.8, label=lab)
sc = a.scatter(memb.gr0, memb.r0, s=30, c=memb.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.4, zorder=5, label=f'members: PM box AND CMD mask ({len(memb)})')
a.axhline(21, color='tab:blue', ls=':', lw=1); a.text(-0.25, 20.85, 'Gaia limit', color='tab:blue', fontsize=8); a.set_zorder(1)
a.set_xlim(-0.3, 1.5); a.set_ylim(24.5, 16); a.set_xlabel('(g$-$r)$_0$'); a.set_ylabel('r$_0$'); a.set_title(f'CMD, SFD98-dereddened, DM = {DM} (d = {D_KPC:.1f} kpc), isochrones shifted {CSHIFT:+.2f} in g$-$r', fontsize=10); a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
plt.colorbar(sc, ax=a, label='r$_0$', pad=0.01)
fig.suptitle('GD-1 with CFHT MegaCam two-epoch proper motions (prototype: 84 frames, 2003-2019); members = PWB18 PM box + 3-sigma band around the empirical locus', fontsize=12)
fig.tight_layout(h_pad=2.5); fig.savefig(f'{A}/fig_gd1_summary_DM{DM:.1f}.png', dpi=150, bbox_inches='tight'); print('written', f'{A}/fig_gd1_summary_DM{DM:.1f}.png')

# ---- figure 2: sky only, Gaia-selected members (top) vs CFHT-selected members (bottom), faint grey non-members in both
gaia_bg = g[g.fp & (g.G0 < 20.5)]; cfht_bg = M[M.fp & M.pt]
fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
for a, bg, mm, title, col in ((ax[0], gaia_bg, gm, f'Gaia DR3 alone (G$_0$<20.5): PM box + CMD -> {len(gm)} members', 'tab:blue'),
                              (ax[1], cfht_bg, memb, f'CFHT two-epoch PMs (r$_0$ to 24): PM box + CMD -> {len(memb)} members ({(memb.r0 >= 21).sum()} fainter than Gaia)', None)):
    a.pcolormesh(b1, b2, np.where(fp, 1, np.nan).T, cmap='Greys', vmin=0, vmax=8, alpha=0.5)
    a.scatter(bg.phi1, bg.phi2, s=2, c='0.72', alpha=0.5, rasterized=True, label=f'non-members ({len(bg)})')
    a.plot(b1, tr2(b1), color='tab:blue', lw=0.7, ls='--', label='GD-1 track')
    if col: a.scatter(mm.phi1, mm.phi2, s=30, c=col, edgecolor='k', lw=0.3, zorder=5, label='members')
    else:
        sc = a.scatter(mm.phi1, mm.phi2, s=30, c=mm.r0, cmap='plasma_r', vmin=17, vmax=24, edgecolor='k', lw=0.3, zorder=5, label='members (colour = r$_0$)')
    a.set_ylabel('$\\varphi_2$ (deg)'); a.set_title(title, fontsize=11); a.legend(fontsize=8, loc='lower left'); a.text(0.99, 0.95, f'N = {len(mm)}', transform=a.transAxes, ha='right', va='top', fontsize=16, fontweight='bold')
ax[1].set_xlabel('$\\varphi_1$ (deg)'); ax[0].set_xlim(-46.5, -33); ax[0].set_ylim(-6.5, 6.5)
fig.colorbar(sc, ax=ax, label='r$_0$ (CFHT members)', pad=0.01, fraction=0.03)
fig.suptitle('GD-1 members in the same CFHT two-epoch footprint: Gaia DR3 alone vs CFHT proper motions', fontsize=12)
fig.savefig(f'{A}/fig_gd1_sky_gaia_vs_cfht_DM{DM:.1f}.png', dpi=150, bbox_inches='tight'); print('written', f'{A}/fig_gd1_sky_gaia_vs_cfht_DM{DM:.1f}.png')
