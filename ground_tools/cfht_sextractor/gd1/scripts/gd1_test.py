"""Back-of-the-envelope GD-1 test in the CFHT legacy+CFIS footprint (phi1 -46..-33).
 1. Empirical GD-1 PM and track from Gaia DR3 in the region (on-track minus control PM histogram).
 2. Footprint: 0.05x0.05 deg (phi1, phi2) cells with CFHT two-epoch PMs. All samples are restricted to it.
 3. Samples:
    (a) Gaia only: 5p/6p, RUWE<1.4, G0<20.5, parallax consistent with GD-1 (< 0.12 + 3 sigma), dereddened
        BP-RP in [0.3, 1.1], |mu - mu_GD1| < 2 mas/yr;
    (b) CFHT g/r photometry (MIST isochrone mask at DM) + Gaia PM/parallax cut as in (a);
    (c) CFHT photometry + CFHT two-epoch PMs: point-like (SPREAD - 2 SPREADERR < 0.003), isochrone mask,
        |mu - mu_GD1| < max(2, 2 sigma_mu) with sigma_mu < SIGMAX mas/yr.
 4. On-stream |phi2 - track| < 0.25 deg; off-stream 1.5 < |phi2 - track| < 6 deg. Densities per deg^2 of footprint.
Outputs analysis/gd1_counts.csv, analysis/fig_gd1_*.png"""
import sys, glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.table import Table
import os; sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # gd1/scripts of this checkout
from gd1_common import *
from gd1_common import G1      # lazy attribute (not in import *)
A = f'{G1}/analysis'
DM = float(sys.argv[1]) if len(sys.argv) > 1 else 14.5
SIGMAX = 2.5
ON, OFF = 0.25, (1.5, 6.0)
# ---------------- Gaia
g = pd.concat([pd.read_csv(f) for f in glob.glob(f'{G1}/gaia/p*.csv')]).drop_duplicates('source_id').reset_index(drop=True)
g = g[(g.astrometric_params_solved >= 31) & (g.ruwe < 1.4)].reset_index(drop=True)
C = np.stack([np.stack([g.pmra_error ** 2, g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error], -1),
              np.stack([g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error, g.pmdec_error ** 2], -1)], -2)
g['phi1'], g['phi2'], g['mu1'], g['mu2'], Cg = to_gd1(g.ra.values, g.dec.values, g.pmra.values, g.pmdec.values, C)
g['ebv'] = ebv_sfd(g.ra.values, g.dec.values)
g['G0'] = g.phot_g_mean_mag - RCOEF['G'] * g.ebv; g['BR0'] = g.bp_rp - RCOEF['BPRP'] * g.ebv
gsel = (g.G0 < 20.5) & (g.parallax - 3 * g.parallax_error < 0.12) & g.BR0.between(0.3, 1.1)
# empirical PM peak: on (|phi2|<0.6) minus scaled control (2<|phi2|<6)
win = dict(bins=[np.arange(-20, 0.01, 0.5), np.arange(-10, 5.01, 0.5)])
reg = g.phi1.between(-46, -33)
on0 = gsel & reg & (np.abs(g.phi2) < 0.6); of0 = gsel & reg & np.abs(g.phi2).between(2, 6)
Hon, ex, ey = np.histogram2d(g.mu1[on0], g.mu2[on0], **win); Hof, _, _ = np.histogram2d(g.mu1[of0], g.mu2[of0], **win)
# scale the control by the ratio of all-PM counts outside the GD-1 PM neighbourhood (proxy for area ratio)
far = lambda sel: sel & (np.hypot(g.mu1 + 13, g.mu2 + 3) > 6)
Hd = Hon - Hof * far(on0).sum() / max(far(of0).sum(), 1)
from scipy.ndimage import gaussian_filter
k = np.unravel_index(np.argmax(gaussian_filter(Hd, 1.0)), Hd.shape)
mu1_0, mu2_0 = (ex[k[0]] + ex[k[0] + 1]) / 2, (ey[k[1]] + ey[k[1] + 1]) / 2
# refine: mean of on-track stars within 2 mas/yr of the peak, linear in phi1
pmsel = gsel & reg & (np.hypot(g.mu1 - mu1_0, g.mu2 - mu2_0) < 2)
s = pmsel & (np.abs(g.phi2) < 1.0)
# track over this short phi1 range (about 10 deg): constant phi2 offset and constant PM (iterated, narrowing windows)
c2 = np.array([0.0, 0.0]); c1a = np.array([0.0, mu1_0]); c1b = np.array([0.0, mu2_0])
for w in (1.0, 0.6, 0.4, 0.3):
    pm1 = np.polyval(c1a, g.phi1); pm2 = np.polyval(c1b, g.phi1)
    s3 = gsel & reg & (np.abs(g.phi2 - np.polyval(c2, g.phi1)) < w) & (np.hypot(g.mu1 - pm1, g.mu2 - pm2) < 1.5)
    c2 = np.array([0.0, np.median(g.phi2[s3])])
    c1a = np.array([0.0, np.median(g.mu1[s3])]); c1b = np.array([0.0, np.median(g.mu2[s3])])   # constant over the 10-deg range
track = dict(DM=DM, phi2_poly=c2.tolist(), mu1_poly=c1a.tolist(), mu2_poly=c1b.tolist(), peak=[mu1_0, mu2_0], n_track_stars=int(s3.sum()))
json.dump(track, open(f'{A}/gd1_track.json', 'w'), indent=1)
print('track', {k_: np.round(v, 3) if isinstance(v, list) else v for k_, v in track.items()})
tr2 = lambda p1: np.polyval(c2, p1); tm1 = lambda p1: np.polyval(c1a, p1); tm2 = lambda p1: np.polyval(c1b, p1)
# ---------------- CFHT master
M = Table.read(f'{A}/master.fits').to_pandas()
M = M[np.isfinite(M.ra)].reset_index(drop=True)
# empirical PM error scale from the held-out Gaia validation stars (analysis/pm_validation.csv, val half, r < 21)
V = pd.read_csv(f'{A}/pm_validation.csv'); V = V[(V.half == 'val') & (V.r_lo < 21)]
PMSCALE = float(np.average((V.sig_z1 + V.sig_z2) / 2, weights=V.n)) if len(V) else 1.0
print(f'PM covariance scale from held-out Gaia stars: {PMSCALE:.2f}')
Cm = np.stack([np.stack([M.pm_cxx, M.pm_cxy], -1), np.stack([M.pm_cxy, M.pm_cyy], -1)], -2) * PMSCALE ** 2
M['phi1'], M['phi2'], M['mu1'], M['mu2'], Cc = to_gd1(M.ra.values, M.dec.values, np.nan_to_num(M.pmra.values), np.nan_to_num(M.pmdec.values), np.nan_to_num(Cm))
M.loc[~np.isfinite(M.pmra), ['mu1', 'mu2']] = np.nan
M['sig_mu'] = np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
M['ebv'] = ebv_sfd(M.ra.values, M.dec.values)
M['g0'] = M.g - RCOEF['g'] * M.ebv; M['r0'] = M.r - RCOEF['r'] * M.ebv
M['gr0'] = M.g0 - M.r0; M['grerr'] = np.hypot(M.gerr, M.rerr)
M['pt'] = (M.spread - 2 * M.spreaderr < 0.003)
# footprint: cells with CFHT PMs (>= 8 PM-measured sources per 0.05 deg cell)
cell = 0.05
b1 = np.arange(-47, -32, cell); b2 = np.arange(-7, 7.001, cell)
Hfp, _, _ = np.histogram2d(M.phi1[np.isfinite(M.mu1)], M.phi2[np.isfinite(M.mu1)], bins=[b1, b2])
fp = Hfp >= 8
def infp(p1, p2):
    i = np.clip(np.digitize(p1, b1) - 1, 0, len(b1) - 2); j = np.clip(np.digitize(p2, b2) - 1, 0, len(b2) - 2)
    return fp[i, j] & (p1 >= b1[0]) & (p1 < b1[-1]) & (p2 >= b2[0]) & (p2 < b2[-1])
P1c, P2c = np.meshgrid((b1[:-1] + b1[1:]) / 2, (b2[:-1] + b2[1:]) / 2, indexing='ij')
dcell = P2c - tr2(P1c)
cA = cell ** 2 * np.cos(np.radians(P2c))
A_on = (cA * (fp & (np.abs(dcell) < ON))).sum(); A_off = (cA * (fp & (np.abs(dcell) > OFF[0]) & (np.abs(dcell) < OFF[1]))).sum()
A_offp = (cA * (fp & (dcell > OFF[0]) & (dcell < OFF[1]))).sum(); A_offn = (cA * (fp & (dcell < -OFF[0]) & (dcell > -OFF[1]))).sum()
print(f'footprint area {(cA * fp).sum():.2f} deg2: on {A_on:.3f}, off {A_off:.2f} (+{A_offp:.2f} / -{A_offn:.2f})')
isos = load_iso()
# empirical colour zero-point of the isochrone: Gaia-selected GD-1 members (PM, track, parallax) with CFHT g, r
memb = g[s3][['source_id']].assign(mem=True)
mm = M.merge(memb, left_on='gaia_id', right_on='source_id')
mm = mm[np.isfinite(mm.gr0) & mm.r0.between(17.0, 21.0) & (mm.grerr < 0.05)]
dc = mm.gr0 - iso_colour(isos, DM, mm.r0.values)
dc = dc[np.isfinite(dc)]
CSHIFT = float(np.median(dc[np.abs(dc - np.median(dc)) < 0.15])) if len(dc) >= 5 else 0.0
print(f'isochrone colour shift from {len(dc)} Gaia-selected members: {CSHIFT:+.3f} mag (scatter {1.4826 * np.median(np.abs(dc - np.median(dc))):.3f})')
track['cshift'] = CSHIFT; track['pm_err_scale'] = PMSCALE; track['n_cshift'] = int(len(dc)); json.dump(track, open(f'{A}/gd1_track.json', 'w'), indent=1)
# ---------------- samples
g['fp'] = infp(g.phi1.values, g.phi2.values); M['fp'] = infp(M.phi1.values, M.phi2.values)
g['d2'] = g.phi2 - tr2(g.phi1); M['d2'] = M.phi2 - tr2(M.phi1)
g['pmok'] = np.hypot(g.mu1 - tm1(g.phi1), g.mu2 - tm2(g.phi1)) < 2
Sa = g[g.fp & gsel & g.pmok].assign(mag=lambda x: x.G0)
gm = M.merge(g[['source_id', 'mu1', 'mu2', 'parallax', 'parallax_error', 'pmok', 'G0']], left_on='gaia_id', right_on='source_id', how='left', suffixes=('', '_gaia'))
cmd = np.isfinite(gm.gr0) & iso_mask(gm.gr0.values, gm.r0.values, isos, DM, color_err=gm.grerr.values, cshift=CSHIFT)
M['cmd'] = cmd
Sb = gm[gm.fp & cmd & (gm.pmok == True) & (gm.parallax - 3 * gm.parallax_error < 0.12)].assign(mag=lambda x: x.r0)
dmu = np.hypot(M.mu1 - tm1(M.phi1), M.mu2 - tm2(M.phi1))
M['pmok_c'] = (M.sig_mu < SIGMAX) & (dmu < np.maximum(2.0, 2 * M.sig_mu))
Sc = M[M.fp & M.cmd & M.pt & M.pmok_c].assign(mag=lambda x: x.r0)
Sc_nopm = M[M.fp & M.cmd & M.pt].assign(mag=lambda x: x.r0)
def counts(S, name, bins):
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = S[(S.mag >= lo) & (S.mag < hi)]
        non = int((np.abs(s.d2) < ON).sum()); noff = int(((np.abs(s.d2) > OFF[0]) & (np.abs(s.d2) < OFF[1])).sum())
        bkg = noff * A_on / A_off; ex_ = non - bkg
        rows.append(dict(sample=name, mag_lo=lo, mag_hi=hi, n_on=non, n_off=noff, dens_on=non / A_on, dens_off=noff / A_off,
                         excess=ex_, snr=ex_ / np.sqrt(non + bkg * A_on / A_off) if non + bkg > 0 else np.nan))
    tot = S[(S.mag >= bins[0]) & (S.mag < bins[-1])]
    non = int((np.abs(tot.d2) < ON).sum()); noff = int(((np.abs(tot.d2) > OFF[0]) & (np.abs(tot.d2) < OFF[1])).sum())
    bkg = noff * A_on / A_off
    rows.append(dict(sample=name, mag_lo=bins[0], mag_hi=bins[-1], n_on=non, n_off=noff, dens_on=non / A_on, dens_off=noff / A_off,
                     excess=non - bkg, snr=(non - bkg) / np.sqrt(non + bkg * A_on / A_off) if non else np.nan, total=True))
    return rows
rows = counts(Sa, 'a_gaia', np.arange(15, 21.01, 1.0)) + counts(Sb, 'b_cfhtphot_gaiapm', np.arange(15, 22.01, 1.0)) \
     + counts(Sc, 'c_cfhtphot_cfhtpm', np.arange(15, 24.01, 1.0)) + counts(Sc_nopm, 'c0_cfhtphot_nopm', np.arange(15, 24.01, 1.0))
T = pd.DataFrame(rows); T['DM'] = DM; T['A_on'] = A_on; T['A_off'] = A_off
T.to_csv(f'{A}/gd1_counts_DM{DM:.1f}.csv', index=False)
pd.set_option('display.width', 250); print(T.round(2).to_string())
# extra: the c-sample beyond the Gaia limit (r0 > 21) and positive/negative controls separately
for nm, S in (('c', Sc),):
    for side, lo_, hi_, Aside in (('pos', OFF[0], OFF[1], A_offp), ('neg', -OFF[1], -OFF[0], A_offn)):
        sel = (S.d2 > lo_) & (S.d2 < hi_)
        print(f'{nm} control {side}: density {sel.sum() / max(Aside, 1e-9):.1f}/deg2 ({sel.sum()} in {Aside:.2f} deg2)')
if len(sys.argv) > 2 and sys.argv[2] == 'noplot':
    sys.exit()
# ---------------- figures
fig, ax = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
for a, S, t in ((ax[0], Sa, '(a) Gaia DR3 only, G0<20.5'), (ax[1], Sb, '(b) CFHT g,r + Gaia PM'),
                (ax[2], Sc[Sc.mag < 21], '(c) CFHT g,r + CFHT PM, r0<21'), (ax[3], Sc[Sc.mag >= 21], '(c) CFHT g,r + CFHT PM, r0>=21 (beyond Gaia)')):
    a.pcolormesh(b1, b2, np.where(fp, 1, np.nan).T, cmap='Greys', vmin=0, vmax=4, alpha=0.5)
    a.scatter(S.phi1, S.phi2, s=3, c='C3'); a.plot(b1, tr2(b1), 'b', lw=0.5); a.plot(b1, tr2(b1) + ON, 'b:', lw=.5); a.plot(b1, tr2(b1) - ON, 'b:', lw=.5)
    a.set_ylim(-6.5, 6.5); a.set_ylabel('φ2'); a.set_title(f'{t}: {len(S)} stars in footprint', fontsize=9)
ax[-1].set_xlabel('φ1'); fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_sky_DM{DM:.1f}.png', dpi=110); plt.close(fig)
# CMDs on vs off, CFHT PM-selected and CMD-unrestricted (show the mask)
fig, ax = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
base = M[M.fp & M.pt & (M.sig_mu < SIGMAX) & (np.hypot(M.mu1 - tm1(M.phi1), M.mu2 - tm2(M.phi1)) < np.maximum(2.0, 2 * M.sig_mu))]
for a, sel, t in ((ax[0], np.abs(base.d2) < ON, f'on-stream |Δφ2|<{ON} ({A_on:.2f} deg²)'),
                  (ax[1], (np.abs(base.d2) > OFF[0]) & (np.abs(base.d2) < OFF[1]), f'off-stream ({A_off:.2f} deg²), all'),
                  (ax[2], ((np.abs(base.d2) > OFF[0]) & (np.abs(base.d2) < OFF[1])), f'off-stream, random subsample to on-area')):
    s = base[sel]
    if a is ax[2]:
        s = s.sample(n=min(len(s), int(round(len(s) * A_on / max(A_off, 1e-9)))), random_state=1)
    a.scatter(s.gr0, s.r0, s=4, c=np.where(s.cmd, 'C3', 'k'))
    for d in isos:
        a.plot(d.CFHT_g - d.CFHT_r + CSHIFT, d.CFHT_r + DM, lw=0.8)
    a.set_xlim(-0.3, 1.6); a.set_ylim(24.5, 15); a.set_xlabel('(g−r)0'); a.set_title(t, fontsize=9)
ax[0].set_ylabel('r0'); fig.suptitle('CFHT CMDs of point sources with CFHT PMs within the GD-1 PM window (red = isochrone mask)')
fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_cmd_DM{DM:.1f}.png', dpi=110); plt.close(fig)
# PM space: CMD-selected point sources, on minus scaled off
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
pb = dict(bins=[np.arange(-25, 10.01, 1.0), np.arange(-15, 10.01, 1.0)])
for a, S, t in ((ax[0], g[g.fp & gsel], 'Gaia (a) cuts w/o PM'), (ax[1], M[M.fp & M.cmd & M.pt & (M.sig_mu < SIGMAX) & (M.r0 < 21)], 'CFHT PM, CMD, r0<21'),
                (ax[2], M[M.fp & M.cmd & M.pt & (M.sig_mu < SIGMAX) & (M.r0 >= 21)], 'CFHT PM, CMD, r0>=21')):
    on = np.abs(S.d2) < ON; off = (np.abs(S.d2) > OFF[0]) & (np.abs(S.d2) < OFF[1])
    h1, xe, ye = np.histogram2d(S.mu1[on], S.mu2[on], **pb); h0, _, _ = np.histogram2d(S.mu1[off], S.mu2[off], **pb)
    im = a.pcolormesh(xe, ye, (h1 - h0 * A_on / A_off).T, cmap='RdBu_r', vmin=-np.abs(h1).max() / 2, vmax=np.abs(h1).max() / 2)
    plt.colorbar(im, ax=a); a.plot(tm1(-40), tm2(-40), 'k+', ms=12); a.set_xlabel('μφ1* (mas/yr)'); a.set_ylabel('μφ2'); a.set_title(f'{t}: on − scaled off', fontsize=9)
fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_pm_DM{DM:.1f}.png', dpi=110); plt.close(fig)
# counts vs magnitude
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for nm, c in (('a_gaia', 'C0'), ('b_cfhtphot_gaiapm', 'C1'), ('c_cfhtphot_cfhtpm', 'C3')):
    s = T[(T['sample'] == nm) & T.get('total', pd.Series(False, index=T.index)).isna()]
    x = (s.mag_lo + s.mag_hi) / 2
    ax[0].plot(x, s.dens_on, 'o-', c=c, label=f'{nm} on'); ax[0].plot(x, s.dens_off, 's--', c=c, mfc='none', label=f'{nm} off')
    ax[1].errorbar(x, s.excess, yerr=np.sqrt(s.n_on + s.n_off * (A_on / A_off) ** 2), fmt='o-', c=c, label=nm)
ax[0].set_yscale('log'); ax[0].set_xlabel('G0 (a) / r0 (b, c)'); ax[0].set_ylabel('stars per deg²'); ax[0].legend(fontsize=7)
ax[1].axhline(0, c='k', lw=.5); ax[1].set_xlabel('G0 (a) / r0 (b, c)'); ax[1].set_ylabel('excess GD-1 candidates (on − scaled off)'); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{A}/fig_gd1_counts_DM{DM:.1f}.png', dpi=110); plt.close(fig)
