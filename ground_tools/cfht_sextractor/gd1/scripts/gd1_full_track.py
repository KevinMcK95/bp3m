"""GD-1 track over the full MegaCam footprint (10-26), empirical, from Gaia DR3 (gaia_tiles/):
 1. Gaia pre-selection: 5p/6p, RUWE < 1.4, parallax - 3 sigma < 0.2 mas, G0 < 20.5, (BP-RP)0 in [0.3, 1.1] (SFD98, SF11).
 2. phi1 bins (width 4 deg, step 2) followed outward from the prototype solution at phi1 = -40 (see the comment at the
    loop); background-subtracted PM means, median phi2; bins accepted at S/N > 4.  Degree-4 polynomials in phi1
    weighted by 1/err^2 (outlying bins dropped).
 3. Distance modulus from the CFHT catalogue (full/strips): Gaia-track-selected stars (PM within 1.5 mas/yr of the
    track, |dphi2| < 0.3, parallax OK) vs the same PM cut at 0.8 < |dphi2| < 3 (background, area-scaled), LS DR10
    dereddened (g-r)_0 vs CFHT r_0; MIST 12.6 Gyr [Fe/H] = -2.0 isochrone, colour transformed to LS with the prototype slope
    (g-r)_LS = (g-r)_CFHT / 0.927, plus a free colour shift delta.  Grid in (DM, delta) per 10-deg phi1 bin maximising the
    background-subtracted count within +-0.06 mag of the ridge (r_0 < 21); delta fixed to the count-weighted median of the
    bins, DM refitted, then a quadratic DM(phi1) fit (linear if < 5 bins) weighted by the grid-curvature errors.
Output full/gd1_track_full.json (polynomials + per-bin tables) and full/fig_full_track.png."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1, ebv_sfd, RCOEF, load_iso
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'
g = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(G / 'gaia_tiles/tile_*.parquet')))], ignore_index=True).drop_duplicates('source_id')
g = g[(g.astrometric_params_solved >= 31) & (g.ruwe < 1.4) & np.isfinite(g.pmra)].reset_index(drop=True)
C = np.stack([np.stack([g.pmra_error ** 2, g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error], -1),
              np.stack([g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error, g.pmdec_error ** 2], -1)], -2)
g['phi1'], g['phi2'], g['mu1'], g['mu2'], _ = to_gd1(g.ra.values, g.dec.values, g.pmra.values, g.pmdec.values, C)
g['ebv'] = ebv_sfd(g.ra.values, g.dec.values); g['G0'] = g.phot_g_mean_mag - RCOEF['G'] * g.ebv; g['BR0'] = g.bp_rp - RCOEF['BPRP'] * g.ebv
s = g[(g.G0 < 20.5) & (g.parallax - 3 * g.parallax_error < 0.2) & g.BR0.between(0.3, 1.1)].reset_index(drop=True)
print(f'Gaia: {len(g)} 5p/6p RUWE<1.4; pre-selected {len(s)}; phi1 {s.phi1.min():.1f}..{s.phi1.max():.1f}', flush=True)
# 10-26 run 2: the broad-window first pass locked onto the FIELD peak (-3, -1.5) at the window edge in every bin.  Now the
# track is anchored on the prototype solution at phi1 = -40 (analysis/gd1_track.json: phi2 +0.115, mu (-13.25, -3.28)) and
# followed outward bin by bin: window +-2.5 mas/yr around the linear extrapolation of the last two accepted bins, PM
# histogram of on-track (|dphi2| < 0.4) minus area-scaled off-track (0.7 < |dphi2| < 2.5; scale from the stars > 5 mas/yr
# from the prediction), peak -> background-subtracted means within 1.2 mas/yr; a bin is accepted at S/N > 4.
proto = json.load(open(G / 'analysis/gd1_track.json')); seed = dict(phi2=proto['phi2_poly'][-1], mu1=proto['mu1_poly'][-1], mu2=proto['mu2_poly'][-1])
centres = np.arange(np.ceil(s.phi1.min()) + 2, np.floor(s.phi1.max()) - 1, 2.0)
def fit_bin(c, pred):
    b = s[np.abs(s.phi1 - c) < 2]; d2 = b.phi2 - pred['phi2']
    on, off = b[np.abs(d2) < 0.4], b[np.abs(d2).between(0.7, 2.5)]
    far = lambda t: np.hypot(t.mu1 - pred['mu1'], t.mu2 - pred['mu2']) > 5
    k = far(on).sum() / max(far(off).sum(), 1)
    w = lambda t: t[(np.abs(t.mu1 - pred['mu1']) < 2.5) & (np.abs(t.mu2 - pred['mu2']) < 2.5)]
    bins = [np.arange(pred['mu1'] - 2.5, pred['mu1'] + 2.51, 0.3), np.arange(pred['mu2'] - 2.5, pred['mu2'] + 2.51, 0.3)]
    Hn, ex, ey = np.histogram2d(w(on).mu1, w(on).mu2, bins=bins); Hf, _, _ = np.histogram2d(w(off).mu1, w(off).mu2, bins=bins)
    i, j = np.unravel_index(np.argmax(gaussian_filter(Hn - k * Hf, 1.2)), Hn.shape); pk = ((ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2)
    cn = on[np.hypot(on.mu1 - pk[0], on.mu2 - pk[1]) < 1.2]; cf = off[np.hypot(off.mu1 - pk[0], off.mu2 - pk[1]) < 1.2]
    exc = len(cn) - k * len(cf); sn = exc / np.sqrt(len(cn) + k ** 2 * len(cf) + 1e-9)
    if exc < 5: return None
    bsub = lambda q: (cn[q].sum() - k * cf[q].sum()) / exc
    sd = lambda q: 1.4826 * np.median(np.abs(cn[q] - cn[q].median())) if len(cn) > 3 else 1.0
    return dict(phi1=c, n_on=len(cn), excess=exc, SN=sn, phi2=cn.phi2.median(), mu1=bsub('mu1'), mu2=bsub('mu2'),
                e_phi2=sd('phi2') / np.sqrt(exc) + 0.01, e_mu1=sd('mu1') / np.sqrt(exc) + 0.05, e_mu2=sd('mu2') / np.sqrt(exc) + 0.05,
                peak1=pk[0], peak2=pk[1], k_off=k)
rows = []
start = centres[np.argmin(np.abs(centres + 40))]
for direction in (+1, -1):
    acc = [dict(phi1=-40.0, **seed)]
    for c in (centres[centres >= start] if direction > 0 else centres[centres < start][::-1]):
        if len(acc) >= 2:
            a1, a2 = acc[-2], acc[-1]; dphi = a2['phi1'] - a1['phi1']
            pred = {q: a2[q] + np.clip((a2[q] - a1[q]) / dphi, -0.3, 0.3) * (c - a2['phi1']) for q in ('phi2', 'mu1', 'mu2')}
        else:
            pred = {q: acc[-1][q] for q in ('phi2', 'mu1', 'mu2')}
        r = fit_bin(c, pred)
        if r is not None and r['SN'] > 4:
            rows.append(r); acc.append(r)
        else:
            print(f'  bin {c:+.0f}: not accepted ({"no excess" if r is None else f"S/N {r[chr(83) + chr(78)]:.1f}"})', flush=True)
T = pd.DataFrame(rows).drop_duplicates('phi1').sort_values('phi1').reset_index(drop=True)
poly = {}
for q in ('phi2', 'mu1', 'mu2'):
    deg = min(4, len(T) - 1); cf = np.polyfit(T.phi1, T[q], deg, w=1 / T[f'e_{q}'])
    r = (T[q] - np.polyval(cf, T.phi1)) / T[f'e_{q}']; kk = np.abs(r) < 4 * max(1.0, 1.4826 * np.median(np.abs(r)))   # drop outlying bins
    poly[q] = np.polyfit(T.phi1[kk], T[q][kk], deg, w=1 / T[f'e_{q}'][kk])
print(f'{len(T)} accepted bins, phi1 {T.phi1.min():.0f}..{T.phi1.max():.0f}', flush=True)
print(T.round(3).to_string(index=False))
# ---------- distance modulus from the CFHT catalogue strips (LS colours, CFHT r)
TC = ['phi1', 'phi2', 'gaia_id', 'gaia_pmra', 'gaia_pmdec', 'gaia_parallax', 'gaia_parallax_error', 'gaia_ra', 'gaia_dec', 'gaia_ruwe', 'gaia_astrometric_params_solved',
      'ls_g0', 'ls_r0', 'ls_g_err', 'ls_r_err', 'r_new', 'r_old', 'ebv_sfd', 'spread', 'spreaderr']
def rd(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); d = pd.read_parquet(f, columns=[c for c in TC if c in have])
    for c in TC:
        if c not in d: d[c] = np.nan
    return d[d.gaia_id > 0]
M = pd.concat([rd(f) for f in sorted(glob.glob(str(O / 'strips/strip_*.parquet')))], ignore_index=True)
M = M[(M.gaia_id > 0) & (M.gaia_astrometric_params_solved >= 31) & (M.gaia_ruwe < 1.4) & np.isfinite(M.ls_g0) & np.isfinite(M.ls_r0)].reset_index(drop=True)
_, _, M['mu1'], M['mu2'] = to_gd1(M.gaia_ra.values, M.gaia_dec.values, M.gaia_pmra.values, M.gaia_pmdec.values)
M['r0'] = M.r_new.fillna(M.r_old) - RCOEF['r'] * M.ebv_sfd; M['gr'] = M.ls_g0 - M.ls_r0
M['d2'] = M.phi2 - np.polyval(poly['phi2'], M.phi1)
pmok = (np.hypot(M.mu1 - np.polyval(poly['mu1'], M.phi1), M.mu2 - np.polyval(poly['mu2'], M.phi1)) < 1.5) & (M.gaia_parallax - 3 * M.gaia_parallax_error < 0.2) & (M.r0 < 21)
iso = load_iso()[0]; ic = ((iso.CFHT_g - iso.CFHT_r) / 0.927).values; im = iso.CFHT_r.values
n_ = 30; icc = np.concatenate([np.linspace(ic[k], ic[k + 1], n_, endpoint=False) for k in range(len(ic) - 1)]); imm = np.concatenate([np.linspace(im[k], im[k + 1], n_, endpoint=False) for k in range(len(im) - 1)])
o = np.argsort(imm); icc, imm = icc[o], imm[o]
def ridge_dist(col, mag, dm, dl):
    lo = np.searchsorted(imm, mag - dm - 0.12); hi = np.searchsorted(imm, mag - dm + 0.12); best = np.full(len(mag), np.inf)
    for i in np.where(hi > lo)[0]: best[i] = np.min(np.abs(col[i] - dl - icc[lo[i]:hi[i]]))
    return best
DMG = np.arange(13.6, 15.81, 0.05); DLG = np.arange(-0.10, 0.31, 0.02)
def grid(on, off, aon, aoff, dls):
    S = np.zeros((len(DMG), len(dls)))
    for i, dm in enumerate(DMG):
        for j, dl in enumerate(dls):
            S[i, j] = (ridge_dist(on.gr.values, on.r0.values, dm, dl) < 0.06).sum() - aon / aoff * (ridge_dist(off.gr.values, off.r0.values, dm, dl) < 0.06).sum()
    return S
rows = []
for c in np.arange(np.floor(M.phi1.min() / 10) * 10 + 5, M.phi1.max(), 10):
    b = M[pmok & (np.abs(M.phi1 - c) < 5)]; on = b[np.abs(b.d2) < 0.3]; off = b[np.abs(b.d2).between(0.8, 3.0)]
    if len(on) < 15: continue
    aon = 0.6 * 10; aoff = max(1e-3, 10 * 2 * (min(3.0, np.abs(b.d2).max()) - 0.8))
    S = grid(on, off, aon, aoff, DLG); i, j = np.unravel_index(np.argmax(S), S.shape)
    rows.append(dict(phi1=c, n_on=len(on), n_off=len(off), dm_free=DMG[i], delta=DLG[j], peak=S[i, j]))
D = pd.DataFrame(rows); delta = float(np.average(D.delta, weights=D.peak.clip(1))) if len(D) else 0.0
dm_fix = []
for r in D.itertuples():
    b = M[pmok & (np.abs(M.phi1 - r.phi1) < 5)]; on = b[np.abs(b.d2) < 0.3]; off = b[np.abs(b.d2).between(0.8, 3.0)]
    aon = 0.6 * 10; aoff = max(1e-3, 10 * 2 * (min(3.0, np.abs(b.d2).max()) - 0.8))
    S = grid(on, off, aon, aoff, [delta])[:, 0]; i = int(np.argmax(S))
    # error: half-width of the region within sqrt(peak) of the maximum (Poisson-scale)
    ok = S >= S[i] - np.sqrt(max(S[i], 1)); e = max(0.05, (DMG[ok].max() - DMG[ok].min()) / 2)
    dm_fix.append((DMG[i], e))
D['dm'], D['e_dm'] = np.array(dm_fix).T if len(dm_fix) else ([], [])
dm_poly = np.polyfit(D.phi1, D.dm, 2 if len(D) >= 5 else 1, w=1 / D.e_dm) if len(D) >= 3 else np.array([0.0, 14.6])   # quadratic: DM rises towards phi1 = 0
print(D.round(3).to_string(index=False)); print(f'colour shift delta (LS g-r vs MIST/0.927) = {delta:+.3f}; DM(phi1) poly {np.round(dm_poly, 5).tolist()}')
json.dump(dict(phi2_poly=poly['phi2'].tolist(), mu1_poly=poly['mu1'].tolist(), mu2_poly=poly['mu2'].tolist(), dm_poly=dm_poly.tolist(), delta_ls_gr=delta,
               phi1_range=[float(T.phi1.min()) - 2, float(T.phi1.max()) + 2], bins=T.to_dict('records'), dm_bins=D.to_dict('records')), open(O / 'gd1_track_full.json', 'w'), indent=1)
fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True); xx = np.linspace(T.phi1.min(), T.phi1.max(), 200)
for a, q, lab in zip(ax[:3], ('phi2', 'mu1', 'mu2'), ('phi2 (deg)', 'mu_phi1* (mas/yr)', 'mu_phi2 (mas/yr)')):
    a.errorbar(T.phi1, T[q], T[f'e_{q}'], fmt='o', ms=3); a.plot(xx, np.polyval(poly[q], xx), 'r-'); a.set_ylabel(lab)
ax[0].scatter(s.phi1[(np.hypot(s.mu1 - np.polyval(poly['mu1'], s.phi1), s.mu2 - np.polyval(poly['mu2'], s.phi1)) < 1.5)], s.phi2[(np.hypot(s.mu1 - np.polyval(poly['mu1'], s.phi1), s.mu2 - np.polyval(poly['mu2'], s.phi1)) < 1.5)], s=1, c='0.6', zorder=0)
ax[0].set_ylim(-4, 4); ax[0].set_title('GD-1 track from Gaia DR3 (grey: pre-selected stars within 1.5 mas/yr of the PM track)', fontsize=9)
ax[3].errorbar(D.phi1, D.dm, D.e_dm, fmt='o'); ax[3].plot(xx, np.polyval(dm_poly, xx), 'r-'); ax[3].set_ylabel('DM'); ax[3].set_xlabel('phi1 (deg)')
ax[3].set_title(f'distance modulus from Gaia-PM-selected stars, LS (g-r)_0 vs CFHT r_0, MIST [Fe/H]=-2.0 12.6 Gyr, colour shift {delta:+.2f}', fontsize=9)
fig.tight_layout(); fig.savefig(O / 'fig_full_track.png', dpi=120); print('written')
