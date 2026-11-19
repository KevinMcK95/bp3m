#!/usr/bin/env python3
"""CFHT v3 error model, stage 2 (11-02, replaces the absolute-covariance version cfht_err_pairs.py: robust spreads of a mixture of
detections with different variances do not decompose additively, so everything here is in STANDARDISED units).
Inputs astrom_v3/ (calib_frame_v3: cen, floor2, vpred per detection).  Held-out Gaia stars only (calib_frame.fit_half False; never in
any map), 5p/6p, RUWE < 1.4, LS g-z for the frame DCR; parallax ignored (< 1 mas vs 5-30 mas).
 1. centroid scale a(SNR): per SNR bin, a such that the robust sd of r / sqrt(a^2 cen + floor2 + vpred + Gaia) is 1 on star-hash half 0
    (single detections, per axis pooled); half 1 = validation (pull sd per axis).  a = 1 where cen < 30 % of the variance (unidentifiable).
 2. shared terms between a star's detections in different exposures, as CORRELATIONS of the standardised residuals u = r / sqrt(V)
    (V with the fitted a): robust rho = [rv(u_i + u_k) - rv(u_i - u_k)] / [rv(u_i + u_k) + rv(u_i - u_k)] (rv = MAD^2), minus the median
    Gaia cross term Cov_Gaia(t_i, t_k) / sqrt(V_i V_k); per |dMJD| class (same night < 0.3 d, 0.3-5 d, 5-60 d, 60-365 d, > 365 d) and SNR
    bin, same band; jackknife over 10 star groups.  Nested: rho_n = rho(same night) - rho(5-60 d) (per star-night), rho_s = rho(5-60 d)
    - rho(> 365 d) (per star-season); rho(> 365 d) is common to all epochs (x0 / the Gaia reference) and stays out of the PM fit.
 3. validation with pairs the model was NOT fitted on: same-night same-band pairs of all point sources that are NOT map calibrators
    (fit-half Gaia stars pull both frames' maps; |d tan z| < 0.1):
    var(d) = V_i + V_k - 2 (rho_far + rho_s + rho_n) sqrt(V_i V_k)  ->  pull sd of d per SNR bin (expected 1).
Outputs calib_sdss/errmodel/: gaia_resid.parquet, scale_bins.csv, scale_model.json, corr_bins.csv, night_model.json (rho_n, rho_s,
rho_far per SNR knot), pairs_validation.csv, fig_err_model.png.  Usage: cfht_err_model.py [N_NIGHTS_VALIDATION]
11-02 late (v4; HARD RULE full 5D): with GD1_GAIA_PROP=5d (default) the held-out Gaia predictions are full 5D (gaia5d.propagate at the
frame's GAIA_MJD header epoch, L21-corrected parallax), and every Gaia covariance -- the variance at one epoch AND the cross term
Cov_Gaia(t_i, t_k) between two epochs of a star -- comes from the 5x5 covariance through per-detection loadings W = J L (L L^T = C5;
Cov = W_i W_k^T, so the parallax terms of both epochs enter); pm_legacy = the pre-v4 position + PM terms.  The pair table is built
with index arrays instead of a pandas self-merge (memory; identical pairs and statistics: tests/test_err_model_pairs.py).
Env: GD1_ASTROM_DIR (default astrom_v3), GD1_ERRMODEL_DIR (default calib_sdss/errmodel; a 5D run must name another dir),
GD1_NPROC (default 8) worker processes."""
import sys, glob, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from astropy.io import fits
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame_v2 as C2, calib_full_v2 as F2, gaia5d
from calib_frame import fit_half
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; MAS = 3.6e6
AST = Path(os.environ.get('GD1_ASTROM_DIR', G / 'astrom_v3')); OD = Path(os.environ.get('GD1_ERRMODEL_DIR', G / 'calib_sdss/errmodel'))
if gaia5d.mode() == '5d' and OD.resolve() == (G / 'calib_sdss/errmodel').resolve(): raise SystemExit('cfht_err_model 5D into calib_sdss/errmodel (PM-only v3): set GD1_ERRMODEL_DIR')
OD.mkdir(parents=True, exist_ok=True); NPROC = int(os.environ.get('GD1_NPROC', '8'))
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
SB = np.array([5, 10, 20, 30, 50, 100, 200, 500, 1000, 1e5])
CLS = ['same_night', '0.3-5d', '5-60d', '60-365d', '>365d']

def gaia_rows(exp):
    p = AST / f'{exp}.fits'; h = fits.getheader(p, 1); q, b, kp = C2.header_dcr(h)
    t = Table.read(p).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0) & np.isfinite(t.cen_xx)]; t = t[~fit_half(t.gaia_id.values)]
    if not len(t): return None
    five = gaia5d.mode() == '5d'
    if five: import calib_full_v4 as F4
    gaia = (F4 if five else F2).gaia_near(h['RA0'], h['DEC0']).set_index('source_id'); gz_of = F2.ls_gz(gaia.reset_index(), h['RA0'], h['DEC0'])
    g = gaia.reindex(t.gaia_id.values)
    ok = np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4)
    gz = gz_of(t.gaia_id.values); ok &= np.isfinite(gz); t, g, gz = t[ok], g[ok], gz[ok]
    dt = h['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values)); cx, cy = C2.dcr_corr(gz, q, b, kp)
    e = lambda c: g[c].values
    if five:                                       # v4: 5D prediction + loadings W = J L of both axes (Gaia covariances, also across epochs)
        P5 = gaia5d.propagate(g, float(h.get('GAIA_MJD', h['MJD']))); W = gaia5d.loadings(P5['C5'], P5['J'])
        return pd.DataFrame(dict(exp=exp, band=h['BAND'], mjd=h['MJD'], gid=t.gaia_id.values, dt=P5['tau'], snr=t.snr_win.values,
                                 rx=(t.ra.values - P5['ra']) * np.cos(np.radians(P5['dec'])) * MAS + cx, ry=(t.dec.values - P5['dec']) * MAS + cy,
                                 cenx=t.cen_xx.values, ceny=t.cen_yy.values, othx=t.floor2_x.values + t.vpred_x.values, othy=t.floor2_y.values + t.vpred_y.values,
                                 **{f'w{ax}{j}': W[:, a, j] for a, ax in enumerate('xy') for j in range(5)}))
    return pd.DataFrame(dict(exp=exp, band=h['BAND'], mjd=h['MJD'], gid=t.gaia_id.values, dt=dt, snr=t.snr_win.values,
                             rx=(t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + cx,
                             ry=(t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + cy,
                             cenx=t.cen_xx.values, ceny=t.cen_yy.values, othx=t.floor2_x.values + t.vpred_x.values, othy=t.floor2_y.values + t.vpred_y.values,
                             sra=e('ra_error'), sde=e('dec_error'), spa=e('pmra_error'), spd=e('pmdec_error'), cra=e('ra_pmra_corr'), cde=e('dec_pmdec_corr')))

def gaia_var(sa, sp, c, d1, d2):        # Cov of the Gaia prediction at epochs d1, d2 (one axis): position + PM terms (pm_legacy)
    return sa ** 2 + (d1 + d2) * c * sa * sp + d1 * d2 * sp ** 2

WX, WY = [f'wx{j}' for j in range(5)], [f'wy{j}' for j in range(5)]
def gvar(f, ax):                         # Gaia prediction variance of each detection (5D loadings if present, else the legacy terms)
    if f'w{ax}0' in f: return sum(f[f'w{ax}{j}'] ** 2 for j in range(5))
    return gaia_var(f.sra, f.spa, f.cra, f.dt, f.dt) if ax == 'x' else gaia_var(f.sde, f.spd, f.cde, f.dt, f.dt)

def gcross(D, i, k, ax):                 # Cov_Gaia(t_i, t_k) of two detections of one star (index arrays into D)
    if f'w{ax}0' in D:
        W = D[WX if ax == 'x' else WY].to_numpy(float); return np.einsum('ij,ij->i', W[i], W[k])
    s, p, c = (D.sra, D.spa, D.cra) if ax == 'x' else (D.sde, D.spd, D.cde)
    dt = D.dt.values; return gaia_var(s.values[i], p.values[i], c.values[i], dt[i], dt[k])

def pair_index(D):
    """(i, k) of every pair of detections of one star, i before k in the (gid, mjd) order, different exposures, same band
    (= the v3 self-merge on gid with k_i < k_k, exp_i != exp_k, band_i == band_k)."""
    g = D.gid.values; st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]; sz = np.diff(np.r_[st, len(g)]); I, K = [], []
    for m in np.unique(sz):
        if m < 2: continue
        a, b = np.triu_indices(m, 1); s0 = st[sz == m]
        I.append((s0[:, None] + a[None, :]).ravel()); K.append((s0[:, None] + b[None, :]).ravel())
    i, k = np.concatenate(I), np.concatenate(K)
    ex = pd.factorize(D.exp.values)[0]; bd = pd.factorize(D.band.values)[0]; ok = (ex[i] != ex[k]) & (bd[i] == bd[k])
    return i[ok], k[ok]

def fit_scale(D):
    D['half'] = (D.gid.values // 3) % 2; D['sb'] = np.digitize(D.snr, SB) - 1
    rows = []
    for k_, s in D.groupby('sb'):
        if k_ < 0 or k_ >= len(SB) - 1 or len(s) < 500: continue
        f0, f1 = s[s.half == 0], s[s.half == 1]
        gx0, gy0 = gvar(f0, 'x'), gvar(f0, 'y')
        frac = float(np.median((f0.cenx + f0.ceny) / (f0.cenx + f0.ceny + f0.othx + f0.othy + gx0 + gy0)))
        def sd(a, f, gx, gy):
            return rs(np.r_[f.rx / np.sqrt(a ** 2 * f.cenx + f.othx + gx), f.ry / np.sqrt(a ** 2 * f.ceny + f.othy + gy)])
        if frac >= 0.3:
            try: a = brentq(lambda a: sd(a, f0, gx0, gy0) - 1.0, 0.3, 3.0)
            except ValueError: a = np.nan
        else: a = 1.0
        gx1, gy1 = gvar(f1, 'x'), gvar(f1, 'y')
        z1x = f1.rx / np.sqrt(a ** 2 * f1.cenx + f1.othx + gx1); z1y = f1.ry / np.sqrt(a ** 2 * f1.ceny + f1.othy + gy1)
        rows.append(dict(snr_lo=SB[k_], snr_hi=SB[k_ + 1], snr_med=float(s.snr.median()), n0=len(f0), n1=len(f1), cen_frac=frac, identifiable=frac >= 0.3,
                         a=a, sd_a1_half0=sd(1.0, f0, gx0, gy0), val_sd_x=rs(z1x), val_sd_y=rs(z1y), val_mu_x=float(np.median(z1x)), val_mu_y=float(np.median(z1y))))
    B = pd.DataFrame(rows); B.to_csv(OD / 'scale_bins.csv', index=False)
    if B.a.isna().any(): raise RuntimeError(f'a(SNR) fit failed in bins {B.snr_med[B.a.isna()].tolist()}')
    M = dict(log_snr_knots=np.log10(B.snr_med).tolist(), a=B.a.tolist(), note='a(SNR) multiplies the centroid term; interpolate in log10 SNR, constant beyond')
    json.dump(M, open(OD / 'scale_model.json', 'w'), indent=1)
    return B, M

def corr(D, M):
    a = lambda snr: np.interp(np.log10(snr), M['log_snr_knots'], M['a'])
    D['Vx'] = a(D.snr) ** 2 * D.cenx + D.othx + gvar(D, 'x'); D['Vy'] = a(D.snr) ** 2 * D.ceny + D.othy + gvar(D, 'y')
    D['ux'], D['uy'] = D.rx / np.sqrt(D.Vx), D.ry / np.sqrt(D.Vy)
    D = D.sort_values(['gid', 'mjd']).reset_index(drop=True); n = D.groupby('gid').size(); D = D[D.gid.isin(n[n >= 2].index)].reset_index(drop=True)
    i, k = pair_index(D); Vx, Vy, ux, uy, mj, sn = (D[c].values for c in ('Vx', 'Vy', 'ux', 'uy', 'mjd', 'snr'))
    P = pd.DataFrame(dict(gid=D.gid.values[i], ux_i=ux[i], ux_k=ux[k], uy_i=uy[i], uy_k=uy[k],
                          gx=gcross(D, i, k, 'x') / np.sqrt(Vx[i] * Vx[k]), gy=gcross(D, i, k, 'y') / np.sqrt(Vy[i] * Vy[k])))
    P['cls'] = pd.cut(np.abs(mj[k] - mj[i]), [-1, 0.3, 5, 60, 365, 1e5], labels=CLS).astype(str)
    P['snr'] = np.sqrt(sn[i] * sn[k]); P['sb'] = np.digitize(P.snr, SB) - 1; P['jk'] = (P.gid.values // 7) % 10; del i, k
    def rcor(s, ax):
        a_, b_ = s[f'u{ax}_i'].values, s[f'u{ax}_k'].values; p, m = rs(a_ + b_) ** 2, rs(a_ - b_) ** 2
        return (p - m) / (p + m) - np.median(s[f'g{ax}'].values)
    rows = []
    for (c, k_), s in P.groupby(['cls', 'sb']):
        if k_ < 0 or k_ >= len(SB) - 1 or s.gid.nunique() < 300: continue
        r_ = dict(cls=c, snr_lo=SB[k_], snr_hi=SB[k_ + 1], snr_med=float(s.snr.median()), n_pairs=len(s), n_stars=s.gid.nunique())
        for ax in ('x', 'y'):
            v = rcor(s, ax); jk = np.array([rcor(s[s.jk != j], ax) for j in range(10)])
            r_[f'rho_{ax}'] = v; r_[f'rho_{ax}_se'] = float(np.sqrt(0.9 * ((jk - jk.mean()) ** 2).sum()))
        rows.append(r_)
    Cb = pd.DataFrame(rows); Cb.to_csv(OD / 'corr_bins.csv', index=False)
    T = Cb.pivot_table(index='snr_lo', columns='cls', values=['rho_x', 'rho_y', 'snr_med'])
    knots, out = [], {k: [] for k in ('rho_n_x', 'rho_n_y', 'rho_s_x', 'rho_s_y', 'rho_far_x', 'rho_far_y')}
    for lo in T.index:
        try:
            v = {ax: [T.loc[lo, (f'rho_{ax}', c)] for c in ('same_night', '5-60d', '>365d')] for ax in 'xy'}
        except KeyError: continue
        if not all(np.isfinite(x) for ax in 'xy' for x in v[ax]): continue
        knots.append(float(np.log10(T.loc[lo, ('snr_med', 'same_night')])))
        for ax in 'xy':
            out[f'rho_n_{ax}'].append(max(v[ax][0] - v[ax][1], 0.0)); out[f'rho_s_{ax}'].append(max(v[ax][1] - v[ax][2], 0.0)); out[f'rho_far_{ax}'].append(v[ax][2])
    NM = dict(log_snr_knots=knots, **out, note='standardised robust correlations (units of sqrt(V_i V_k), V with a(SNR)); rho_n per star-night, '
                                               'rho_s per star-season (round(year)), rho_far common to all epochs (not in the PM fit); held-out Gaia, same band')
    json.dump(NM, open(OD / 'night_model.json', 'w'), indent=1)
    return Cb, NM

def night_pairs(exps):
    T = []
    for e in exps:
        t = Table.read(AST / f'{e}.fits').to_pandas(); h = fits.getheader(AST / f'{e}.fits', 1)
        t = t[(t['flags'] == 0) & (t.spread_model.abs() < 0.005) & np.isfinite(t.cen_xx) & np.isfinite(t.ra) & np.isfinite(t.dec)
              & np.isfinite(t.floor2_x) & np.isfinite(t.vpred_x)]
        t = t[~((t.gaia_id.values > 0) & fit_half(np.where(t.gaia_id.values > 0, t.gaia_id.values, 0)))]   # no calibrators: the maps of both frames
        T.append((h['DCR_TANZ'], t))                                                                          # are fitted to them (pulls d toward 0)
    rows = []
    for i in range(len(T)):
        for k in range(i + 1, len(T)):
            (zi, a), (zk, b) = T[i], T[k]
            if abs(zi - zk) > 0.1 or not len(a) or not len(b): continue
            cosd = np.cos(np.radians(a.dec.values.mean())); u = np.c_[a.ra.values * cosd, a.dec.values]; v = np.c_[b.ra.values * cosd, b.dec.values]
            d, j = cKDTree(v).query(u, distance_upper_bound=0.3 / 3600); ok = np.isfinite(d); j = np.clip(j, 0, len(b) - 1); ai, bj = a[ok], b.iloc[j[ok]]
            rows.append(pd.DataFrame(dict(dx=(ai.ra.values - bj.ra.values) * cosd * MAS, dy=(ai.dec.values - bj.dec.values) * MAS,
                                          cxi=ai.cen_xx.values, cyi=ai.cen_yy.values, cxk=bj.cen_xx.values, cyk=bj.cen_yy.values,
                                          oxi=ai.floor2_x.values + ai.vpred_x.values, oyi=ai.floor2_y.values + ai.vpred_y.values,
                                          oxk=bj.floor2_x.values + bj.vpred_x.values, oyk=bj.floor2_y.values + bj.vpred_y.values,
                                          snr_i=ai.snr_win.values, snr_k=bj.snr_win.values)))
    return pd.concat(rows, ignore_index=True) if rows else None

def validate_pairs(F, n_nights, M, NM):
    F = F.assign(night=np.floor(F.mjd).astype(int)); grp = [g.exp.tolist() for _, g in F.groupby(['night', 'band']) if len(g) >= 2]
    sel = np.random.default_rng(1102).permutation(len(grp))[:n_nights]
    with ProcessPoolExecutor(NPROC) as ex:
        P = pd.concat([d for d in ex.map(night_pairs, [grp[i] for i in sel]) if d is not None], ignore_index=True)
    a = lambda snr: np.interp(np.log10(np.clip(snr, 1, None)), M['log_snr_knots'], M['a'])
    rho = lambda snr, ax: sum(np.interp(np.log10(np.clip(snr, 1, None)), NM['log_snr_knots'], NM[f'{k}_{ax}']) for k in ('rho_n', 'rho_s', 'rho_far'))
    rows = []
    for arm in ('a1_indep', 'model'):
        for ax in 'xy':
            ai, ak = (1.0, 1.0) if arm == 'a1_indep' else (a(P.snr_i) ** 2, a(P.snr_k) ** 2)
            Vi = ai * P[f'c{ax}i'] + P[f'o{ax}i']; Vk = ak * P[f'c{ax}k'] + P[f'o{ax}k']
            r = 0.0 if arm == 'a1_indep' else rho(np.sqrt(P.snr_i * P.snr_k), ax)
            P[f'z{ax}_{arm}'] = P[f'd{ax}'] / np.sqrt(Vi + Vk - 2 * r * np.sqrt(Vi * Vk))
    P['sb'] = np.digitize(np.sqrt(P.snr_i * P.snr_k), SB) - 1
    for k_, s in P.groupby('sb'):
        if k_ < 0 or k_ >= len(SB) - 1 or len(s) < 500: continue
        rows.append(dict(snr_lo=SB[k_], snr_hi=SB[k_ + 1], n=len(s), **{f'sd_{ax}_{arm}': rs(s[f'z{ax}_{arm}']) for ax in 'xy' for arm in ('a1_indep', 'model')}))
    V = pd.DataFrame(rows); V.to_csv(OD / 'pairs_validation.csv', index=False); return V

if __name__ == '__main__':
    nn = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    fr = [dict(exp=h['EXP'], band=h['BAND'], mjd=h['MJD']) for h in (fits.getheader(p, 1) for p in sorted(glob.glob(str(AST / '*[0-9]p.fits')))) if 'MJD' in h]
    F = pd.DataFrame(fr); print(len(F), 'v3 frames', flush=True)
    if (OD / 'gaia_resid.parquet').exists(): D = pd.read_parquet(OD / 'gaia_resid.parquet')
    else:
        with ProcessPoolExecutor(NPROC) as ex:
            D = pd.concat([d for d in ex.map(gaia_rows, F.exp, chunksize=4) if d is not None], ignore_index=True)
        D = D[(D.rx.abs() < 300) & (D.ry.abs() < 300)].reset_index(drop=True); D.to_parquet(OD / 'gaia_resid.parquet', index=False)
    pd.set_option('display.width', 250)
    B, M = fit_scale(D); print(B.round(3).to_string(index=False), flush=True)
    Cb, NM = corr(D, M); print(Cb.round(3).to_string(index=False), flush=True); print(json.dumps({k: np.round(v, 3).tolist() for k, v in NM.items() if isinstance(v, list)}), flush=True)
    V = validate_pairs(F, nn, M, NM); print(V.round(3).to_string(index=False), flush=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].semilogx(B.snr_med, B.a, 'ko-', label='a(SNR) (half 0 fit)'); ax[0].semilogx(B.snr_med, B.sd_a1_half0, 'k:', label='pull sd with a = 1 (half 0)')
    ax[0].semilogx(B.snr_med, B.val_sd_x, 'C0s--', label='held-out half 1 pull sd RA'); ax[0].semilogx(B.snr_med, B.val_sd_y, 'C1^--', label='held-out half 1 pull sd Dec')
    ax[0].axhline(1, c='k', lw=0.5); ax[0].set_xlabel('SNR'); ax[0].set_title('single detections vs held-out Gaia'); ax[0].legend(fontsize=8)
    for c in CLS:
        s = Cb[Cb.cls == c]; ax[1].errorbar(s.snr_med, s.rho_y, s.rho_y_se, fmt='o-', ms=4, label=c)
    ax[1].set_xscale('log'); ax[1].axhline(0, c='k', lw=0.5); ax[1].set_xlabel('pair SNR'); ax[1].set_ylabel('robust correlation (Dec)'); ax[1].set_title('shared terms by time separation (held-out Gaia, same band)'); ax[1].legend(fontsize=8)
    mid = np.sqrt(V.snr_lo * V.snr_hi.clip(upper=3000))
    for col, st, lab in (('sd_x_a1_indep', 'k:', 'RA, a = 1, no shared terms'), ('sd_x_model', 'C0o-', 'RA, model'), ('sd_y_model', 'C1s-', 'Dec, model')):
        ax[2].semilogx(mid, V[col], st, label=lab)
    ax[2].axhline(1, c='k', lw=0.5); ax[2].set_xlabel('pair SNR'); ax[2].set_title('validation: same-night pairs of all point sources'); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OD / 'fig_err_model.png', dpi=120)
