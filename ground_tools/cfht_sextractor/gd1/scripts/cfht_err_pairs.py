#!/usr/bin/env python3
"""CFHT v3 error model, stage 2 (11-02): the inputs the per-detection covariance of astrom_v3 cannot carry by itself.
(A) Shared terms between a star's detections in DIFFERENT exposures (held-out Gaia stars: calib_frame.fit_half False, never in
    any map): per pair i != k of one star, excess e_ik = r_i r_k - Cov_Gaia(t_i, t_k) per sky axis (Gaia position + PM error
    propagated to both epochs, parallax ignored as in cfht_err_diag.py); expected 0 for independent detection errors.  Classes by
    |dMJD|: same night (< 0.3 d), 0.3-5 d, 5-60 d, 60-365 d, > 365 d; per magnitude bin; star-level means (pairs of one star are
    not independent) -> mean excess +- SE over stars, and the normalised rho = e / sqrt(v_i v_k).
(B) Faint centroid scale a(SNR): pairs of the SAME point source in two exposures of the same night and band with |d tan z| < 0.1
    (the shared night term and the DCR cancel to < 1 mas); var(d) per axis = a^2 (cen_i + cen_k) + floor2_i + floor2_k +
    vpred_i + vpred_k  ->  a^2 = (robust var(d) - sum(floor2 + vpred)) / sum(cen) per SNR bin (both detections in the bin).
    Pair half by a hash of the rounded position: half 0 fits, half 1 validates (pull sd of d with the fitted a).
Inputs astrom_v3/*.fits (v3 components).  Outputs calib_sdss/errpairs/: gaia_pairs.csv (A), scale_bins.csv + scale_model.json (B),
fig_err_pairs.png.  Usage: cfht_err_pairs.py [N_NIGHTS_B]"""
import sys, glob, os, json, zlib, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from astropy.io import fits
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame_v2 as C2, calib_full_v2 as F2
from calib_frame import fit_half
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; AST = G / 'astrom_v3'; OD = G / 'calib_sdss/errpairs'; OD.mkdir(parents=True, exist_ok=True); MAS = 3.6e6
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def gaia_rows(exp):
    p = AST / f'{exp}.fits'; h = fits.getheader(p, 1); q, b, kp = C2.header_dcr(h)
    t = Table.read(p).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0)]; t = t[~fit_half(t.gaia_id.values)]
    if not len(t): return None
    gaia = F2.gaia_near(h['RA0'], h['DEC0']).set_index('source_id'); gz_of = F2.ls_gz(gaia.reset_index(), h['RA0'], h['DEC0'])
    g = gaia.reindex(t.gaia_id.values)
    ok = np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4)
    gz = gz_of(t.gaia_id.values); ok &= np.isfinite(gz); t, g, gz = t[ok], g[ok], gz[ok]
    dt = h['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values)); cx, cy = C2.dcr_corr(gz, q, b, kp)
    e = lambda c: g[c].values
    return pd.DataFrame(dict(exp=exp, band=h['BAND'], mjd=h['MJD'], gid=t.gaia_id.values, dt=dt, mag=t.mag_psf.values, snr=t.snr_win.values,
                             rx=(t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + cx,
                             ry=(t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + cy,
                             vx=t.cxx.values, vy=t.cyy.values, sra=e('ra_error'), sde=e('dec_error'), spa=e('pmra_error'), spd=e('pmdec_error'),
                             cra=e('ra_pmra_corr'), cde=e('dec_pmdec_corr')))

def part_a(F):
    if os.environ.get('GD1_PAIRS_REUSE') == '1' and (OD / 'gaia_resid.parquet').exists():
        D = pd.read_parquet(OD / 'gaia_resid.parquet')
    else:
        with ProcessPoolExecutor(8) as ex:
            D = pd.concat([d for d in ex.map(gaia_rows, F.exp, chunksize=4) if d is not None], ignore_index=True)
        D = D[(D.rx.abs() < 300) & (D.ry.abs() < 300)]
        D.to_parquet(OD / 'gaia_resid.parquet', index=False)
    D = D.sort_values(['gid', 'mjd']).reset_index(drop=True); D['k'] = D.groupby('gid').cumcount(); n = D.groupby('gid').size()
    D = D[D.gid.isin(n[n >= 2].index)]
    # all within-star pairs (i < k) via a self-merge per star (stars have <= ~60 detections)
    P = D.merge(D, on='gid', suffixes=('_i', '_k')); P = P[P.k_i < P.k_k]
    P = P[P.exp_i != P.exp_k]
    gcx = P.sra_i ** 2 + (P.dt_i + P.dt_k) * P.cra_i * P.sra_i * P.spa_i + P.dt_i * P.dt_k * P.spa_i ** 2
    gcy = P.sde_i ** 2 + (P.dt_i + P.dt_k) * P.cde_i * P.sde_i * P.spd_i + P.dt_i * P.dt_k * P.spd_i ** 2
    P['ex'] = P.rx_i * P.rx_k - gcx; P['ey'] = P.ry_i * P.ry_k - gcy
    P['rhox'] = P.ex / np.sqrt(P.vx_i * P.vx_k); P['rhoy'] = P.ey / np.sqrt(P.vy_i * P.vy_k)
    dm = (P.mjd_k - P.mjd_i).abs()
    P['cls'] = pd.cut(dm, [-1, 0.3, 5, 60, 365, 1e5], labels=['same_night', '0.3-5d', '5-60d', '60-365d', '>365d'])
    SB = [5, 20, 50, 100, 200, 500, 1000, 1e5]; P['snr'] = np.sqrt(P.snr_i * P.snr_k)
    P['mb'] = pd.cut(P.snr, SB)                                                  # SNR bins (the build interpolates in SNR)
    P['same_band'] = P.band_i == P.band_k
    # 11-02: ROBUST covariance (the plain mean of r_i r_k was dominated by outliers the PM fit clips, giving rho > 1):
    # cov = [rv(r_i + r_k) - rv(r_i - r_k)] / 4 - median Cov_Gaia, rv = MAD^2; jackknife over 10 star groups (pairs of one star correlated)
    P['gcx'], P['gcy'] = gcx, gcy; P['jk'] = (P.gid.values // 7) % 10
    def rcov(s, ax):
        a, b_ = s[f'r{ax}_i'].values, s[f'r{ax}_k'].values
        return (rs(a + b_) ** 2 - rs(a - b_) ** 2) / 4 - np.median(s[f'gc{ax}'].values)
    rows = []
    for (c, mb, sb), s in P.groupby(['cls', 'mb', 'same_band'], observed=True):
        if s.gid.nunique() < 30: continue
        r_ = dict(cls=c, mag=str(mb), snr_med=float(s.snr.median()), same_band=sb, n_pairs=len(s), n_stars=s.gid.nunique())
        for ax in ('x', 'y'):
            v = rcov(s, ax); jk = np.array([rcov(s[s.jk != j], ax) for j in range(10)])
            vref = float(np.median(np.sqrt(s[f'v{ax}_i'].values * s[f'v{ax}_k'].values)))
            r_[f'e{ax}'] = v; r_[f'e{ax}_se'] = float(np.sqrt(9 / 10 * ((jk - jk.mean()) ** 2).sum())); r_[f'rho{ax}'] = v / vref
            r_[f'rho{ax}_se'] = r_[f'e{ax}_se'] / vref; r_[f'var_{ax}'] = (rs(s[f'r{ax}_i'].values) ** 2 + rs(s[f'r{ax}_k'].values) ** 2) / 2
        rows.append(r_)
    A = pd.DataFrame(rows); A.to_csv(OD / 'gaia_pairs.csv', index=False)
    # night-SPECIFIC term = same-night covariance minus the long-separation (> 365 d) level: a covariance common to all of a star's epochs
    # is absorbed by x0 (or is the Gaia reference's own error) and does not enter the PM; per SNR bin, same band
    sb_ = A[A.same_band].set_index(['cls', 'mag'])
    sn = A[(A.cls == 'same_night') & A.same_band].sort_values('snr_med'); far = sb_.xs('>365d', level='cls').reindex(sn.mag)
    sea = sb_.xs('5-60d', level='cls').reindex(sn.mag)
    # NESTED model (11-02): cov(same night) = far + tau_s^2 + tau_n^2, cov(5-60 d) = far + tau_s^2; far (> 365 d) is common to all epochs
    # (absorbed by x0, or the Gaia reference's own error) and stays out of the PM fit.  SNR bins with < 1000 stars are not used.
    ok = (sn.n_stars.values >= 1000) & np.isfinite(sea.ex.values) & np.isfinite(far.ex.values)
    sn, sea, far = sn[ok], sea[ok], far[ok]
    tn_x = np.clip(sn.ex.values - sea.ex.values, 0, None); tn_y = np.clip(sn.ey.values - sea.ey.values, 0, None)
    ts_x = np.clip(sea.ex.values - far.ex.values, 0, None); ts_y = np.clip(sea.ey.values - far.ey.values, 0, None)
    json.dump(dict(log_snr_knots=np.log10(sn.snr_med).tolist(), tau2_x=tn_x.tolist(), tau2_y=tn_y.tolist(), tau2s_x=ts_x.tolist(), tau2s_y=ts_y.tolist(),
                   same_night_x=sn.ex.tolist(), same_night_y=sn.ey.tolist(), far_x=far.ex.tolist(), far_y=far.ey.tolist(),
                   se_same_x=sn.ex_se.tolist(), se_same_y=sn.ey_se.tolist(), se_season_x=sea.ex_se.tolist(), se_season_y=sea.ey_se.tolist(),
                   note='nested shared terms (mas^2, robust, held-out Gaia, same band): tau2 = per star-night, tau2s = per star-season '
                        '(round(year)); both are inside the per-detection floor; far = common to all epochs (not in the PM fit)'),
              open(OD / 'night_model.json', 'w'), indent=1)
    return A

def night_pairs(args):
    """Same-night, same-band exposure pairs with |d tan z| < 0.1: matched point sources (both flags 0, |spread_model| < 0.005)."""
    exps, = args; T = []
    for e in exps:
        t = Table.read(AST / f'{e}.fits').to_pandas(); h = fits.getheader(AST / f'{e}.fits', 1)
        t = t[(t['flags'] == 0) & (t.spread_model.abs() < 0.005) & np.isfinite(t.cen_xx) & np.isfinite(t.ra) & np.isfinite(t.dec)
              & np.isfinite(t.floor2_x) & np.isfinite(t.vpred_x)]
        T.append((e, h['DCR_TANZ'], t))
    rows = []
    for i in range(len(T)):
        for k in range(i + 1, len(T)):
            (ei, zi, a), (ek, zk, b) = T[i], T[k]
            if abs(zi - zk) > 0.1 or not len(a) or not len(b): continue
            cosd = np.cos(np.radians(a.dec.values.mean()))
            u = np.c_[a.ra.values * cosd, a.dec.values]; v = np.c_[b.ra.values * cosd, b.dec.values]
            d, j = cKDTree(v).query(u, distance_upper_bound=0.3 / 3600); ok = np.isfinite(d); j = np.clip(j, 0, len(b) - 1)
            ai, bj = a[ok], b.iloc[j[ok]]
            rows.append(pd.DataFrame(dict(dx=(ai.ra.values - bj.ra.values) * cosd * MAS, dy=(ai.dec.values - bj.dec.values) * MAS,
                                          cen_x=ai.cen_xx.values + bj.cen_xx.values, cen_y=ai.cen_yy.values + bj.cen_yy.values,
                                          oth_x=ai.floor2_x.values + bj.floor2_x.values + ai.vpred_x.values + bj.vpred_x.values,
                                          oth_y=ai.floor2_y.values + bj.floor2_y.values + ai.vpred_y.values + bj.vpred_y.values,
                                          snr_i=ai.snr_win.values, snr_k=bj.snr_win.values, ra=ai.ra.values, dec=ai.dec.values)))
    return pd.concat(rows, ignore_index=True) if rows else None

def part_b(F, n_nights, NM):
    F = F.assign(night=np.floor(F.mjd).astype(int))
    grp = [g.exp.tolist() for _, g in F.groupby(['night', 'band']) if len(g) >= 2]
    rng = np.random.default_rng(1102); sel = rng.permutation(len(grp))[:n_nights]
    with ProcessPoolExecutor(8) as ex:
        P = pd.concat([d for d in ex.map(night_pairs, [(grp[i],) for i in sel]) if d is not None], ignore_index=True)
    P['half'] = [zlib.crc32(f'{a:.4f}{b:.4f}'.encode()) & 1 for a, b in zip(P.ra.values, P.dec.values)]
    SB = np.array([5, 10, 20, 30, 50, 100, 200, 500, 1e5])
    P['sb'] = np.digitize(np.sqrt(P.snr_i * P.snr_k), SB) - 1
    P = P[(np.digitize(P.snr_i, SB) == np.digitize(P.snr_k, SB)) & (P.sb >= 0) & (P.sb < len(SB) - 1)]
    # the floors contain the shared same-night covariance c_same (night + season + far), which cancels in a same-night difference:
    # var(d) = a^2 (cen_i + cen_k) + oth - 2 c_same(SNR)  (c_same from part A, robust, per axis)
    cs = lambda ax: np.interp(np.log10(np.sqrt(P.snr_i * P.snr_k)), NM['log_snr_knots'], NM[f'same_night_{ax}'])
    P['oth_x'] = P.oth_x - 2 * cs('x'); P['oth_y'] = P.oth_y - 2 * cs('y')
    rows = []
    for k_, s in P.groupby('sb'):
        f0 = s[s.half == 0]
        if len(f0) < 200: continue
        a2x = (rs(f0.dx) ** 2 - f0.oth_x.median()) / f0.cen_x.median(); a2y = (rs(f0.dy) ** 2 - f0.oth_y.median()) / f0.cen_y.median()
        ident = f0.cen_x.median() / (f0.cen_x.median() + f0.oth_x.median()) >= 0.5      # centroid term dominates: a identifiable
        a = float(np.sqrt(max((a2x + a2y) / 2, 0.01))) if ident else 1.0
        f1 = s[s.half == 1]
        zx = f1.dx / np.sqrt(a ** 2 * f1.cen_x + f1.oth_x); zy = f1.dy / np.sqrt(a ** 2 * f1.cen_y + f1.oth_y)
        zx1 = f1.dx / np.sqrt(f1.cen_x + f1.oth_x); zy1 = f1.dy / np.sqrt(f1.cen_y + f1.oth_y)
        rows.append(dict(snr_lo=SB[k_], snr_hi=SB[k_ + 1], snr_med=float(np.median(np.sqrt(s.snr_i * s.snr_k))), n_fit=len(f0), n_val=len(f1),
                         a_x=float(np.sqrt(max(a2x, 0))), a_y=float(np.sqrt(max(a2y, 0))), a=a,
                         val_pull_sd_x=rs(zx), val_pull_sd_y=rs(zy), val_pull_sd_x_a1=rs(zx1), val_pull_sd_y_a1=rs(zy1),
                         cen_frac=float(f0.cen_x.median() / (f0.cen_x.median() + f0.oth_x.median())), identifiable=bool(ident)))
    B = pd.DataFrame(rows); B.to_csv(OD / 'scale_bins.csv', index=False)
    json.dump(dict(log_snr_knots=np.log10(B.snr_med).tolist(), a=B.a.tolist(), note='a(SNR) on cen; interpolate in log10 SNR, constant beyond'),
              open(OD / 'scale_model.json', 'w'), indent=1)
    return B

if __name__ == '__main__':
    nn = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    fr = []
    for p in sorted(glob.glob(str(AST / '*p.fits'))):
        h = fits.getheader(p, 1)
        if 'MJD' in h: fr.append(dict(exp=h['EXP'], band=h['BAND'], mjd=h['MJD'], year=h['YEAR']))
    F = pd.DataFrame(fr); print(len(F), 'v3 frames', flush=True)
    A = part_a(F); pd.set_option('display.width', 250); print(A.round(3).to_string(index=False), flush=True)
    B = part_b(F, nn, json.load(open(OD / 'night_model.json'))); print(B.round(3).to_string(index=False), flush=True)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a_, (ax_, lab) in zip(ax[:2], (('ex', 'RA'), ('ey', 'Dec'))):
        for c, s in A[A.same_band].groupby('cls', observed=True):
            x = np.arange(len(s)); a_.errorbar(x + 0.08 * ['same_night', '0.3-5d', '5-60d', '60-365d', '>365d'].index(str(c)), s[ax_], s[ax_ + '_se'], fmt='o-', ms=4, label=str(c))
            a_.set_xticks(x, [f'{v:.0f}' for v in s.snr_med], rotation=30); a_.set_xlabel('pair SNR (median)')
        a_.axhline(0, c='k', lw=0.5); a_.set_ylabel('excess r_i r_k - Cov_Gaia (mas^2)'); a_.set_title(f'held-out Gaia stars, same-band pairs: {lab}'); a_.legend(fontsize=8)
    ax[2].semilogx(B.snr_med, B.a_x, 'o-', label='a (RA)'); ax[2].semilogx(B.snr_med, B.a_y, 's-', label='a (Dec)')
    ax[2].semilogx(B.snr_med, (B.val_pull_sd_x + B.val_pull_sd_y) / 2, 'k^--', label='held-out pair pull sd with a')
    ax[2].semilogx(B.snr_med, (B.val_pull_sd_x_a1 + B.val_pull_sd_y_a1) / 2, 'kv:', label='held-out pair pull sd, a = 1')
    ax[2].axhline(1, c='k', lw=0.5); ax[2].set_xlabel('SNR'); ax[2].set_title('centroid scale from same-night same-band pairs'); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OD / 'fig_err_pairs.png', dpi=120)
