"""CFHT DCR / colour-model comparison (10-27; user: explore colour-based corrections).  Re-runs the frame calibration of
calib_frame.calibrate (same LDAC cuts, Gaia at the frame epoch, gaia_match, fit_half 70 % fit stars, per-CCD cubic with the same
weights and clipping) with alternative colour models, and scores each on the 30 % HELD-OUT Gaia stars:
  L0  production: pass-1 plain cubic, frame linear slope (kx, ky) from its residuals, pass-2 cubic on corrected positions
  L1  joint linear: per-CCD cubics and the frame (kx, ky) solved together (backfitting to convergence)
  N1  joint nonlinear: along the parallactic direction a piecewise-linear function of BP-RP (knots 0.3 0.7 1.0 1.4 2.0 3.5,
      zero at 1.0), perpendicular a linear slope; per frame, solved jointly with the cubics
Positions: true = measured + corr(c); parallactic angle q and tan z at mid-exposure (CFHT site).  Output
calib_sdss/dcr_models_{stars,frames}.csv, fig_dcr_models.png.  Usage: diag_dcr_models.py [n_frames_per_band]
v2 (10-27, user: BP-RP is noisy for faint stars): colour source per run -- bprp (Gaia BP-RP), grp (Gaia G-RP), lsgr / lsgz
(Legacy Surveys DR10 OBSERVED g-r / g-z, i.e. not dereddened: DCR follows the observed SED; matched to Gaia within 0.5").
Spline knots = the 2/15/35/50/65/85/98 % quantiles of the frame's fit-star colours, zero at the median.  Every model scores
the same held-out stars (those with all colours), binned in LS g-z.  v1 = diag_dcr_models_v1.py (BP-RP only)."""
import sys, glob, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame as cf
from calib_frame import fit_half, at_epoch
from val_common import tangent, gaia_match, fit_poly, DEG2MAS2
from ldac import read_ldac, ccd_headers
from diag_turbulence import gaia_near
from diag_colour import par_angle
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; Q = G / 'calib_sdss'; MAS = 3.6e6
QK = [2, 15, 35, 50, 65, 85, 98]
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def hat(c, KN):
    c = np.clip(c, KN[0], KN[-1]); B = np.zeros((len(c), len(KN)))
    for j in range(len(KN)):
        if j > 0:
            m = (c >= KN[j - 1]) & (c <= KN[j]); B[m, j] = (c[m] - KN[j - 1]) / (KN[j] - KN[j - 1])
        if j < len(KN) - 1:
            m = (c >= KN[j]) & (c < KN[j + 1]); B[m, j] = (KN[j + 1] - c[m]) / (KN[j + 1] - KN[j])
    return np.delete(B, 3, axis=1)          # drop the median knot: function is 0 at the median colour

def colour_fit(model, c, rx, ry, q, KN):
    """Fit corr(c) to the residuals (mas); returns function corr(c) -> (cx, cy)."""
    m = np.isfinite(c) & np.isfinite(rx)
    def rob(A, y):
        k = np.abs(y - np.median(y)) < 5 * mad(y) + 1e-9
        for _ in range(2):
            b = np.linalg.lstsq(A[k], y[k], rcond=None)[0]; r = y - A @ b; k = np.abs(r) < 5 * mad(r[k]) + 1e-9
        return b
    if model in ('L0', 'L1'):
        c0 = KN[3]; A = np.c_[c[m] - c0, np.ones(m.sum())]; bx = rob(A, rx[m]); by = rob(A, ry[m])
        return lambda cc: (bx[0] * (cc - c0), by[0] * (cc - c0)), dict(kx=bx[0], ky=by[0])
    par = rx * np.sin(q) + ry * np.cos(q); perp = rx * np.cos(q) - ry * np.sin(q)
    Ap = np.c_[hat(c[m], KN), np.ones(m.sum())]; bp = rob(Ap, par[m])
    Aq = np.c_[c[m] - KN[3], np.ones(m.sum())]; bq = rob(Aq, perp[m])
    def f(cc):
        p = hat(cc, KN) @ bp[:-1]; s = bq[0] * (cc - KN[3])
        return p * np.sin(q) + s * np.cos(q), p * np.cos(q) - s * np.sin(q)
    return f, dict(spline=bp[:-1].tolist(), k_perp=bq[0])

def ls_colours(ra0, dec0, ra, dec):
    """LS DR10 observed g-r, g-z at Gaia positions (0.5")."""
    from scipy.spatial import cKDTree
    hw = 0.8 / np.cos(np.radians(dec0)); fs = []
    for f in glob.glob(str(G / 'external/ls_dr10/tile_*.parquet')):
        a, b = map(float, Path(f).stem.split('_')[1:3])
        if ra0 - hw - 0.5 <= a <= ra0 + hw and dec0 - 1.3 <= b <= dec0 + 0.8: fs.append(f)
    L = pd.concat([pd.read_parquet(f, columns=['ra', 'dec', 'flux_g', 'flux_r', 'flux_z']) for f in fs], ignore_index=True)
    u = lambda r_, d_: np.c_[np.cos(np.radians(d_)) * np.cos(np.radians(r_)), np.cos(np.radians(d_)) * np.sin(np.radians(r_)), np.sin(np.radians(d_))]
    d, j = cKDTree(u(L.ra.values, L.dec.values)).query(u(ra, dec), distance_upper_bound=2 * np.sin(np.radians(0.5 / 3600) / 2))
    ok = np.isfinite(d); j = np.clip(j, 0, len(L) - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        gr = np.where(ok, -2.5 * np.log10(L.flux_g.values[j] / L.flux_r.values[j]), np.nan)
        gz = np.where(ok, -2.5 * np.log10(L.flux_g.values[j] / L.flux_z.values[j]), np.nan)
    gr[~np.isfinite(gr)] = np.nan; gz[~np.isfinite(gz)] = np.nan
    return gr, gz

def run(cat, model, csrc='bprp'):
    D = read_ldac(cat); h = ccd_headers(cat)[0]
    mjd = float(h['MJD-OBS']); year = 2000 + (mjd - 51544.5) / 365.25; band = str(h.get('FILTER', '?'))[0]
    ra0, dec0 = np.median(D.ALPHAWIN_J2000), np.median(D.DELTAWIN_J2000)
    gaia = gaia_near(ra0, dec0)
    sep = np.hypot((gaia.ra - ra0) * np.cos(np.radians(dec0)), gaia.dec - dec0)
    g = at_epoch(gaia[sep < 1.2].reset_index(drop=True), year, ra0, dec0)
    good = ((D.FLAGS <= 3) & (D.FLAGS_WEIGHT == 0) & (D.IMAFLAGS_ISO == 0) & (D.FLAGS_WIN == 0) & (D.ERRX2WIN_WORLD > 0) & (D.ERRY2WIN_WORLD > 0)).values
    D = D[good].reset_index(drop=True)
    xi, eta = tangent(D.ALPHAWIN_J2000.values, D.DELTAWIN_J2000.values, ra0, dec0)
    jj, ok, _, _ = gaia_match(D.ccd.values, xi, eta, D.SNR_WIN.values, g.xi.values, g.eta.values)
    Cq = (D.ERRX2WIN_WORLD.values + D.ERRY2WIN_WORLD.values) / 2 * DEG2MAS2
    gi = np.clip(jj, 0, None)
    gr, gz = ls_colours(ra0, dec0, g.ra.values, g.dec.values)
    cols = dict(bprp=g.bp_rp.values, grp=(g.phot_g_mean_mag - g.phot_rp_mean_mag).values, lsgr=gr, lsgz=gz)
    allc = np.all([np.isfinite(v[gi]) for v in cols.values()], axis=0)
    gcol = cols[csrc][gi]; gzs = gz[gi]
    q, ha, tz = par_angle(mjd + float(h.get('EXPTIME', 0)) / 2 / 86400, ra0, dec0)
    base = ok & allc & g.fitstar.values[gi] & (D.SNR_WIN.values > 10) & (np.abs(D.SPREAD_MODEL.values) < 0.005)
    fitm = base & fit_half(g.source_id.values[gi]); hold = base & ~fit_half(g.source_id.values[gi])
    ccds = [k for k in np.unique(D.ccd.values) if (fitm & (D.ccd.values == k)).sum() >= 12]
    KN = np.percentile(gcol[fitm], QK)
    corr = lambda cc: (np.zeros(len(cc)), np.zeros(len(cc))); par = {}
    n_it = 1 if model == 'L0' else 8
    for it in range(n_it + 1):
        RX = np.full(len(D), np.nan); RY = np.full(len(D), np.nan); preds = {}
        for k in ccds:
            s = np.where((D.ccd.values == k) & fitm)[0]; cx, cy = corr(gcol[s])
            xs, es = xi[s] + cx / MAS, eta[s] + cy / MAS
            w = 1.0 / (S2 * Cq[s] + (g.cxx.values[gi[s]] + g.cyy.values[gi[s]]) / 2 + 9.0)
            order = 3 if len(s) >= 25 else 2
            pred, _, keep = fit_poly(xs, es, g.xi.values[gi[s]], g.eta.values[gi[s]], order=order, w=w if it > 0 or model != 'L0' else None, clip=4.0, nclip=4)
            preds[k] = pred; px, py = pred(xs, es)
            RX[s[keep]] = (g.xi.values[gi[s[keep]]] - px[keep]) * MAS; RY[s[keep]] = (g.eta.values[gi[s[keep]]] - py[keep]) * MAS
        if it == n_it: break
        m = np.isfinite(RX); c0x, c0y = corr(gcol[m]) if it > 0 else (np.zeros(m.sum()), np.zeros(m.sum()))
        if model == 'L0':
            f, par = colour_fit('L0', gcol[m], RX[m], RY[m], q, KN)       # residual slope of the plain cubic (production)
        else:
            f, par = colour_fit(model, gcol[m], RX[m] + c0x, RY[m] + c0y, q, KN)
        corr = f
    # held-out scoring
    rows = []
    for k in ccds:
        s = np.where((D.ccd.values == k) & hold)[0]
        if not len(s): continue
        cx, cy = corr(gcol[s]); px, py = preds[k](xi[s] + cx / MAS, eta[s] + cy / MAS)
        rx = (g.xi.values[gi[s]] - px) * MAS; ry = (g.eta.values[gi[s]] - py) * MAS
        rows.append(pd.DataFrame(dict(rx=rx, ry=ry, c=gcol[s], gz=gzs[s], bprp=cols['bprp'][gi[s]], G=g.phot_g_mean_mag.values[gi[s]],
                                      mag=D.MAG_PSF.values[s], snr=D.SNR_WIN.values[s])))
    R = pd.concat(rows, ignore_index=True); R['par'] = R.rx * np.sin(q) + R.ry * np.cos(q); R['perp'] = R.rx * np.cos(q) - R.ry * np.sin(q)
    R = R.assign(exp=os.path.basename(cat).split('.')[0], band=band, year=year, tanz=tz, model=model, csrc=csrc)
    return R, dict(exp=R.exp.iloc[0], band=band, year=year, tanz=tz, q=np.degrees(q), model=model, csrc=csrc, n_fit=int(fitm.sum()), n_hold=len(R), **{k_: str(v) for k_, v in par.items()})

S2 = cf.S ** 2

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    F = pd.read_csv(G / 'full/frames.csv'); rng = np.random.default_rng(1027)
    F = pd.concat([g.sample(min(n, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in F.groupby('band')])
    stars, frames = [], []
    for r in F.itertuples():
        cats = glob.glob(str(G / f'out/*/{r.exp}.cat.ldac'))
        if not cats: print('no LDAC for', r.exp, flush=True); continue
        for model, csrc in (('L0', 'bprp'), ('L1', 'bprp'), ('N1', 'bprp'), ('N1', 'grp'), ('N1', 'lsgr'), ('N1', 'lsgz'), ('L1', 'lsgz')):
            try:
                R, info = run(cats[0], model, csrc); stars.append(R); frames.append(info)
            except Exception as ex:
                print(r.exp, model, 'FAILED', str(ex)[:100], flush=True)
        print(f'{r.exp} {r.band} done', flush=True)
    S = pd.concat(stars, ignore_index=True); S.to_csv(Q / 'dcr_models_stars.csv', index=False); pd.DataFrame(frames).to_csv(Q / 'dcr_models_frames.csv', index=False)
    S = S[(np.abs(S.rx) < 300) & (np.abs(S.ry) < 300)]
    out = []
    for (b, m, cs_), s in S.groupby(['band', 'model', 'csrc']):
        br = s[s.snr > 50]; fa = s[s.G > 19.5]
        out.append(dict(band=b, model=m, csrc=cs_, n=len(s), mad_par_bright=mad(br.par), mad_par_G195=mad(fa.par), mad_par=mad(s.par), mad_perp=mad(s.perp),
                        **{f'par_gz{lo}-{hi}': np.median(s.par[(s.gz >= lo) & (s.gz < hi)]) for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 2.6), (2.6, 4.5))},
                        **{f'faint_par_gz{lo}-{hi}': np.median(fa.par[(fa.gz >= lo) & (fa.gz < hi)]) for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, 2.6))}))
    O = pd.DataFrame(out); O.to_csv(Q / 'dcr_models_scores.csv', index=False); pd.set_option('display.width', 250); print(O.round(2).to_string(index=False))
