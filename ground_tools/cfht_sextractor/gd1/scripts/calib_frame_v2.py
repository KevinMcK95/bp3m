"""Per-frame astrometric calibration v2 (10-27, LAB_NOTEBOOK §6ai; user: adopt the joint nonlinear DCR model with a precise
ground colour).  Identical to calib_frame.calibrate (LDAC cuts, Gaia DR3 at the frame epoch, gaia_match, fit_half 70 % fit
stars, per-CCD cubic/quadratic with the same weights and 4-sigma clipping, per-CCD floor + fit variance) EXCEPT the colour term:

  v1: frame-wide LINEAR (kx, ky) in Gaia BP-RP, measured from the residuals of a plain cubic fitted WITHOUT the colour term
      -> attenuated 30-50 % (the cubic absorbs part of the colour signal); BP-RP noisy at G > 19.
  v2: solved JOINTLY with the per-CCD polynomials (backfitting to convergence) in the PARALLACTIC frame of the exposure:
        along the parallactic direction (toward the zenith): piecewise-linear in LS DR10 OBSERVED g-z (knots KN, zero at
        C0 = 2.04, the median of the calibrators), with a weak second-difference penalty (sigma 3 mas per knot);
        perpendicular: linear slope.
      Colour = LS DR10 observed g-z (not dereddened: DCR follows the observed SED), matched to the Gaia star at 0.5";
      calibrators without an LS g-z are not used (~1 %).
  Held-out test (59 frames, diag_dcr_models.py): g 12.9 -> 8.9 mas, r 6.9 -> 6.5, i 6.6 -> 6.4 (bright, along parallactic);
  colour bias within +-1 mas.

Output positions are the mapped MEASURED positions (as v1); the true position of a source with colour c is pos + corr(c),
corr = dcr_corr(c, header) below (build_full v2 applies it with the source's own colour and propagates the colour error).
Header: DCR_MOD = 'N1gz', DCR_Q (parallactic angle, rad), DCR_TANZ, DCR_B0..B7 (spline values at KN, mas; B at C0 = 0),
DCR_KP (perpendicular slope, mas/mag), DCR_NCAL (calibrators with colour).  Usage: library (calib_full_v2.py)."""
import os, numpy as np, pandas as pd
from astropy.table import Table
import calib_frame as cf
from calib_frame import fit_half, at_epoch, detan, S, NPAR
from val_common import tangent, gaia_match, fit_poly, DEG2MAS2
from ldac import read_ldac, ccd_headers
MAS = 3.6e6
KN = np.array([0.27, 0.55, 0.85, 1.20, 2.04, 2.64, 3.23, 3.89]); C0 = 2.04; I0 = 4      # knots in LS observed g-z; zero at KN[I0]
SIG_D2 = 3.0
LAT, LON = np.radians(19.8255), -155.4690                                                   # CFHT

def par_angle(mjd, ra, dec):
    gmst = (280.46061837 + 360.98564736629 * (mjd - 51544.5)) % 360
    ha = np.radians(((gmst + LON - ra) + 180) % 360 - 180); d = np.radians(dec)
    q = np.arctan2(np.sin(ha), np.tan(LAT) * np.cos(d) - np.sin(d) * np.cos(ha))
    cz = np.sin(LAT) * np.sin(d) + np.cos(LAT) * np.cos(d) * np.cos(ha)
    return q, np.tan(np.arccos(np.clip(cz, -1, 1)))

def hat(c):
    """Piecewise-linear basis at KN (colours clipped to the knot range), all knots incl. C0 (n, len(KN))."""
    c = np.clip(np.asarray(c, float), KN[0], KN[-1]); B = np.zeros((len(c), len(KN)))
    j = np.clip(np.searchsorted(KN, c, side='right') - 1, 0, len(KN) - 2); t = (c - KN[j]) / (KN[j + 1] - KN[j])
    B[np.arange(len(c)), j] = 1 - t; B[np.arange(len(c)), j + 1] = t
    return B

def dcr_corr(c, q, b, kp):
    """corr(c) in (xi, eta) mas: along parallactic = hat(c) @ b (b[I0] = 0), perpendicular kp (c - C0)."""
    p = hat(c) @ b; s = kp * (np.clip(c, KN[0], KN[-1]) - C0)
    return p * np.sin(q) + s * np.cos(q), p * np.cos(q) - s * np.sin(q)

def dcr_dcorr(c, q, b, kp):
    """d corr / d c (mas/mag) per axis, for propagating the colour error (slope of the active segment; 0 outside the knots)."""
    c = np.asarray(c, float); j = np.clip(np.searchsorted(KN, c, side='right') - 1, 0, len(KN) - 2)
    dp = (b[j + 1] - b[j]) / (KN[j + 1] - KN[j]); inside = (c > KN[0]) & (c < KN[-1]); dp = np.where(inside, dp, 0.0); ds = np.where(inside, kp, 0.0)
    return dp * np.sin(q) + ds * np.cos(q), dp * np.cos(q) - ds * np.sin(q)

def header_dcr(h):
    if h.get('DCR_MOD') != 'N1gz': raise ValueError(f"frame {h.get('EXP')}: DCR_MOD {h.get('DCR_MOD')!r}, expected 'N1gz' (calib_frame_v2)")
    return float(h['DCR_Q']), np.array([float(h[f'DCR_B{i}']) for i in range(len(KN))]), float(h['DCR_KP'])

def fit_colour(c, rx, ry, q, w):
    """Weighted robust fit of corr(c) to residuals (mas): spline along par with 2nd-difference penalty, linear perp."""
    par = rx * np.sin(q) + ry * np.cos(q); perp = rx * np.cos(q) - ry * np.sin(q)
    H = np.delete(hat(c), I0, axis=1); nb = H.shape[1]
    A = np.c_[H, np.ones(len(c))]                                                   # + free offset (absorbed by the CCD maps)
    D2 = np.zeros((len(KN) - 2, len(KN)))
    for i in range(len(KN) - 2):                                                     # second differences on non-uniform knots
        h1, h2 = KN[i + 1] - KN[i], KN[i + 2] - KN[i + 1]; D2[i, i:i + 3] = [1 / h1, -(1 / h1 + 1 / h2), 1 / h2]
    P = np.delete(D2, I0, axis=1); P = np.c_[P, np.zeros(len(P))] / SIG_D2
    keep = np.ones(len(c), bool)
    for _ in range(3):
        Aw = A[keep] * np.sqrt(w[keep])[:, None]; yw = par[keep] * np.sqrt(w[keep])
        bp = np.linalg.lstsq(np.r_[Aw, P], np.r_[yw, np.zeros(len(P))], rcond=None)[0]
        r = par - A @ bp; s = 1.4826 * np.median(np.abs(r[keep])) + 1e-9; keep = np.abs(r) < 5 * s
    Aq = np.c_[np.clip(c, KN[0], KN[-1]) - C0, np.ones(len(c))]; m = keep
    bq = np.linalg.lstsq(Aq[m] * np.sqrt(w[m])[:, None], perp[m] * np.sqrt(w[m]), rcond=None)[0]
    b = np.insert(bp[:nb], I0, 0.0)
    return b, float(bq[0])

def calibrate(cat, out, gaia, gz_of):
    """gz_of: callable(source_id array) -> LS observed g-z (NaN where none)."""
    D = read_ldac(cat); h = ccd_headers(cat)[0]
    mjd = float(h['MJD-OBS']); year = 2000 + (mjd - 51544.5) / 365.25; band = str(h.get('FILTER', '?'))[0]
    ra0, dec0 = np.median(D.ALPHAWIN_J2000), np.median(D.DELTAWIN_J2000)
    sep = np.hypot((gaia.ra - ra0) * np.cos(np.radians(dec0)), gaia.dec - dec0)
    g = at_epoch(gaia[sep < 1.2].reset_index(drop=True), year, ra0, dec0)
    good = ((D.FLAGS <= 3) & (D.FLAGS_WEIGHT == 0) & (D.IMAFLAGS_ISO == 0) & (D.FLAGS_WIN == 0)
            & (D.ERRX2WIN_WORLD > 0) & (D.ERRY2WIN_WORLD > 0)).values
    D = D[good].reset_index(drop=True)
    xi, eta = tangent(D.ALPHAWIN_J2000.values, D.DELTAWIN_J2000.values, ra0, dec0)
    jj, ok, _, _ = gaia_match(D.ccd.values, xi, eta, D.SNR_WIN.values, g.xi.values, g.eta.values)
    gid = np.where(ok, g.source_id.values[np.clip(jj, 0, None)], -1)
    Cq = np.stack([np.stack([D.ERRX2WIN_WORLD, D.ERRXYWIN_WORLD], -1), np.stack([D.ERRXYWIN_WORLD, D.ERRY2WIN_WORLD], -1)], -2) * DEG2MAS2
    XO, YO = np.full(len(D), np.nan), np.full(len(D), np.nan); C = np.full((len(D), 2, 2), np.nan)
    gcol = gz_of(g.source_id.values)
    q, tz = par_angle(mjd + float(h.get('EXPTIME', 0)) / 2 / 86400, ra0, dec0)
    sets = []
    for k in np.unique(D.ccd.values):
        s = np.where(D.ccd.values == k)[0]; gi = jj[s]; gic = np.clip(gi, 0, None)
        fit = ok[s] & (D.SNR_WIN.values[s] > 10) & (np.abs(D.SPREAD_MODEL.values[s]) < 0.005)
        fit &= g.fitstar.values[gic] & fit_half(g.source_id.values[gic]) & np.isfinite(gcol[gic])
        if fit.sum() >= 12: sets.append((k, s, gi, fit))
    b = np.zeros(len(KN)); kp = 0.0; it = -1; ncal = 0
    # joint fit (a frame with no CCD of >= 12 coloured calibrators writes an empty table, as v1 does for unmatched frames): backfitting between the per-CCD polynomials (on colour-corrected positions) and the frame colour function
    for it in range(8 if sets else 0):
        RX, RY, CC, WW = [], [], [], []
        for k, s, gi, fit in sets:
            sf, gf = s[fit], gi[fit]; cx, cy = dcr_corr(gcol[gf], q, b, kp)
            xs, es = xi[sf] + cx / MAS, eta[sf] + cy / MAS
            w = 1.0 / ((Cq[sf, 0, 0] + Cq[sf, 1, 1]) / 2 * S ** 2 + (g.cxx.values[gf] + g.cyy.values[gf]) / 2 + 3.0 ** 2)
            pred, _, keep = fit_poly(xs, es, g.xi.values[gf], g.eta.values[gf], order=3 if len(sf) >= 25 else 2, w=w, clip=4.0, nclip=4)
            px, py = pred(xs, es)
            RX.append(((g.xi.values[gf] - px) * MAS + cx)[keep]); RY.append(((g.eta.values[gf] - py) * MAS + cy)[keep])
            CC.append(gcol[gf][keep]); WW.append(w[keep])
        RX, RY, CC, WW = map(np.concatenate, (RX, RY, CC, WW))
        b_new, kp_new = fit_colour(CC, RX, RY, q, WW)
        conv = np.max(np.abs(b_new - b)) < 0.05 and abs(kp_new - kp) < 0.05
        b, kp = b_new, kp_new
        if conv and it >= 2: break
        ncal = len(CC)
    qa = []
    for k, s, gi, fit in sets:                    # final pass: v1 pass 2 with the converged colour function
        sf, gf = s[fit], gi[fit]; cx, cy = dcr_corr(gcol[gf], q, b, kp)
        xs, es = xi[sf] + cx / MAS, eta[sf] + cy / MAS
        cg = (g.cxx.values[gf] + g.cyy.values[gf]) / 2; ccq = (Cq[sf, 0, 0] + Cq[sf, 1, 1]) / 2 * S ** 2
        w = 1.0 / (ccq + cg + 3.0 ** 2); order = 3 if len(sf) >= 25 else 2
        pred, jac, keep = fit_poly(xs, es, g.xi.values[gf], g.eta.values[gf], order=order, w=w, clip=4.0, nclip=4)
        px, py = pred(xi[s], eta[s]); J = jac(xi[s], eta[s])
        Ct = J @ (S ** 2 * Cq[s]) @ np.swapaxes(J, -1, -2)
        pfx, pfy = pred(xs, es); rx = (g.xi.values[gf] - pfx) * MAS; ry = (g.eta.values[gf] - pfy) * MAS
        br = keep & (D.SNR_WIN.values[sf] > 50)
        if br.sum() < 10: br = keep
        ex = (1.4826 * np.median(np.abs(rx[br]))) ** 2 + (1.4826 * np.median(np.abs(ry[br]))) ** 2
        fitm = np.where(fit)[0][br]
        base = np.median(Ct[fitm, 0, 0] + Ct[fitm, 1, 1]) + np.median(g.cxx.values[gf][br] + g.cyy.values[gf][br])
        floor2 = max(0.0, (ex - base) / 2); rms2 = ex / 2; fitvar = rms2 * (NPAR if order == 3 else 12) / keep.sum()
        Ct[:, 0, 0] += floor2 + fitvar; Ct[:, 1, 1] += floor2 + fitvar
        XO[s], YO[s], C[s] = px, py, Ct
        qa.append(dict(ccd=k, order=order, n_fit=int(keep.sum()), rms_bright_mas=np.sqrt(rms2), floor_mas=np.sqrt(floor2), fit_sigma_mas=np.sqrt(fitvar)))
    m = np.isfinite(XO); ra, dec = detan(XO[m], YO[m], ra0, dec0)
    T = Table(); T['ra'], T['dec'] = ra, dec; T['cxx'], T['cyy'], T['cxy'] = C[m, 0, 0], C[m, 1, 1], C[m, 0, 1]
    for c in ['MAG_PSF', 'MAGERR_PSF', 'MAG_AUTO', 'MAGERR_AUTO', 'MAG_APER_2', 'MAGERR_APER_2', 'SPREAD_MODEL',
              'SPREADERR_MODEL', 'CLASS_STAR', 'FLAGS', 'SNR_WIN', 'FLUX_RADIUS']:
        T[c.lower()] = D[c].values[m].astype(np.float32 if c not in ('FLAGS',) else np.int16)
    T['ccd'] = D.ccd.values[m].astype(np.int16); T['gaia_id'] = gid[m].astype(np.int64)
    T.meta.update(EXP=os.path.basename(cat).split('.')[0], MJD=mjd, YEAR=year, BAND=band, RA0=ra0, DEC0=dec0,
                  AIRMASS=float(h.get('AIRMASS', np.nan)), DCR_MOD='N1gz', DCR_Q=float(q), DCR_TANZ=float(tz), DCR_KP=kp, DCR_NCAL=int(ncal),
                  DCR_ITER=it + 1, **{f'DCR_B{i}': float(v) for i, v in enumerate(b)})
    T.write(out, overwrite=True)
    Q = pd.DataFrame(qa, columns=['ccd', 'order', 'n_fit', 'rms_bright_mas', 'floor_mas', 'fit_sigma_mas']); Q.insert(0, 'exp', T.meta['EXP']); Q['year'] = year; Q['band'] = band
    Q['dcr_tanz'], Q['dcr_kp'], Q['airmass'] = tz, kp, T.meta['AIRMASS']
    for i, v in enumerate(b): Q[f'dcr_b{i}'] = v
    Q.to_csv(out.replace('.fits', '.qa.csv'), index=False)
    print(f"{T.meta['EXP']} {band} {year:.2f} X={T.meta['AIRMASS']:.2f} tanz={tz:.2f} DCR(par, g-z {KN[1]:.2f}/{KN[3]:.2f}/{KN[6]:.2f}) = "
          f"{b[1]:.1f}/{b[3]:.1f}/{b[6]:.1f} mas, perp {kp:.1f} mas/mag, {ncal} cal, {it + 1} it: {m.sum()} sources, {len(Q)} CCDs, "
          f"median floor {Q.floor_mas.median():.2f} mas, bright rms {Q.rms_bright_mas.median():.2f} mas", flush=True)
