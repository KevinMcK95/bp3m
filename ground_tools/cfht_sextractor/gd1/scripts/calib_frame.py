"""Per-frame astrometric calibration of a recipe catalogue onto Gaia DR3 at the frame epoch.

For every CCD: robust offset search + cubic match (val_common.gaia_match) on the Elixir-header ALPHA/DELTAWIN,
then a weighted, clipped cubic map (xi, eta) -> Gaia(xi, eta) fitted ONLY on the hash-selected 70 % of Gaia stars (fit_half, 70 %)
(5p/6p, RUWE < 1.4, excess-noise sig < 2, point-like, S/N > 10). The other 30 % is kept out of the fit for
validation. The map is applied to every source; WIN world covariances (deg^2 -> mas^2) are pushed through the map
Jacobian and inflated:  C = S^2 C_quoted + (floor_ccd^2 + fit_var_ccd) I,
  S = 0.95 (faint repeat-pair pull sigma measured in RESULTS.md),
  floor_ccd^2 = robust excess variance of the bright fit-star residuals over S^2 C_quoted + C_Gaia,
  fit_var_ccd = rms^2 * n_par / n_fit  (map uncertainty, ~ average over the CCD).
Differential chromatic refraction: a frame-wide linear colour term (kx, ky in mas per mag of Gaia BP-RP, reference
BP-RP = 1.0) is fitted from pass-1 residuals and removed before the final per-CCD cubic. Output positions are the
mapped MEASURED positions; the true position of a source with colour c is  pos + k (c - 1)  (applied in build_catalog).
Usage: python calib_frame.py <cat.ldac> <out.fits> [<more cat> <more out> ...]
"""
import sys, os, glob, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))   # cfht_sextractor/scripts of this checkout
from val_common import tangent, gaia_match, fit_poly, robust, DEG2MAS2
from ldac import read_ldac, ccd_headers
from astropy.table import Table

from gd1_common import G1      # $GROUND_WORK_ROOT/cfht_sextractor/gd1
S = 0.95
NPAR = 20  # cubic: 10 terms x 2 axes

def detan(xi, eta, ra0, dec0):
    xi, eta, ra0, dec0 = map(np.radians, (xi, eta, ra0, dec0))
    rho = np.hypot(xi, eta); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * np.sin(dec0) + np.where(rho > 0, eta * np.sin(c) * np.cos(dec0) / rho, 0))
        ra = ra0 + np.arctan2(xi * np.sin(c), rho * np.cos(dec0) * np.cos(c) - eta * np.sin(dec0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)

FIT_FRAC = 0.7

def fit_half(sid):
    """True for the ~70 % of Gaia sources used in the astrometric fits (the rest is held out for validation).
    DR3 source_ids are all even, so use a multiplicative hash (top 16 bits of sid * 0x9E3779B97F4A7C15 mod 2^64)."""
    with np.errstate(over='ignore'):
        h = (np.asarray(sid).astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(48)
    return h < np.uint64(int(FIT_FRAC * 65536))

def load_gaia():
    fs = sorted(glob.glob(f'{G1}/gaia/p*.csv'))
    g = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates('source_id').reset_index(drop=True)
    return g

def at_epoch(g, year, ra0, dec0):
    g = g.copy()
    dt = year - 2016.0
    has = g.astrometric_params_solved.values >= 31
    pmra = np.where(has, g.pmra, 0.0); pmdec = np.where(has, g.pmdec, 0.0)
    cosd = np.cos(np.radians(g.dec))
    g['xi'], g['eta'] = tangent((g.ra + pmra * dt / 3.6e6 / cosd).values, (g.dec + pmdec * dt / 3.6e6).values, ra0, dec0)
    sa, sd = g.ra_error.values, g.dec_error.values
    spa, spd = np.where(has, g.pmra_error, 0), np.where(has, g.pmdec_error, 0)
    c = lambda col: np.nan_to_num(g[col].values)
    g['cxx'] = sa ** 2 + 2 * dt * c('ra_pmra_corr') * sa * spa + dt ** 2 * spa ** 2
    g['cyy'] = sd ** 2 + 2 * dt * c('dec_pmdec_corr') * sd * spd + dt ** 2 * spd ** 2
    g['cxy'] = (c('ra_dec_corr') * sa * sd + dt * (c('ra_pmdec_corr') * sa * spd + c('dec_pmra_corr') * sd * spa)
                + dt ** 2 * c('pmra_pmdec_corr') * spa * spd)
    g['fitstar'] = has & (g.ruwe < 1.4) & (g.astrometric_excess_noise_sig < 2)
    return g

def calibrate(cat, out, gaia):
    D = read_ldac(cat)
    h = ccd_headers(cat)[0]
    mjd = float(h['MJD-OBS']); year = 2000 + (mjd - 51544.5) / 365.25
    band = str(h.get('FILTER', '?'))[0]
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
    XO, YO = np.full(len(D), np.nan), np.full(len(D), np.nan)
    C = np.full((len(D), 2, 2), np.nan)
    gcol = g.bp_rp.values
    def fit_sets():
        for k in np.unique(D.ccd.values):
            s = np.where(D.ccd.values == k)[0]
            gi = jj[s]
            fit = ok[s] & (D.SNR_WIN.values[s] > 10) & (np.abs(D.SPREAD_MODEL.values[s]) < 0.005)
            fit &= g.fitstar.values[np.clip(gi, 0, None)] & fit_half(g.source_id.values[np.clip(gi, 0, None)])
            fit &= np.isfinite(gcol[np.clip(gi, 0, None)])
            if fit.sum() >= 12:
                yield k, s, gi, fit
    # pass 1: plain cubic per CCD, pooled residuals vs Gaia BP-RP -> frame DCR colour term (mas per mag, ref 1.0)
    RX, RY, CC = [], [], []
    for k, s, gi, fit in fit_sets():
        sf, gf = s[fit], gi[fit]
        pred, _, keep = fit_poly(xi[sf], eta[sf], g.xi.values[gf], g.eta.values[gf], order=3 if len(sf) >= 25 else 2, clip=4.0, nclip=4)
        px, py = pred(xi[sf], eta[sf])
        RX.append(((g.xi.values[gf] - px) * 3.6e6)[keep]); RY.append(((g.eta.values[gf] - py) * 3.6e6)[keep]); CC.append(gcol[gf][keep])
    RX, RY, CC = map(np.concatenate, (RX, RY, CC)) if RX else (np.zeros(1),) * 3
    def rfit(c, r):
        m = np.abs(r - np.median(r)) < 5 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        return np.polyfit(c[m] - 1.0, r[m], 1)[0] if m.sum() > 50 else 0.0
    kx, ky = rfit(CC, RY * 0 + RX), rfit(CC, RY)
    qa = []
    # pass 2: cubic on colour-corrected CFHT positions (x_meas + k (c - 1) is what Gaia sees)
    for k, s, gi, fit in fit_sets():
        sf, gf = s[fit], gi[fit]
        cc_ = gcol[gf] - 1.0
        xs, es = xi[sf] + kx * cc_ / 3.6e6, eta[sf] + ky * cc_ / 3.6e6
        cg = (g.cxx.values[gf] + g.cyy.values[gf]) / 2
        ccq = (Cq[sf, 0, 0] + Cq[sf, 1, 1]) / 2 * S ** 2
        w = 1.0 / (ccq + cg + 3.0 ** 2)
        order = 3 if len(sf) >= 25 else 2   # quadratic fallback for sparse CCDs
        pred, jac, keep = fit_poly(xs, es, g.xi.values[gf], g.eta.values[gf], order=order, w=w, clip=4.0, nclip=4)
        px, py = pred(xi[s], eta[s]); J = jac(xi[s], eta[s])
        Ct = J @ (S ** 2 * Cq[s]) @ np.swapaxes(J, -1, -2)
        pfx, pfy = pred(xs, es)
        rx = (g.xi.values[gf] - pfx) * 3.6e6; ry = (g.eta.values[gf] - pfy) * 3.6e6
        snr = D.SNR_WIN.values[sf]
        br = keep & (snr > 50)
        if br.sum() < 10:
            br = keep
        ex = (1.4826 * np.median(np.abs(rx[br]))) ** 2 + (1.4826 * np.median(np.abs(ry[br]))) ** 2
        fitm = np.where(fit)[0][br]
        base = np.median(Ct[fitm, 0, 0] + Ct[fitm, 1, 1]) + np.median(g.cxx.values[gf][br] + g.cyy.values[gf][br])
        floor2 = max(0.0, (ex - base) / 2)
        rms2 = ex / 2
        fitvar = rms2 * (NPAR if order == 3 else 12) / keep.sum()
        Ct[:, 0, 0] += floor2 + fitvar; Ct[:, 1, 1] += floor2 + fitvar
        XO[s], YO[s], C[s] = px, py, Ct
        qa.append(dict(ccd=k, order=order, n_fit=int(keep.sum()), rms_bright_mas=np.sqrt(rms2), floor_mas=np.sqrt(floor2),
                       fit_sigma_mas=np.sqrt(fitvar)))
    m = np.isfinite(XO)
    ra, dec = detan(XO[m], YO[m], ra0, dec0)
    T = Table()
    T['ra'], T['dec'] = ra, dec
    T['cxx'], T['cyy'], T['cxy'] = C[m, 0, 0], C[m, 1, 1], C[m, 0, 1]
    for c in ['MAG_PSF', 'MAGERR_PSF', 'MAG_AUTO', 'MAGERR_AUTO', 'MAG_APER_2', 'MAGERR_APER_2', 'SPREAD_MODEL',
              'SPREADERR_MODEL', 'CLASS_STAR', 'FLAGS', 'SNR_WIN', 'FLUX_RADIUS']:
        T[c.lower()] = D[c].values[m].astype(np.float32 if c not in ('FLAGS',) else np.int16)
    T['ccd'] = D.ccd.values[m].astype(np.int16)
    T['gaia_id'] = gid[m].astype(np.int64)
    T.meta.update(EXP=os.path.basename(cat).split('.')[0], MJD=mjd, YEAR=year, BAND=band, RA0=ra0, DEC0=dec0, DCR_KX=kx, DCR_KY=ky,
                  AIRMASS=float(h.get('AIRMASS', np.nan)))
    T.write(out, overwrite=True)
    Q = pd.DataFrame(qa, columns=['ccd', 'order', 'n_fit', 'rms_bright_mas', 'floor_mas', 'fit_sigma_mas']); Q.insert(0, 'exp', T.meta['EXP']); Q['year'] = year; Q['band'] = band
    Q.to_csv(out.replace('.fits', '.qa.csv'), index=False)
    Q['dcr_kx'], Q['dcr_ky'], Q['airmass'] = kx, ky, T.meta['AIRMASS']
    print(f"{T.meta['EXP']} {band} {year:.2f} X={T.meta['AIRMASS']:.2f} DCR k=({kx:.1f},{ky:.1f}) mas/mag: {m.sum()} sources, {len(Q)} CCDs, median floor {Q.floor_mas.median():.2f} mas, "
          f"bright rms {Q.rms_bright_mas.median():.2f} mas", flush=True)

if __name__ == '__main__':
    gaia = load_gaia()
    a = sys.argv[1:]
    for cat, out in zip(a[::2], a[1::2]):
        if os.path.exists(out):
            continue
        calibrate(cat, out, gaia)
