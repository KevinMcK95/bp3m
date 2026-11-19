"""Rubin DP2 single-visit astrometry: residuals against Gaia DR3 for an error-model / chromatic-trend exploration (user 10-30).

Per field (ground_to_gaia_xmatch field directory: table_dp2.<f>-data.{fits,tbl}, -VisitDetector.tbl, Gaia/<..>_gaia.csv):
  * DP2 Source rows: clean (no sky sources, no invalidPsfFlag / centroid_flag_badError, finite errors), point-like (extendedness == 0).
  * Gaia DR3 calibrators: 5p/6p, RUWE < 1.4, excess-noise sig < 2; propagated to each visit epoch with the full 5x5 catalogue
    covariance (pm and parallax; Earth barycentric position from astropy), matched within 0.25".
  * Per image (visit x detector): gnomonic plane at the detector centre (mas); weighted 6p affine src -> Gaia (iterative 4 sigma clip,
    >= 15 stars); residual r = A(src) - gaia; variance V = C_src + C_gaia (Rubin quoted covariance + propagated Gaia covariance) and
    the exact weighted-LS leverage h of each star (var(r) = V (1 - h) per axis to first order).
  * Geometry per visit: zenith distance (VisitDetector), parallactic angle q from the site (Rubin, Cerro Pachon) and the hour angle at
    expMidptMJD; residual components along / across the direction to the zenith (r_par = r . (sin q, cos q) in (east, north)).
  * Residual in the DETECTOR frame (r_dx, r_dy along pixel x / y) from the local pixel -> sky Jacobian of the DP2 WCS (fit per image).
Also writes all clean point sources with their per-image-corrected positions (for the Gaia-free repeatability test, rubin_repeat.py).
Output: calib_explore/<field>/resid.parquet, sources.parquet, images.parquet.  Usage: rubin_resid.py <field> [<field> ...]"""
import sys, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent)); from gt_paths import data_root, guard_output
R = data_root('Rubin', 'LSST'); OUT = R / 'calib_explore'   # read-only inputs ($GROUND_DATA_ROOT); writes are guarded
LAT, LON = np.radians(-30.2446), -70.7494                        # Rubin (Cerro Pachon), deg east
MAS = 3.6e6
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)


def gnom(ra, dec, ra0, dec0):
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return np.degrees(np.cos(d) * np.sin(a - a0) / c) * MAS, np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c) * MAS


def load_sources(f):
    p = [q for q in glob.glob(str(R / f / f'table_dp2.{f}-data.*')) if q.endswith(('.fits', '.tbl'))][0]
    T = Table.read(p, format='fits' if p.endswith('.fits') else 'ascii.ipac')
    cols = ['x', 'y', 'ra', 'dec', 'raErr', 'decErr', 'ra_dec_Cov', 'calibFlux', 'calibFluxErr', 'extendedness', 'invalidPsfFlag',
            'centroid_flag_badError', 'sky_source', 'visit', 'detector', 'band', 'sourceId']
    S = T[cols].to_pandas()
    for c in ('band',):
        if S[c].dtype == object: S[c] = S[c].astype(str).str.strip()
    ok = (~S.sky_source.astype(bool)) & (~S.invalidPsfFlag.astype(bool)) & (~S.centroid_flag_badError.astype(bool)) \
         & np.isfinite(S.raErr) & np.isfinite(S.decErr) & (S.raErr > 0) & (S.decErr > 0) & (S.calibFlux > 0)
    S = S[ok].reset_index(drop=True)
    S['mag'] = -2.5 * np.log10(S.calibFlux) + 31.4; S['magerr'] = 1.0857 * S.calibFluxErr / S.calibFlux
    S['cxx'] = (S.raErr * MAS) ** 2; S['cyy'] = (S.decErr * MAS) ** 2; S['cxy'] = np.nan_to_num(S.ra_dec_Cov) * MAS ** 2
    S['point'] = (S.extendedness == 0)
    return S


def load_vd(f):
    V = Table.read(str(R / f / f'table_dp2.{f}-VisitDetector.tbl'), format='ascii.ipac').to_pandas()
    V['band'] = V.band.astype(str).str.strip()
    return V.rename(columns={'visitId': 'visit'})[['visit', 'detector', 'band', 'ra', 'dec', 'zenithDistance', 'skyRotation', 'seeing', 'expMidptMJD', 'psfSigma']]


def load_gaia(f):
    g = [q for q in glob.glob(str(R / f / 'Gaia' / '**' / '*_gaia.csv'), recursive=True)][0]
    G = pd.read_csv(g)
    G = G[G.astrometric_params_solved.isin([31, 95]) & (G.ruwe < 1.4) & (G.astrometric_excess_noise_sig < 2) & np.isfinite(G.pmra)].reset_index(drop=True)
    return G


def gaia_at(G, mjd):
    """Gaia positions (deg) and 2x2 covariance (mas^2, (ra*, dec)) at mjd, full 5p propagation."""
    dt = (mjd - 57388.0) / 365.25
    X, Y, Z = get_body_barycentric('earth', Time(mjd, format='mjd', scale='tdb')).xyz.to_value('AU')
    a, d = np.radians(G.ra.values), np.radians(G.dec.values)
    Pa = X * np.sin(a) - Y * np.cos(a); Pd = X * np.cos(a) * np.sin(d) + Y * np.sin(a) * np.sin(d) - Z * np.cos(d)
    dra = G.pmra.values * dt + G.parallax.values * Pa; ddec = G.pmdec.values * dt + G.parallax.values * Pd
    ra = G.ra.values + dra / MAS / np.cos(d); dec = G.dec.values + ddec / MAS
    s = np.c_[G.ra_error, G.dec_error, G.parallax_error, G.pmra_error, G.pmdec_error].astype(float)
    nm = ['ra', 'dec', 'parallax', 'pmra', 'pmdec']; Rm = np.tile(np.eye(5), (len(G), 1, 1))
    for i in range(5):
        for j in range(i + 1, 5):
            c = f'{nm[i]}_{nm[j]}_corr'; Rm[:, i, j] = Rm[:, j, i] = G[c].values
    C5 = Rm * s[:, :, None] * s[:, None, :]
    J = np.zeros((len(G), 2, 5)); J[:, 0, 0] = 1; J[:, 1, 1] = 1; J[:, 0, 2] = Pa; J[:, 1, 2] = Pd; J[:, 0, 3] = dt; J[:, 1, 4] = dt
    return ra, dec, np.einsum('nij,njk,nlk->nil', J, C5, J)


def parallactic(ra, dec, mjd):
    lst = Time(mjd, format='mjd', scale='utc').sidereal_time('apparent', longitude=LON).deg
    H = np.radians(lst - ra); d = np.radians(dec)
    return np.arctan2(np.sin(H), np.tan(LAT) * np.cos(d) - np.sin(d) * np.cos(H)), np.degrees(H) / 15


def wls_affine(xs, ys, xg, yg, w):
    """Weighted 6p fit (xs, ys) -> (xg, yg) per axis with weights w (n, 2): coefficients, residuals and leverage per axis."""
    M = np.c_[np.ones_like(xs), xs / 1e6, ys / 1e6]
    out = []
    for k, t in enumerate((xg, yg)):
        W = w[:, k]; A = M * np.sqrt(W)[:, None]; b = t * np.sqrt(W)
        q, r_ = np.linalg.qr(A); coef = np.linalg.solve(r_, q.T @ b); h = np.sum(q ** 2, 1)
        out.append((coef, t - M @ coef, h))
    return out


def run(f):
    t0 = time.time(); od = guard_output(OUT / f); od.mkdir(parents=True, exist_ok=True)
    S = load_sources(f); V = load_vd(f); G = load_gaia(f)
    log(f'{f}: {len(S)} clean sources ({int(S.point.sum())} point), {len(V)} visit-detectors, {len(G)} Gaia calibrators')
    S = S.merge(V[['visit', 'detector', 'ra', 'dec', 'zenithDistance', 'skyRotation', 'seeing', 'expMidptMJD']].rename(columns={'ra': 'ra_c', 'dec': 'dec_c'}),
                on=['visit', 'detector'], how='left', validate='many_to_one')
    if S.ra_c.isna().any(): raise RuntimeError(f'{f}: {int(S.ra_c.isna().sum())} sources without VisitDetector metadata')
    rows, imgs, srcs = [], [], []
    for (vis, det), s in S.groupby(['visit', 'detector'], sort=False):
        mjd = float(s.expMidptMJD.iloc[0]); ra0, de0 = float(s.ra_c.iloc[0]), float(s.dec_c.iloc[0])
        gra, gde, gC = gaia_at(G, mjd)
        sel = (np.abs(gde - de0) < 0.25) & (np.abs((gra - ra0) * np.cos(np.radians(de0))) < 0.25)
        if sel.sum() < 15: continue
        gx, gy = gnom(gra[sel], gde[sel], ra0, de0); gCs = gC[sel]
        sx, sy = gnom(s.ra.values, s.dec.values, ra0, de0)
        dd, jj = cKDTree(np.c_[gx, gy]).query(np.c_[sx, sy], distance_upper_bound=250.0)
        m = np.isfinite(dd) & s.point.values
        if m.sum() < 15: continue
        # unique: keep the nearest source per Gaia star
        o = np.argsort(dd); first = np.zeros(len(dd), bool); seen = set()
        for i in o[np.isfinite(dd[o])]:
            if jj[i] not in seen: seen.add(jj[i]); first[i] = True
        m &= first; ii = np.where(m)[0]; gi = jj[ii]
        Vx = s.cxx.values[ii] + gCs[gi, 0, 0]; Vy = s.cyy.values[ii] + gCs[gi, 1, 1]
        keep = np.ones(len(ii), bool)
        for _ in range(5):
            if keep.sum() < 15: break
            fx, fy = wls_affine(sx[ii][keep], sy[ii][keep], gx[gi][keep], gy[gi][keep], np.c_[1 / Vx[keep], 1 / Vy[keep]])
            M = np.c_[np.ones(len(ii)), sx[ii] / 1e6, sy[ii] / 1e6]
            rx = M @ fx[0] - gx[gi]; ry = M @ fy[0] - gy[gi]
            new = (rx ** 2 / Vx + ry ** 2 / Vy) < 16.0                            # chi2_2 < 16
            if (new == keep).all(): break
            keep = new
        if keep.sum() < 15: continue
        fx, fy = wls_affine(sx[ii][keep], sy[ii][keep], gx[gi][keep], gy[gi][keep], np.c_[1 / Vx[keep], 1 / Vy[keep]])   # final fit on the final mask
        M = np.c_[np.ones(len(ii)), sx[ii] / 1e6, sy[ii] / 1e6]; rx = M @ fx[0] - gx[gi]; ry = M @ fy[0] - gy[gi]
        hx = np.zeros(len(ii)); hy = np.zeros(len(ii)); hx[keep] = fx[2]; hy[keep] = fy[2]
        # pixel -> sky Jacobian of the DP2 WCS on this image (all sources): residual in detector axes
        Mp = np.c_[np.ones(len(s)), s.x.values, s.y.values]; jx = np.linalg.lstsq(Mp, sx, rcond=None)[0]; jy = np.linalg.lstsq(Mp, sy, rcond=None)[0]
        Jm = np.array([[jx[1], jx[2]], [jy[1], jy[2]]]); Ji = np.linalg.inv(Jm); ps = np.sqrt(abs(np.linalg.det(Jm)))
        rdx, rdy = (Ji @ np.vstack([rx, ry])) * ps
        q, ha = parallactic(ra0, de0, mjd); ez = np.array([np.sin(q), np.cos(q)])
        tz = np.tan(np.radians(float(s.zenithDistance.iloc[0])))
        g = G.iloc[np.where(sel)[0][gi]]
        rows.append(pd.DataFrame(dict(field=f, band=s.band.iloc[0], visit=vis, detector=det, mjd=mjd, tanz=tz, q=q, ha_h=ha,
                                      seeing=float(s.seeing.iloc[0]), x=s.x.values[ii], y=s.y.values[ii], mag=s.mag.values[ii], magerr=s.magerr.values[ii],
                                      G=g.gmag.values, bp_rp=g.bp_rp.values, gaia_id=g.source_id.values,
                                      rx=rx, ry=ry, r_par=rx * ez[0] + ry * ez[1], r_perp=-rx * ez[1] + ry * ez[0], r_dx=rdx, r_dy=rdy,
                                      cxx=s.cxx.values[ii], cyy=s.cyy.values[ii], cxy=s.cxy.values[ii],
                                      gxx=gCs[gi, 0, 0], gyy=gCs[gi, 1, 1], gxy=gCs[gi, 0, 1], hx=hx, hy=hy, used=keep, n_fit=int(keep.sum()))))
        imgs.append(dict(field=f, band=s.band.iloc[0], visit=vis, detector=det, mjd=mjd, tanz=tz, q=q, seeing=float(s.seeing.iloc[0]), n_fit=int(keep.sum()),
                         rms_x=float(np.sqrt(np.mean(rx[keep] ** 2))), rms_y=float(np.sqrt(np.mean(ry[keep] ** 2))), pixscale_mas=ps))
        # every clean point source of the image, mapped through the Gaia affine (for the Gaia-free repeatability test)
        Ma = np.c_[np.ones(len(s)), sx / 1e6, sy / 1e6]; ax_, ay_ = Ma @ fx[0], Ma @ fy[0]
        a0, d0 = np.radians(ra0), np.radians(de0); X_, Y_ = np.radians(ax_ / MAS), np.radians(ay_ / MAS)   # mas -> rad (inverse gnomonic)
        rho = np.hypot(X_, Y_); c_ = np.arctan(rho)
        dec_ = np.arcsin(np.cos(c_) * np.sin(d0) + np.where(rho > 0, Y_ * np.sin(c_) * np.cos(d0) / np.where(rho > 0, rho, 1), 0))
        ra_ = a0 + np.arctan2(X_ * np.sin(c_), rho * np.cos(d0) * np.cos(c_) - Y_ * np.sin(d0) * np.sin(c_))
        srcs.append(pd.DataFrame(dict(band=s.band.iloc[0], visit=vis, detector=det, mjd=mjd, ra=np.degrees(ra_) % 360, dec=np.degrees(dec_),
                                      mag=s.mag.values, magerr=s.magerr.values, cxx=s.cxx.values, cyy=s.cyy.values, cxy=s.cxy.values,
                                      point=s.point.values, x=s.x.values, y=s.y.values, tanz=tz, q=q)))
    D = pd.concat(rows, ignore_index=True); I = pd.DataFrame(imgs); A = pd.concat(srcs, ignore_index=True)
    D.to_parquet(od / 'resid.parquet', index=False); I.to_parquet(od / 'images.parquet', index=False); A.to_parquet(od / 'sources.parquet', index=False)
    log(f'{f}: {len(I)} images fitted, {len(D)} Gaia residuals ({int(D.used.sum())} used), {len(A)} sources ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]:
        run(f)
