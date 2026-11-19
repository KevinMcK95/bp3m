"""Full-area GD-1 MegaCam catalogue (10-26 initial analysis): multi-epoch positions -> linear-motion PM fit per source, plus
external photometry (Legacy Surveys DR10, SDSS DR17) and Gaia DR3 columns.  Generalises build_catalog.py (prototype:
CFIS-master, two eras, PM = difference of era means) to any mix of eras.

Per 1-deg strip in phi1 (sources owned by the strip of their seed position; detections loaded with an 11" margin):
 1. Frames: astrom_full/<exp>.fits (calib_full.py).  r/i frames seed and carry the astrometry, ordered CFIS (>= 2017.5) ->
    2014-2017.5 -> pre-2014, longest exposure first; g frames attach afterwards (photometry only: g-band DCR residuals are
    too large for astrometry, prototype).
 2. Matching: nearest master within r(dt) = 0.35" + 0.03"/yr |t_frame - t_seed| (cap 1.0"; 30 mas/yr allowed), else the
    detection seeds a new master.  A master with two detections in one exposure is dropped (ambiguous; prototype rule).
 3. Colour for DCR: Gaia BP-RP if the source has a Gaia match; else observed LS DR10 g-r (or CFHT g-r) mapped to BP-RP by
    a linear fit on the strip's Gaia stars; else 1.0 (flag dcr_colour_src = 0).  Positions corrected by k (c - 1) per frame.
 4. PM: generalised least squares per source over its r/i detections with their full 2x2 covariances, x(t) = x0 + mu
    (t - t_ref), t_ref = weight-mean epoch; one 5-sigma (chi2_2 > 28.7) per-detection clip when >= 3 detections;
    chi2/dof, n_det, n_seasons, span reported.  Each detection enters once; no Gaia position/PM enters the fit (the Gaia
    stars are the calibrators of every frame, so a combined CFHT+Gaia PM would double-count).
 5. External: LS DR10 (0.7") and SDSS DR17 (1.0") matched at the position propagated with the CFHT PM to 2017.0 / 2003.0
    (PM used only when sigma < 5 mas/yr).  LS: dereddened g r i z (mw_transmission), W1/W2, type, maskbits, fracflux.
    SDSS: dereddened ugriz PSF mags, type, clean.  Gaia DR3 columns through the calibration match (gaia_id).
 6. Photometry: inverse-variance mean MAG_PSF per (band, filter generation): *_new = 2015+ (MP96x2), *_old = earlier.
Output full/strips/strip_<p1>.parquet; full/master.parquet concatenated by full_concat (run with 'concat').
GD1_SDSS_EPOCH=1 (10-27): SDSS DR17 single-epoch r-band detections recalibrated to Gaia DR3 (calib_sdss.py ->
external/sdss_dr17_astrom_cal/: per-field quadratic + per-run colour term, error model validated to r = 23) enter the step-4
PM fit as extra detections (each SDSS run = one independent image; matched to the nearest master within the same r(dt) rule
as CFHT; two detections from one run on one master -> that run's detections dropped for the master).  SDSS positions carry
their own DCR term, so no k (c - 1) is applied to them.  Adds n_det_sdss, span_cfht, n_season_cfht.  Output in
full/strips_sdss/ (and master_sdss.parquet) so the CFHT-only build stays intact.
Usage: build_full.py <p1> [<p1> ...] | concat"""
import sys, os, glob, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1, ebv_sfd
from calib_frame import fit_half
SDSS_EP = os.environ.get('GD1_SDSS_EPOCH', '0') == '1'; SDIR = 'strips_sdss' if SDSS_EP else 'strips'
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'full'; (OUT / SDIR).mkdir(parents=True, exist_ok=True)
MAS = 3.6e6; MARGIN = 11 / 3600
T_LS, T_SDSS = 2017.0, 2003.0
if SDSS_EP and os.environ.get('GD1_SDSS_DEV') != '1':
    _n = len(glob.glob(str(G / 'external/sdss_dr17_astrom_cal/tile_*.parquet'))); _e = len(pd.read_csv(G / 'external/ls_dr10/tiles.csv'))
    if _n != _e: raise RuntimeError(f'calibrated SDSS epochs incomplete: {_n}/{_e} tiles (GD1_SDSS_DEV=1 for development only)')

def frame_index():
    f = OUT / 'frames.csv'
    fs = sorted(f for f in glob.glob(str(G / 'astrom_full/*.fits')) if not f.endswith('.tmp.fits'))
    if f.exists():
        F = pd.read_csv(f)
        if len(F) == len(fs): return F
    rows = []
    for p in fs:
        h = fits.getheader(p, 1)
        p1, p2 = to_gd1(np.array([h['RA0']]), np.array([h['DEC0']]))
        rows.append(dict(exp=h['EXP'], path=p, year=h['YEAR'], band=h['BAND'], ra0=h['RA0'], dec0=h['DEC0'], phi1=p1[0], phi2=p2[0],
                         kx=h.get('DCR_KX', 0.0), ky=h.get('DCR_KY', 0.0), airmass=h.get('AIRMASS', np.nan)))
    F = pd.DataFrame(rows); F.to_csv(f, index=False); return F

def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def load_ext(sub, ra_lo, ra_hi, de_lo, de_hi):
    fs = [f for f in glob.glob(str(G / f'external/{sub}/tile_*.parquet'))
          if ra_lo - 0.5 <= float(Path(f).stem.split('_')[1]) <= ra_hi and de_lo - 0.5 <= float(Path(f).stem.split('_')[2]) <= de_hi]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)

def load_gaia(ra_lo, ra_hi, de_lo, de_hi):
    parts = []
    for ra in range(int(np.floor(ra_lo)), int(np.floor(ra_hi)) + 1):
        for de in range(int(np.floor(de_lo)), int(np.floor(de_hi)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists(): raise FileNotFoundError(f)
            parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True).drop_duplicates('source_id').set_index('source_id')

def strip(p1):
    t0 = time.time(); out = OUT / f'{SDIR}/strip_{p1:+04d}.parquet'
    F = frame_index(); F = F[np.abs(F.phi1 - (p1 + 0.5)) < 1.3]
    if not len(F):
        print(f'strip {p1}: no frames', flush=True); return
    cats = []
    for r in F.itertuples():
        d = Table.read(r.path).to_pandas()
        ph1, ph2 = to_gd1(d.ra.values, d.dec.values)
        d = d[(ph1 >= p1 - MARGIN) & (ph1 < p1 + 1 + MARGIN) & (d.mag_psf < 90) & (d.magerr_psf > 0)]
        if not len(d): continue
        d = d.assign(exp=r.exp, year=r.year, band=r.band, kx=r.kx, ky=r.ky)
        cats.append(d)
    if not cats:
        print(f'strip {p1}: no detections', flush=True); return
    era = lambda y: 0 if y >= 2017.5 else (1 if y >= 2014 else 2)
    order = sorted(range(len(cats)), key=lambda i: (cats[i].band.iloc[0] == 'g', era(cats[i].year.iloc[0]), -len(cats[i])))
    # --- 2. matching
    mra, mdec, mt = np.zeros(0), np.zeros(0), np.zeros(0); tree = None; rows = []
    for i in order:
        c = cats[i]; t = c.year.iloc[0]; u = unit(c.ra.values, c.dec.values)
        if tree is not None:
            dist, j = tree.query(u, distance_upper_bound=chord(1.0)); ok = np.isfinite(dist)
            jj = np.clip(j, 0, len(mra) - 1)
            ok &= dist <= chord(np.minimum(0.35 + 0.03 * np.abs(t - mt[jj]), 1.0))
        else:
            ok = np.zeros(len(c), bool); jj = np.zeros(len(c), int)
        ids = np.where(ok, jj, -1); new = np.where(~ok)[0]
        ids[new] = len(mra) + np.arange(len(new))
        mra = np.r_[mra, c.ra.values[new]]; mdec = np.r_[mdec, c.dec.values[new]]; mt = np.r_[mt, np.full(len(new), t)]
        rows.append(c.assign(mid=ids))
        if len(new): tree = cKDTree(unit(mra, mdec))
    A = pd.concat(rows, ignore_index=True); del rows, cats
    n_det0 = len(A)
    dup = A.duplicated(['mid', 'exp'], keep=False); bad = np.unique(A.mid.values[dup]); A = A[~A.mid.isin(bad)]
    mph1, _ = to_gd1(mra, mdec); own = (mph1 >= p1) & (mph1 < p1 + 1)
    A = A[own[A.mid.values]].reset_index(drop=True)
    M = pd.DataFrame(index=pd.Index(np.unique(A.mid.values), name='mid'))
    M['ra_seed'], M['dec_seed'], M['t_seed'] = mra[M.index], mdec[M.index], mt[M.index]
    # --- photometry per band / filter generation
    P = A.assign(iw=1 / A.magerr_psf ** 2, gen=np.where(A.year >= 2015.0, 'new', 'old'))
    for (b, gn), s in P.groupby(['band', 'gen']):
        g = s.assign(wm=s.iw * s.mag_psf).groupby('mid')[['iw', 'wm']].sum()
        M.loc[g.index, f'{b}_{gn}'] = g.wm / g.iw; M.loc[g.index, f'{b}_{gn}_err'] = 1 / np.sqrt(g.iw); M.loc[g.index, f'n_{b}_{gn}'] = s.groupby('mid').size()
    s = A[A.band.isin(['r', 'i']) & (A.spreaderr_model > 0)].assign(iw=lambda x: 1 / x.spreaderr_model ** 2)
    g = s.assign(ws=s.iw * s.spread_model).groupby('mid')[['iw', 'ws']].sum()
    M.loc[g.index, 'spread'] = g.ws / g.iw; M.loc[g.index, 'spreaderr'] = 1 / np.sqrt(g.iw)
    gid = A[A.gaia_id > 0].groupby('mid').gaia_id.agg(lambda x: x.mode().iloc[0])
    M['gaia_id'] = np.int64(-1); M.loc[gid.index, 'gaia_id'] = gid.values.astype(np.int64)
    # --- external catalogues (LS at the seed position for the DCR colour; final matches after the PM fit)
    lo_ra, hi_ra, lo_de, hi_de = mra[M.index].min(), mra[M.index].max(), mdec[M.index].min(), mdec[M.index].max()
    LS = load_ext('ls_dr10', lo_ra, hi_ra, lo_de, hi_de); SD = load_ext('sdss_dr17', lo_ra, hi_ra, lo_de, hi_de)
    GA = load_gaia(lo_ra - 0.01, hi_ra + 0.01, lo_de - 0.01, hi_de + 0.01)
    lstree = cKDTree(unit(LS.ra.values, LS.dec.values))
    d0, j0 = lstree.query(unit(M.ra_seed.values, M.dec_seed.values), distance_upper_bound=chord(0.7)); okl = np.isfinite(d0)
    fg, fr = LS.flux_g.values, LS.flux_r.values
    with np.errstate(divide='ignore', invalid='ignore'):
        ls_gr_obs = np.where(okl, -2.5 * np.log10(fg[np.clip(j0, 0, len(LS) - 1)] / fr[np.clip(j0, 0, len(LS) - 1)]), np.nan)
    ls_gr_obs[~np.isfinite(ls_gr_obs)] = np.nan
    bprp = GA.bp_rp.reindex(M.gaia_id.values).values
    cf_gr = (M.get('g_new', pd.Series(np.nan, M.index)).fillna(M.get('g_old', pd.Series(np.nan, M.index))) - M.get('r_new', pd.Series(np.nan, M.index)).fillna(M.get('r_old', pd.Series(np.nan, M.index)))).values
    def proxy(x):
        cal = np.isfinite(bprp) & np.isfinite(x) & (np.abs(x) < 2.5)
        if cal.sum() < 100: return np.full(len(x), np.nan), None
        c = np.polyfit(x[cal], bprp[cal], 1); r = bprp[cal] - np.polyval(c, x[cal]); k = np.abs(r) < 4 * 1.4826 * np.median(np.abs(r))
        c = np.polyfit(x[cal][k], bprp[cal][k], 1); return np.polyval(c, x), c
    pls, cls_ = proxy(ls_gr_obs); pcf, ccf = proxy(cf_gr)
    col = np.where(np.isfinite(bprp), bprp, np.where(np.isfinite(pls), pls, np.where(np.isfinite(pcf), pcf, np.nan)))
    M['dcr_colour_src'] = np.where(np.isfinite(bprp), 3, np.where(np.isfinite(pls), 2, np.where(np.isfinite(pcf), 1, 0)))
    M['dcr_colour'] = np.clip(np.nan_to_num(col, nan=1.0), 0, 3.5)
    # --- 4. PM fit (r/i detections, DCR-corrected, full 2x2 covariances)
    R = A[A.band.isin(['r', 'i']) & (A.cxx > 0) & (A.cyy > 0)].copy()
    n_sdss_drop = 0
    if SDSS_EP:
        SE = load_ext('sdss_dr17_astrom_cal', lo_ra, hi_ra, lo_de, hi_de)
        SE = SE[np.isfinite(SE.cxx) & (SE.cxx > 0)]
        ds, js = cKDTree(unit(mra, mdec)).query(unit(SE.ra_cal.values, SE.dec_cal.values), distance_upper_bound=chord(1.0))
        oks = np.isfinite(ds); js = np.clip(js, 0, len(mra) - 1)
        oks &= ds <= chord(np.minimum(0.35 + 0.03 * np.abs(SE.epoch.values - mt[js]), 1.0))
        oks &= np.isin(js, M.index.values)
        Sd = pd.DataFrame(dict(mid=js[oks], ra=SE.ra_cal.values[oks], dec=SE.dec_cal.values[oks], year=SE.epoch.values[oks],
                               cxx=SE.cxx.values[oks], cyy=SE.cyy.values[oks], cxy=SE.cxy.values[oks], kx=0.0, ky=0.0, band='sdss_r',
                               exp='sdss_' + SE.run.values[oks].astype(str)))
        dup = Sd.duplicated(['mid', 'exp'], keep=False); n_sdss_drop = int(dup.sum()); Sd = Sd[~dup]
        R = pd.concat([R[['mid', 'ra', 'dec', 'year', 'cxx', 'cyy', 'cxy', 'kx', 'ky', 'band', 'exp']], Sd], ignore_index=True)
    m = R.mid.values; cosd = np.cos(np.radians(mdec[m]))
    cc = M.dcr_colour.reindex(m).values - 1.0
    R['dx'] = (R.ra.values - mra[m]) * cosd * MAS + R.kx.values * cc
    R['dy'] = (R.dec.values - mdec[m]) * MAS + R.ky.values * cc
    det = R.cxx.values * R.cyy.values - R.cxy.values ** 2
    R['wxx'], R['wyy'], R['wxy'] = R.cyy.values / det, R.cxx.values / det, -R.cxy.values / det
    keep = np.ones(len(R), bool)
    for it in range(2):
        S = R[keep]; idx, inv = np.unique(S.mid.values, return_inverse=True)
        sw = np.bincount(inv, (S.wxx + S.wyy).values); tref = np.bincount(inv, ((S.wxx + S.wyy) * S.year).values) / sw
        tau = S.year.values - tref[inv]
        acc = lambda v: np.bincount(inv, v, minlength=len(idx))
        wxx, wyy, wxy, dx, dy = S.wxx.values, S.wyy.values, S.wxy.values, S.dx.values, S.dy.values
        # parameters (x0, y0, mux, muy); design per detection A = [I, tau I]  ->  N = sum [[W, tau W], [tau W, tau^2 W]]
        N = np.zeros((len(idx), 4, 4)); b = np.zeros((len(idx), 4))
        for k_, (o1, o2) in enumerate(((0, 0), (0, 2), (2, 2))):
            sxx, sxy, syy = acc(wxx * tau ** k_), acc(wxy * tau ** k_), acc(wyy * tau ** k_)
            blk = np.stack([np.stack([sxx, sxy], -1), np.stack([sxy, syy], -1)], -2)
            N[:, o1:o1 + 2, o2:o2 + 2] = blk; N[:, o2:o2 + 2, o1:o1 + 2] = blk
        b[:, 0] = acc(wxx * dx + wxy * dy); b[:, 1] = acc(wxy * dx + wyy * dy)
        b[:, 2] = acc(tau * (wxx * dx + wxy * dy)); b[:, 3] = acc(tau * (wxy * dx + wyy * dy))
        ymin = pd.Series(S.year.values).groupby(inv).min().values; ymax = pd.Series(S.year.values).groupby(inv).max().values
        span = ymax - ymin; ndet = acc(np.ones(len(S)))
        good = span >= 0.5
        Ninv = np.full_like(N, np.nan); sol = np.full_like(b, np.nan)
        Ninv[good] = np.linalg.inv(N[good]); sol[good] = np.einsum('nij,nj->ni', Ninv[good], b[good])
        # 2-parameter (position-only) solution for short spans
        if (~good).any():
            N2 = N[~good][:, :2, :2]; sol[~good, :2] = np.linalg.solve(N2, b[~good, :2][..., None])[..., 0]; sol[~good, 2:] = 0
        rx = dx - sol[inv, 0] - sol[inv, 2] * tau; ry = dy - sol[inv, 1] - sol[inv, 3] * tau
        chi = wxx * rx ** 2 + 2 * wxy * rx * ry + wyy * ry ** 2
        if it == 0:
            clip = (chi > 28.7) & (ndet[inv] >= 3) & good[inv]
            if not clip.any(): break
            keep[np.where(keep)[0][clip]] = False
    chi2 = acc(chi); nseason = pd.Series(np.round(S.year.values, 0)).groupby(inv).nunique().values
    cf = (S.band != 'sdss_r').values
    ycf = pd.Series(S.year.values[cf]).groupby(inv[cf])
    span_cf = (ycf.max() - ycf.min()).reindex(range(len(idx))).values
    ns_cf = pd.Series(np.round(S.year.values[cf], 0)).groupby(inv[cf]).nunique().reindex(range(len(idx))).fillna(0).astype(int).values
    nd_sd = acc((~cf).astype(float)).astype(int)
    Pm = pd.DataFrame(dict(x0=sol[:, 0], y0=sol[:, 1], pmra=sol[:, 2], pmdec=sol[:, 3], t_ref=tref,
                           pm_cxx=Ninv[:, 2, 2], pm_cyy=Ninv[:, 3, 3], pm_cxy=Ninv[:, 2, 3], pos_cxx=np.where(good, Ninv[:, 0, 0], np.nan),
                           n_det_ri=ndet.astype(int), n_season=nseason, span=span, chi2=chi2, dof=2 * ndet - np.where(good, 4, 2),
                           n_clipped=pd.Series(R.mid.values[~keep]).value_counts().reindex(idx).fillna(0).astype(int).values,
                           n_det_sdss=nd_sd, span_cfht=span_cf, n_season_cfht=ns_cf), index=idx)
    Pm.loc[~good, ['pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy']] = np.nan
    M = M.join(Pm)
    cosm = np.cos(np.radians(M.dec_seed.values))
    M['ra'] = M.ra_seed + M.x0.fillna(0) / MAS / cosm; M['dec'] = M.dec_seed + M.y0.fillna(0) / MAS
    M['t_ref'] = M.t_ref.fillna(M.t_seed)
    usepm = np.isfinite(M.pmra) & (np.sqrt(M.pm_cxx) < 5) & (np.sqrt(M.pm_cyy) < 5)
    def at(t):
        dt = t - M.t_ref.values; pa = np.where(usepm, M.pmra, 0); pd_ = np.where(usepm, M.pmdec, 0)
        return M.ra.values + pa * dt / MAS / cosm, M.dec.values + pd_ * dt / MAS
    # --- 5. external photometry at propagated positions
    d1, j1 = lstree.query(unit(*at(T_LS)), distance_upper_bound=chord(0.7)); ok = np.isfinite(d1); j1 = np.clip(j1, 0, len(LS) - 1)
    M['ls_sep'] = np.where(ok, np.degrees(d1) * 3600, np.nan)
    for b_ in 'grizw':
        for b in ([b_] if b_ != 'w' else ['w1', 'w2']):
            f = LS[f'flux_{b}'].to_numpy(float)[j1]; iv = LS[f'flux_ivar_{b}'].to_numpy(float)[j1]
            tr = LS[f'mw_transmission_{b}'].to_numpy(float)[j1] if f'mw_transmission_{b}' in LS else np.ones(len(j1))
            with np.errstate(divide='ignore', invalid='ignore'):
                M[f'ls_{b}0'] = np.where(ok & (f > 0), 22.5 - 2.5 * np.log10(f / tr), np.nan)
                M[f'ls_{b}_err'] = np.where(ok & (f > 0) & (iv > 0), 1.0857 / (f * np.sqrt(iv)), np.nan)
                M[f'ls_{b}_snr'] = np.where(ok, f * np.sqrt(np.clip(iv, 0, None)), np.nan)
    for c in ('type', 'release', 'maskbits', 'fracflux_r', 'shape_r', 'ebv'):
        v = LS[c].to_numpy()[j1]; M[f'ls_{c}'] = np.where(ok, v, None if v.dtype == object else np.nan)
    M['ls_type'] = M.ls_type.fillna('').astype(str)
    sdtree = cKDTree(unit(SD.ra.values, SD.dec.values))
    d2, j2 = sdtree.query(unit(*at(T_SDSS)), distance_upper_bound=chord(1.0)); ok = np.isfinite(d2); j2 = np.clip(j2, 0, len(SD) - 1)
    for b in 'ugriz':
        M[f'sd_{b}0'] = np.where(ok, SD[f'psfMag_{b}'].to_numpy(float)[j2] - SD[f'extinction_{b}'].to_numpy(float)[j2], np.nan)
        M[f'sd_{b}_err'] = np.where(ok, SD[f'psfMagErr_{b}'].to_numpy(float)[j2], np.nan)
    M['sd_type'] = np.where(ok, SD.type.to_numpy()[j2], -1); M['sd_clean'] = np.where(ok, SD.clean.to_numpy()[j2], -1)
    gcols = ['ra', 'dec', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'pmra_pmdec_corr', 'phot_g_mean_mag',
             'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp', 'ruwe', 'astrometric_params_solved', 'astrometric_excess_noise_sig']
    Gm = GA.reindex(M.gaia_id.values)[gcols]; Gm.columns = ['gaia_' + c for c in gcols]; Gm.index = M.index
    M = M.join(Gm); M['gaia_fit_half'] = (M.gaia_id > 0) & fit_half(np.where(M.gaia_id > 0, M.gaia_id, 0))
    M['phi1'], M['phi2'] = to_gd1(M.ra.values, M.dec.values); M['ebv_sfd'] = ebv_sfd(M.ra.values, M.dec.values)
    M = M.drop(columns=['x0', 'y0'])
    M.reset_index().assign(strip=p1).to_parquet(out, index=False)
    print(f'{time.strftime("%F %T")} strip {p1:+d}: {len(F)} frames, {n_det0} det, {len(bad)} ambiguous dropped, {len(M)} sources, '
          f'{np.isfinite(M.pmra).sum()} with PM (span >= 0.5 yr; {int((M.n_det_sdss > 0).sum())} with SDSS epochs, {n_sdss_drop} SDSS same-run duplicates dropped), LS {np.isfinite(M.ls_sep).sum()}, SDSS {(M.sd_type >= 0).sum()}, '
          f'Gaia {(M.gaia_id > 0).sum()}; DCR colour src 3/2/1/0 = {np.bincount(M.dcr_colour_src, minlength=4)[::-1].tolist()}; '
          f'{time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'concat':
        fs = sorted(glob.glob(str(OUT / f'{SDIR}/strip_*.parquet')))
        D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        D.to_parquet(OUT / ('master_sdss.parquet' if SDSS_EP else 'master.parquet'), index=False); print('master', len(D), 'from', len(fs), 'strips')
    else:
        for p in sys.argv[1:]: strip(int(p))
