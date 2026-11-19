#!/usr/bin/env python3
"""CFHT MegaCam adapter (11-10; user: "We need a megacam version of the ground based calibration" and "use the currently on-disk fields
for all the ground based datasets ... adding in observations when we have them downloaded and processed").

Input: the SExtractor + PSFEx recipe catalogues (cfht_sextractor/scripts/run_frame.sh; one FITS_LDAC per exposure, one LDAC_OBJECTS +
LDAC_IMHEAD per CCD) under cfht_sextractor/{dp2/out/<F>, cosmos/out, gd1/out, gd1/out_w4}; every catalogue whose exposure overlaps the
field's big Gaia box is used (megacam_index.parquet caches the header summary per catalogue, refreshed by mtime).  The field is
adapted from whatever is extracted now: meta.json records n extracted vs n planned (dp2_megacam_frames.csv) -- re-run the adapter as
more frames finish (stage A / B then see the larger set).
  visit = exposure number (e.g. 1645194 from 1645194p), detector = EXTVER (CCD number in the mosaic, header; 0-35, 36-39 = the 2015
  'ears'), band = filter incl. its generation ('r.MP9601' vs 'r.MP9602': separate bands = separate instrument terms), broad bands only
  (u g r i z gri; narrow-band frames counted and skipped), sourceId = visit * 100000 + per-exposure row.
  x, y = XWIN_IMAGE, YWIN_IMAGE [px] (+- sqrt ERRX2WIN / ERRY2WIN_IMAGE) = THE data.  Cuts (GD-1 calib_frame): FLAGS <= 3,
  FLAGS_WEIGHT = 0, IMAFLAGS_ISO = 0, FLAGS_WIN = 0, ERR*2WIN > 0, 0 < MAG_PSF < 90, MAGERR_PSF > 1e-6.
  ra / dec (matching, linking, sky_rot init and the srv test arms ONLY): the Elixir header WCS is off by up to ~15", so per CCD the GD-1
  val_common.gaia_match (2-D offset histogram -> affine -> cubic, re-matched) maps it onto Gaia at the exposure epoch -- the srv / srvaff
  arms are therefore TRAINING residuals of a per-CCD Gaia cubic (like Rubin DP2), never a test.  CCDs that fail the match are dropped
  (counted).
  img: mjd = MJD-OBS + EXPTIME / 2 (mid-exposure), q / ha / zd at CFHT (Maunakea) for the image's median position, bore = RA_DEG / DEC_DEG,
  airmass = header (start), seeing = median FWHM_IMAGE x 0.187" of point sources, xSize / ySize = NAXIS1 / NAXIS2 (raw frame incl.
  overscan, DATASEC [33:2080, 1:4612]), sky_rot = common.wcs_rotation, Earth XYZ.
  point = |inverse-variance mean SPREAD_MODEL| < 0.005 over the object's detections (calib_frame fit-star rule).
  obj = friends-of-friends 0.5" over all exposures (as SDSS), -1 when two detections share one image.
  obj colours: MegaCam mean PSF mags per band letter (generations merged; the colour terms between generations are < 0.05 mag) ->
  common.colour_table (primary g - i).  If the field has no MegaCam colour for >= 100 objects (single-band fields), Gaia BP - RP of the
  matched star is the colour (c_src 'G_bp-rp'; calibrators are Gaia stars, so stage A is unaffected; labelled, never mixed silently).
  gaia: the field's big Gaia table (common.field_gaia), matched per image at its epoch (5D, common.match_gaia).
Output fields/megacam/<F>/{det, img, obj, gaia}.parquet + meta.json.  Usage: adapt_megacam.py <field> ...   |   adapt_megacam.py --index"""
import sys, os, glob, json, time, math, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cfht_sextractor' / 'scripts'))   # ground_tools/cfht_sextractor/scripts (ldac, val_common)
from gxy import common as CM
from gxy.specs import SPECS
from astropy.io import fits
from ldac import ccd_headers
import val_common as VC
SP = SPECS['megacam']; CS = Path(os.environ.get('GXY_MEGACAM_SRC') or CM.data_root('cfht_sextractor'))   # MegaCam LDAC catalogues, read only (default $GROUND_DATA_ROOT/cfht_sextractor)
SRC = [CS / 'dp2' / 'out', CS / 'cosmos' / 'out', CS / 'gd1' / 'out', CS / 'gd1' / 'out_w4']
IDX = SP['root'] / 'megacam_index.parquet'; BROAD = ('u', 'g', 'r', 'i', 'z'); PIX = 0.187
COLS = ['XWIN_IMAGE', 'YWIN_IMAGE', 'ERRX2WIN_IMAGE', 'ERRY2WIN_IMAGE', 'ERRXYWIN_IMAGE', 'ALPHAWIN_J2000', 'DELTAWIN_J2000',
        'ERRX2WIN_WORLD', 'ERRY2WIN_WORLD', 'ERRXYWIN_WORLD', 'FLAGS', 'FLAGS_WEIGHT', 'IMAFLAGS_ISO', 'FLAGS_WIN', 'SNR_WIN',
        'MAG_PSF', 'MAGERR_PSF', 'SPREAD_MODEL', 'SPREADERR_MODEL', 'FWHM_IMAGE']


def band_of(filt):
    """'r.MP9601' -> 'r.MP9601' if broad (u g r i z, gri), else None."""
    f = str(filt).strip()
    return f if (f[:1] in BROAD and (len(f) < 2 or f[1] == '.')) or f.startswith('gri.') else None


def index(verbose=True):
    """header summary per catalogue (first CCD header): exp, path, ra/dec (telescope), mjd_mid, filter, exptime; cached by mtime."""
    old = pd.read_parquet(IDX) if IDX.exists() else pd.DataFrame(columns=['path', 'mtime'])
    known = dict(zip(old.path, old.mtime)); rows = []; new = 0
    for root in SRC:
        for p in glob.glob(str(root / '**' / '*.cat.ldac'), recursive=True):
            mt = os.path.getmtime(p)
            if known.get(p) == mt: continue
            try:
                with fits.open(p, memmap=True) as h:
                    cards = h[1].data['Field Header Card'][0]; cards = [cards] if isinstance(cards, str) else list(cards)
                    H = fits.Header.fromstring(''.join((c.decode() if isinstance(c, bytes) else c).ljust(80)[:80] for c in cards))
                rows.append(dict(path=p, mtime=mt, exp=Path(p).name.split('.')[0], ra=float(H['RA_DEG']), dec=float(H['DEC_DEG']),
                                 mjd_mid=float(H['MJD-OBS']) + float(H['EXPTIME']) / 2 / 86400, filter=str(H['FILTER']).strip(), exptime=float(H['EXPTIME'])))
                new += 1
            except Exception as e:
                rows.append(dict(path=p, mtime=mt, exp=Path(p).name.split('.')[0], error=f'{type(e).__name__}: {e}'[:200]))
    I = pd.concat([old[~old.path.isin([r['path'] for r in rows])], pd.DataFrame(rows)], ignore_index=True)
    I = I[[os.path.exists(p) for p in I.path]].reset_index(drop=True)
    SP['root'].mkdir(parents=True, exist_ok=True); I.to_parquet(IDX, index=False)
    if verbose: CM.log(f'megacam index: {len(I)} catalogues ({new} new / changed); {I.exp.nunique()} exposures')
    return I


def frames_for(f, I):
    """catalogues whose exposure (1 x 1 deg; centre +- 0.6 deg) overlaps the field's big Gaia box; one per exposure (dp2 > cosmos > gd1)."""
    ra0, de0, w, h = CM.gaia_box(f)
    ok = I.ra.notna() & (np.abs(I.dec - de0) < h / 2 + 0.6) & (np.abs(((I.ra - ra0 + 180) % 360 - 180)) < w / 2 + 0.6 / max(math.cos(math.radians(de0)), 0.05))
    J = I[ok].copy(); J['pri'] = [next(k for k, r in enumerate(SRC) if p.startswith(str(r))) for p in J.path]
    return J.sort_values(['pri', 'exp']).drop_duplicates('exp').reset_index(drop=True)


def read_exposure(p, G, f):
    """one catalogue -> detections (cut, Gaia-mapped ra/dec for matching) + per-CCD header rows; None if nothing matched."""
    hs = ccd_headers(p); out = []; k = 0
    with fits.open(p, memmap=False) as h:
        for hdu in h[1:]:
            if hdu.name != 'LDAC_OBJECTS': continue
            d = hdu.data; H = hs[k]; k += 1
            T = pd.DataFrame({c: np.asarray(d[c]).astype(float) for c in COLS}); T['detector'] = int(H['EXTVER'])
            T['xSize'] = int(H['NAXIS1']); T['ySize'] = int(H['NAXIS2']); out.append(T)
    D = pd.concat(out, ignore_index=True); H0 = hs[0]; n_in = len(D)
    ok = ((D.FLAGS <= 3) & (D.FLAGS_WEIGHT == 0) & (D.IMAFLAGS_ISO == 0) & (D.FLAGS_WIN == 0) & (D.ERRX2WIN_IMAGE > 0) & (D.ERRY2WIN_IMAGE > 0)
          & (D.ERRX2WIN_WORLD > 0) & (D.ERRY2WIN_WORLD > 0) & (D.MAG_PSF > 0) & (D.MAG_PSF < 90) & (D.MAGERR_PSF > 1e-6))
    D = D[ok.values].reset_index(drop=True)
    mjd = float(H0['MJD-OBS']) + float(H0['EXPTIME']) / 2 / 86400; xyz = CM.earth_xyz(np.array([mjd]))[0]
    ra0, de0 = float(np.median(D.ALPHAWIN_J2000)), float(np.median(D.DELTAWIN_J2000))
    sel = np.where((np.abs(G.dec.values - de0) < 1.0) & (np.abs(((G.ra.values - ra0 + 180) % 360 - 180) * math.cos(math.radians(de0))) < 1.0))[0]
    if len(sel) < 50: return None, dict(n_in=n_in, reason=f'{len(sel)} Gaia stars near the exposure')
    gra, gde, _ = CM.EX.propagate(G.iloc[sel], mjd, xyz)
    gx, gy = VC.tangent(gra, gde, ra0, de0); xi, eta = VC.tangent(D.ALPHAWIN_J2000.values, D.DELTAWIN_J2000.values, ra0, de0)
    jj, okm, PX, PY = VC.gaia_match(D.detector.values, xi, eta, D.SNR_WIN.values, gx, gy)
    good = np.isfinite(PX) & np.isfinite(PY)
    ccd_fail = sorted(set(D.detector[~good]) - set(D.detector[good]))
    D = D[good].reset_index(drop=True); PX, PY = PX[good], PY[good]
    if not len(D): return None, dict(n_in=n_in, reason='no CCD matched Gaia')
    # tangent (deg) -> ra / dec about (ra0, de0): inverse gnomonic
    x, y = np.radians(PX), np.radians(PY); a0, d0 = math.radians(ra0), math.radians(de0)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * math.sin(d0) + np.where(rho > 0, y * np.sin(c) * math.cos(d0) / rho, 0))
    ra = a0 + np.arctan2(x * np.sin(c), rho * math.cos(d0) * np.cos(c) - y * math.sin(d0) * np.sin(c))
    D['ra'] = np.degrees(ra) % 360; D['dec'] = np.degrees(dec)
    return D, dict(n_in=n_in, n_clean=int(ok.sum()), n_kept=len(D), ccd_fail=ccd_fail, mjd=mjd, xyz=xyz, H0=H0)


def run(f):
    t0 = time.time(); od = SP['root'] / f; od.mkdir(parents=True, exist_ok=True)
    G = CM.field_gaia(f); I = index(verbose=False); J = frames_for(f, I)
    J['band'] = J['filter'].map(band_of); n_narrow = int(J.band.isna().sum()); J = J[J.band.notna()].reset_index(drop=True)
    if not len(J): raise SystemExit(f'{f}: no extracted broad-band MegaCam exposure overlaps the field')
    try:
        P = pd.read_csv(CS / 'dp2' / 'dp2_megacam_frames.csv', usecols=['productID', 'field', 'selected']); planned = int(((P.field == f) & P.selected).sum())
    except Exception: planned = None
    parts, imgs, fails = [], [], []
    for i, r in enumerate(J.itertuples()):
        D, info = read_exposure(r.path, G, f)
        if D is None: fails.append(dict(exp=r.exp, **{k: v for k, v in info.items() if k != 'H0'})); continue
        v = int(r.exp.rstrip('p')); H0 = info['H0']
        D['visit'] = v; D['band'] = r.band; D['sourceId'] = v * 100000 + np.arange(len(D)); D['mjd_row'] = info['mjd']
        parts.append(D)
        imgs.append(dict(visit=v, mjd=info['mjd'], bore_ra=float(H0['RA_DEG']), bore_dec=float(H0['DEC_DEG']), airmass=float(H0['AIRMASS']),
                         exptime=float(H0['EXPTIME']), ex=info['xyz'], ccd_fail=len(info['ccd_fail'])))
        if (i + 1) % 25 == 0 or i + 1 == len(J): CM.log(f'  megacam {f}: [{i + 1}/{len(J)}] {r.exp} {r.band} kept {info["n_kept"]:,} of {info["n_in"]:,}; '
                                                     f'CCDs without a Gaia map {len(info["ccd_fail"])}')
    if not parts: raise SystemExit(f'{f}: no exposure matched Gaia ({len(fails)} tried)')
    D = pd.concat(parts, ignore_index=True); n_all = len(D)
    inb = CM.in_box(D.ra.values, D.dec.values, CM.gaia_box(f)); n_outside = int((~inb).sum()); D = D[inb].reset_index(drop=True)
    S = pd.DataFrame(dict(visit=D.visit.astype(np.int64), detector=D.detector.astype(np.int64), band=D.band, sourceId=D.sourceId.astype(np.int64),
                          x=D.XWIN_IMAGE, y=D.YWIN_IMAGE, xErr=np.sqrt(D.ERRX2WIN_IMAGE), yErr=np.sqrt(D.ERRY2WIN_IMAGE), xyCov=D.ERRXYWIN_IMAGE,
                          mag=D.MAG_PSF, magerr=D.MAGERR_PSF, ra=D.ra, dec=D.dec, raErr=np.sqrt(D.ERRX2WIN_WORLD), decErr=np.sqrt(D.ERRY2WIN_WORLD),
                          ra_dec_Cov=D.ERRXYWIN_WORLD, snr=D.SNR_WIN, spread=D.SPREAD_MODEL, spreaderr=D.SPREADERR_MODEL, fwhm=D.FWHM_IMAGE, mjd_row=D.mjd_row,
                          xSize=D.xSize, ySize=D.ySize))
    # objects (FoF 0.5") and point flag (object-level weighted SPREAD_MODEL)
    lab = CM.fof(S.ra.values, S.dec.values, 0.5); S['obj'] = CM.blend_guard(lab, S.visit.values, S.detector.values)
    w = np.where(S.spreaderr > 0, 1 / S.spreaderr.clip(lower=1e-4) ** 2, 0.0)
    sw = pd.Series(w).groupby(lab).sum(); sws = pd.Series(w * S.spread.values).groupby(lab).sum()
    S['point'] = (np.abs((sws / sw.replace(0, np.nan)).reindex(lab).values) < 0.005)
    # images (visit, detector)
    g = S.groupby(['visit', 'detector'])
    Im = g.agg(band=('band', 'first'), mjd=('mjd_row', 'first'), det_ra=('ra', 'median'), det_dec=('dec', 'median'), n_src=('x', 'size'),
               xSize=('xSize', 'first'), ySize=('ySize', 'first')).reset_index()
    see = S[S.point & (S.snr > 20)].groupby(['visit', 'detector']).fwhm.median() * PIX
    Im['seeing'] = see.reindex(list(zip(Im.visit, Im.detector))).values
    V = pd.DataFrame(imgs).set_index('visit')
    for c in ('bore_ra', 'bore_dec', 'airmass', 'exptime'): Im[c] = Im.visit.map(V[c])
    q, ha, zd = CM.alt_geometry(Im.det_ra.values, Im.det_dec.values, Im.mjd.values, *SP['site'])
    Im['q'] = q; Im['ha_h'] = ha; Im['zd'] = zd; Im['tanz'] = np.tan(np.radians(zd)); Im['era'] = 0
    rot, rot_rms = CM.wcs_rotation(S, None); Im['sky_rot'] = Im.visit.map(rot).values
    if Im.sky_rot.isna().any():
        bad = set(Im.visit[Im.sky_rot.isna()]); n_bad = int(S.visit.isin(bad).sum())
        CM.log(f'  {f}: {len(bad)} exposures without a WCS rotation -> dropped ({n_bad} rows)')
        S = S[~S.visit.isin(bad)].reset_index(drop=True); Im = Im[~Im.visit.isin(bad)].reset_index(drop=True)
    xyz = CM.earth_xyz(Im.mjd.values); Im['earth_x'], Im['earth_y'], Im['earth_z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    # Gaia per image at its epoch (5D)
    keys = pd.Series(list(zip(S.visit, S.detector))); ik = pd.factorize(keys)[0]; ikey = keys.drop_duplicates()
    pos = {k: i for i, k in enumerate(zip(Im.visit, Im.detector))}; order = np.array([pos[k] for k in ikey.values])
    S['gaia_row'] = CM.match_gaia(G, S.ra.values, S.dec.values, ik, Im.mjd.values[order], xyz[order])
    S['sol'] = np.where(S.gaia_row >= 0, G.sol.values[np.clip(S.gaia_row, 0, None)], 0)
    # colours: MegaCam mean PSF mags per band letter (inverse-variance), else Gaia BP - RP (labelled)
    L = S[S.obj >= 0].assign(b=S.band.str[0].where(~S.band.str.startswith('gri'), 'w'), wi=1 / S.magerr.clip(lower=1e-3) ** 2)
    L['wm'] = L.wi * L.mag; A = L.groupby(['obj', 'b'])[['wi', 'wm']].sum()
    M = (A.wm / A.wi).unstack('b'); E = (1 / np.sqrt(A.wi)).unstack('b')
    Oc = CM.colour_table(M, E); prim = Oc.attrs.get('primary_colour')
    if int(np.isfinite(Oc.c).sum()) < 100:
        go = S[(S.obj >= 0) & (S.gaia_row >= 0)].groupby('obj').gaia_row.agg(lambda v: v.mode().iloc[0])
        bp = pd.Series(G.bp_rp.values[go.values], index=go.index); be = pd.Series(G.bp_rp_error.values[go.values], index=go.index) if 'bp_rp_error' in G else 0.02
        Oc['c'] = bp.reindex(Oc.index); Oc['c_err'] = (be.reindex(Oc.index) if hasattr(be, 'reindex') else 0.02); Oc['c_src'] = np.where(np.isfinite(Oc.c), 'G_bp-rp', '')
        prim = 'G_bp-rp'
    Oc['n_det'] = S[S.obj >= 0].groupby('obj').size(); Oc['n_vis'] = S[S.obj >= 0].groupby('obj').visit.nunique()
    Oc = Oc.reset_index().rename(columns={'index': 'obj'})
    S.drop(columns=['xSize', 'ySize']).to_parquet(od / 'det.parquet', index=False); Im.to_parquet(od / 'img.parquet', index=False)
    Oc.to_parquet(od / 'obj.parquet', index=False); G.to_parquet(od / 'gaia.parquet', index=False)
    m = S.gaia_row >= 0
    meta = dict(survey='megacam', field=f, created=time.strftime('%F %T'), n_exposures_extracted=int(len(J)), n_exposures_planned=planned,
                n_narrow_skipped=n_narrow, n_exposures_failed=len(fails), failed=fails[:20], n_rows_kept=int(n_all), n_outside_gaia_box=n_outside,
                n_clean=int(len(S)), n_point=int(S.point.sum()), n_images=int(len(Im)), n_visits=int(Im.visit.nunique()), bands=S.band.value_counts().to_dict(),
                n_gaia_matched=int(m.sum()), n_gaia_cal_matched=int(G.cal.values[S.gaia_row[m]].sum()), n_obj=int(len(Oc)),
                n_obj_colour=int(np.isfinite(Oc.c).sum()), primary_colour=prim, sky_rot_two_way_rms_deg=rot_rms,
                years=[float(2000 + (S.mjd_row.min() - 51544.5) / 365.25), float(2000 + (S.mjd_row.max() - 51544.5) / 365.25)],
                sources=sorted({str(Path(p).parent) for p in J.path}),
                note='x, y are the data; ra / dec = per-CCD Gaia cubic of the Elixir WCS (val_common.gaia_match): matching / linking / sky_rot '
                     'init only -- srv / srvaff arms are TRAINING residuals')
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1, default=str)
    CM.log(f'megacam {f}: {len(S):,} clean ({meta["n_point"]:,} point) from {len(J) - len(fails)} of {len(J)} exposures (planned {planned}); '
           f'{len(Im)} images; bands {meta["bands"]}; Gaia matched {meta["n_gaia_matched"]:,} (cal {meta["n_gaia_cal_matched"]:,}); '
           f'{len(Oc):,} objects ({meta["n_obj_colour"]:,} colour {prim}); sky_rot rms {rot_rms:.3f} deg ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    if sys.argv[1:] == ['--index']: index()
    else:
        for f in sys.argv[1:]: run(f)
