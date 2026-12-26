"""
Euclid DR1 VIS store for a bp3m field (--use_euclid, user 2026-11-12).

User decisions (2026-11-12):
  * first version: the PIPELINE's VIS distortion (the TPV header WCS of each quadrant, as evaluated by SExtractor in
    ALPHAPSF / DELTAPSF_J2000 from the PSFEx pixel position) carries the nonlinear part; bp3m fits each quadrant's LINEAR
    terms against Gaia jointly with HST, as for every other image.  Our own Euclid distortion model (as for HST / JWST /
    ground) replaces the pipeline's later -- the pseudo-pixel builder below is the only place to change.
  * input = the published per-exposure catalogue (DpdVisCalibratedFrameCatalog, 'Vis-Cal-Catalog': SExtractor + PSFEx
    FITS_LDAC, one LDAC_IMHEAD + LDAC_OBJECTS per quadrant, 144 quadrants), downloaded whole by
    ~/data_bootes/bp3m/euclid/euclid_fetch.py into <euclid_dir>/store/<obs_id>/ with a manifest
    <euclid_dir>/fields/<field>/euclid_frames.csv (exposures touching the field's HST images).

Prep (prepare_field, once per field; outputs <euclid_dir>/bp3m/<field>/):
  units.csv           one row per exposure: unit = obs * 10000 + dither * 10 + expnum, mjd (mid-exposure), exptime,
                      pointing ra0 / dec0 / pa, observer offset from Earth (header POS_X/Y/Z, km -> AU), saturation
                      magnitude cut, exposure-level Gaia alignment (A, B, C, D, offsets, sigmas, n stars, rms)
  quads/<unit>.parquet the slim catalogue: det (quadrant 0-143, HDU order), extname, src_index (row in the quadrant's
                      LDAC_OBJECTS), x / y (XPSF / YPSF_IMAGE, px), ra / dec (pipeline sky), the PSF position-error
                      ellipse as (xi, eta) covariance [mas^2], mag (MAG_PSF), magerr, sex_flags (SExtractor FLAGS; not 'flags': pandas attribute), spread_model
  matched_gaia/<unit>.parquet  det, src_index, gaia_source_id (usable calibrators only, see below)
Detections kept: FLAGS <= 3 (SExtractor saturation flag 4 excluded), finite PSF position, MAG_PSF < 90, and fainter than
the exposure's saturation cut (G 18.0 for 560 s, G 16.0 for 89 s, measured 11-12 on Draco obs 3230: the point-like
residual vs G table), converted to MAG_PSF with the exposure's median MAG_PSF - G of the calibrators.
Gaia: the field's corrected tables (Gaia/corrected_bp3m/*_gaiacorr_<model>.csv of Gaia/<F>_gaia_files.json; v3_domain
rows only -- no Gaia astrometry of out-of-domain 5p / 6p stars), full 5D propagation to the mid-exposure epoch for the
Euclid observer (barycentric Earth + POS_X/Y/Z).  Calibrators = point-like (|SPREAD_MODEL| < 0.005), clean, G in the
unsaturated range, matched within 0.3" (unique pairs).
Exposure-level alignment (initialisation + weak prior of every quadrant image): gnomonic about the pointing, Gaia =
M (pipeline) + t, weighted (Euclid PSF error + Gaia propagated error + 2 mas), 3 x 4-sigma clipping.  Every quadrant image
starts from it (the pipeline WCS is coherent across the focal plane); per-quadrant prior widths: see bulk_posterior.

Store interface: bp3m.pipeline.ground_stores (duck-typed), plus tele_xyz(unit): Euclid's barycentric position [AU, ICRS] per
exposure (Earth at mid-exposure + header POS_X/Y/Z), handed to the solver as image meta['tele_xyz'] -- the JWST convention
(jwst-integration: meta['tele_xyz'] from JWST_X/Y/Z), so HST / JWST / Euclid share one observer code path.
"""
from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

AU_KM = 1.495978707e8
MAS_PER_DEG = 3.6e6
USABLE_G = {560: (18.0, 20.7), 89: (16.0, 20.7)}     # unsaturated Gaia range per exposure time [G]
POINT_SPREAD = 0.005
MATCH_MAS = 300.0
ALIGN_FLOOR_MAS = 2.0
DEFAULT_ROOT = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/euclid')
_TAG = re.compile(r'EUC_VIS_SWL-CAT-(\d{6})-(\d{2,3})-(\d)-')


def unit_of(obs, dith, expn) -> int:
    return int(obs) * 10000 + int(dith) * 10 + int(expn)


def _gnom(ra, dec, ra0, dec0):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    a0, d0 = np.radians(ra0), np.radians(dec0)
    c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    xi = np.cos(dec) * np.sin(ra - a0) / c
    eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / c
    return np.degrees(xi) * MAS_PER_DEG, np.degrees(eta) * MAS_PER_DEG


def _ignom(xi_mas, eta_mas, ra0, dec0):
    x, y = np.radians(np.asarray(xi_mas) / MAS_PER_DEG), np.radians(np.asarray(eta_mas) / MAS_PER_DEG)
    a0, d0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0.0))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def _psf_cov_mas2(a_deg, b_deg, theta_deg):
    """SExtractor ERRAPSF / ERRBPSF_WORLD [deg] and ERRTHETAPSF_J2000 [deg, east of north] -> (xi, eta) covariance [mas^2]."""
    a, b = np.asarray(a_deg, float) * MAS_PER_DEG, np.asarray(b_deg, float) * MAS_PER_DEG
    th = np.radians(np.asarray(theta_deg, float))
    ux, uy = np.sin(th), np.cos(th)                     # major axis unit vector in (xi east, eta north)
    vx, vy = np.cos(th), -np.sin(th)
    cxx = a * a * ux * ux + b * b * vx * vx
    cyy = a * a * uy * uy + b * b * vy * vy
    cxy = a * a * ux * uy + b * b * vx * vy
    return cxx, cyy, cxy


def field_gaia_list_path(field_dir: Path) -> Path:
    """The Euclid prep's Gaia list: <field>/<release subdir>/<F>_gaia_files_euclid.json if present, else <F>_gaia_files.json."""
    field_dir = Path(field_dir)
    _eu = field_dir / _gaia_subdir() / f'{field_dir.name}_gaia_files_euclid.json'
    return _eu if _eu.exists() else field_dir / _gaia_subdir() / f'{field_dir.name}_gaia_files.json'


def calibrator_rule(rel=None) -> str:
    """12-03: the Euclid calibrator (matched_gaia) rule of the release.  DR3: v3_domain & 5p/6p (11-11 reference-domain rule).
    DR4 (12-03, user): the pop_fit quality rule q0 calibration grade, bp3m.gaia_quality.calibrator_mask (q0_clean & finite PM /
    parallax; no RUWE), the same function every DR4 calibration uses (ground x,y, Euclid NEP)."""
    from bp3m import gaia_release as GR
    r = GR.get(rel)
    if r.name == 'dr4':
        from bp3m.gaia_quality import RULE_ID
        return f'{RULE_ID} clean (bp3m.gaia_quality.calibrator_mask: astrom_ok & primary & C* not failed) & finite PM / parallax (DR4)'
    return f'v3_domain & astrometric_params_solved in {list(GR.astrometric_codes(r))} & finite PM / parallax'


def _field_gaia(field_dir: Path, model: str, gaia_list=None) -> pd.DataFrame:
    """Gaia calibrators of the Euclid prep: the run's corrected tables of the Gaia list (gaia_list, else field_gaia_list_path).
    12-03 (DR4 audit): release-aware -- each list entry must be a raw table of the run's release folder; its corrected copy is
    bp3m.gaia_release.model_copy_path (DR4: Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv; DR3: Gaia/corrected_bp3m/...); the stamp
    of every table is checked; the calibrator rule is calibrator_rule() (DR3 behaviour unchanged)."""
    from bp3m import gaia_release as GR
    field_dir = Path(field_dir)
    # 11-15: an Euclid-only Gaia list (<field>_gaia_files_euclid.json = the field's own list + the full-focal-plane boxes, written by
    # runs_1115/census_xmatch/gaia_fp_main.py) takes precedence, so the Euclid prep sees Gaia over the whole focal plane while the
    # field's HST list (<field>_gaia_files.json, read by every HST-only run) is never touched (user 11-15: no copies, nothing overwritten)
    gl = json.loads(Path(gaia_list or field_gaia_list_path(field_dir)).read_text())
    rel = GR.current()
    parts = []
    for p in gl:
        p = Path(p) if Path(p).is_absolute() else field_dir.parent / p
        c = GR.ensure_model_copy(p, model, rel) if rel.name == 'dr4' else GR.model_copy_path(p, model, rel)
        if not c.exists():
            raise FileNotFoundError(f'{field_dir.name}: corrected Gaia table missing: {c.name} (build the {model} tables first)')
        if rel.name == 'dr4':          # 12-03 (user): the one DR4 reader (sidecar + q0) and the DR4 epoch check
            from bp3m import gaia_quality as GQ
            df = GQ.load_dr4_gaia(c, dtype={'source_id': np.int64}, what='Euclid prep Gaia table')
            GQ.require_dr4_epoch(df, f'Euclid prep Gaia table {c.name}')
        else:
            df = pd.read_csv(c, dtype={'source_id': np.int64}, low_memory=False)
        GR.check_stamp(c, 'Euclid prep Gaia table', rel, df)
        parts.append(df)
    G = pd.concat(parts, ignore_index=True).drop_duplicates('source_id')
    _rf = os.environ.get('BP3M_RAMFIX') == '1'
    if _rf:
        del parts, df                # 12-16 RAMFIX: the per-table frames are not needed after the concat
    return _field_gaia_finish(G, field_dir, rel, _rf)


def _field_gaia_finish(G, field_dir, rel, _rf):
    """_field_gaia after the concat of the list's tables (12-16 store1: shared with the per-exposure store reader)."""
    from bp3m import gaia_release as GR
    if rel.name == 'dr4':
        # 12-09: the same reference-domain cut as every HST / ground consumer (user rule 11-11; d4k D3/D4): rows that are not q0
        # ref_ok or that d4k excludes (out of domain, corrupt G, input unavailable) lose their Gaia astrometry and are never
        # calibrators.  Before this the store used calibrator_mask only, which admitted d4k-excluded rows with RAW catalogue errors.
        from bp3m.gaia_model import apply_reference_domain as _ref_domain
        G = _ref_domain(G if _rf else G.copy(), f'{field_dir.name} Euclid calibrators')   # RAMFIX: G is this function's own frame
    ok = G.astrometric_params_solved.isin(GR.astrometric_codes(rel)) & G.pmra.notna() & G.parallax.notna()
    if rel.name == 'dr4':
        ok &= ~G['gaia_astrometry_dropped'].to_numpy(bool)
        if 'v3_domain' in G.columns:
            raise SystemExit(f'{field_dir.name}: a DR4 Gaia table carries v3_domain (a DR3 kernel column): DR3 corrections never apply to DR4')
        ok &= __import__('bp3m.gaia_quality', fromlist=['calibrator_mask']).calibrator_mask(G, f'{field_dir.name} Euclid calibrators')
    else:
        ok &= G.v3_domain.astype(str).str.strip().str.lower().eq('true')
    if _rf:
        # 12-16 RAMFIX: only the columns prepare_field reads (_propagate, gmag / source_id, match_carry and the column-presence
        # tests behind them: ref_epoch / Gaia_time, gaia_release, d4k_status, q0_ref_ok)
        from bp3m.gaia_quality import MATCH_CARRY_COLS as _MC
        _need = set(PREP_GAIA_COLS) | set(_MC)
        return G.loc[np.asarray(ok, bool), [c for c in G.columns if c in _need]].reset_index(drop=True)
    return G[ok].reset_index(drop=True)


# 12-16 RAMFIX: the Gaia columns prepare_field uses (with gaia_quality.MATCH_CARRY_COLS)
PREP_GAIA_COLS = ('source_id', 'ra', 'dec', 'pmra', 'pmdec', 'parallax', 'ra_error', 'dec_error', 'pmra_error', 'pmdec_error',
                  'parallax_error', 'gmag', 'ref_epoch', 'Gaia_time', 'gaia_release', 'd4k_status')


class _StoreGaia:
    """12-16 store1 (BP3M_GAIA_STORE=1): _field_gaia per exposure from the shared tiled store.  rows(...) == the RAMFIX
    G.iloc[_exposure_rows(G, ...)] of the whole-field _field_gaia table: the list's copies are read inside a disc about the
    pointing that bounds _exposure_rows' cap for EVERY row of the field (largest |pm| |dt| + 1.1 |parallax| of the field, from a
    whole-field read of those columns only), then the same concat / dedup / reference-domain / calibrator steps run on those rows
    and _exposure_rows selects exactly."""

    def __init__(self, field_dir: Path, model: str, gaia_list=None):
        from bp3m import gaia_release as GR, gaia_store as GS
        self.field_dir = Path(field_dir); self.field = self.field_dir.name
        gl = json.loads(Path(gaia_list or field_gaia_list_path(self.field_dir)).read_text())
        self.rel = GR.current()
        if self.rel.name != 'dr4':
            raise SystemExit('gaia store: DR4 only')
        self.copies = []
        for p in gl:
            p = Path(p) if Path(p).is_absolute() else self.field_dir.parent / p
            c = GR.ensure_model_copy(p, model, self.rel)
            if not c.exists():
                raise FileNotFoundError(f'{self.field}: corrected Gaia table missing: {c.name} (build the {model} tables first)')
            self.copies.append(c)
        # 12-16 store3: records + tiles of the list's copies (registered / built if missing; main process)
        from bp3m.gaia_store_build import ensure_field
        ensure_field(self.field, C=self.copies)
        fw = pd.concat(GS.copy_rows(self.field, self.copies, None, usecols=['source_id', 'pmra', 'pmdec', 'parallax', 'ref_epoch']),
                       ignore_index=True)
        self.max_pm = float(np.nanmax(np.nan_to_num(np.hypot(fw.pmra.to_numpy(float), fw.pmdec.to_numpy(float))))) if len(fw) else 0.0
        self.max_plx = float(np.nanmax(np.abs(np.nan_to_num(fw.parallax.to_numpy(float))))) if len(fw) else 0.0
        ep = fw['ref_epoch'].to_numpy(float) if 'ref_epoch' in fw.columns else np.array([self.rel.ref_epoch])
        ep = ep[np.isfinite(ep)]
        self.ep = (float(ep.min()), float(ep.max())) if len(ep) else (self.rel.ref_epoch, self.rel.ref_epoch)
        del fw

    def rows(self, ra, dec, ra0, dec0, mjd):
        from bp3m import gaia_release as GR, gaia_quality as GQ, gaia_store as GS
        a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
        a0, d0 = np.radians(ra0), np.radians(dec0)
        h = np.sin((d - d0) / 2) ** 2 + np.cos(d) * np.cos(d0) * np.sin((a - a0) / 2) ** 2
        rq = float(np.nanmax(np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))))
        t = (mjd - 51544.5) / 365.25 + 2000.0
        dt = max(abs(t - self.ep[0]), abs(t - self.ep[1])) + 0.1
        r = rq + (MATCH_MAS + self.max_pm * dt + 1.1 * self.max_plx) / MAS_PER_DEG + 10.0 / 3600 + 1.0 / 3600
        parts = GS.copy_rows(self.field, self.copies, GS.Footprint([(ra0, dec0, r)]), usecols=None)
        for c, df in zip(self.copies, parts):
            if len(df):
                GQ.require_dr4_epoch(df, f'Euclid prep Gaia table {c.name}')
            GR.check_stamp(c, 'Euclid prep Gaia table', self.rel, df)
        G = pd.concat(parts, ignore_index=True).drop_duplicates('source_id')
        del parts
        G = _field_gaia_finish(G, self.field_dir, self.rel, True)
        return G.iloc[_exposure_rows(G, ra, dec, ra0, dec0, mjd)].reset_index(drop=True)


def _exposure_rows(G, ra, dec, ra0, dec0, mjd):
    """12-16 RAMFIX: positions (into G) of the Gaia rows that can match a detection of one exposure: angular distance from the
    pointing <= the farthest detection + MATCH_MAS + each star's largest propagation shift to the exposure epoch (|pm| |dt| +
    1.1 |parallax|) + 10 arcsec.  Every other row lies farther than MATCH_MAS from all detections, so the nearest-neighbour
    matches (and every quantity computed from them) are those of the whole table."""
    def _sep(a, d):
        a, d = np.radians(np.asarray(a, float)), np.radians(np.asarray(d, float))
        a0, d0 = np.radians(ra0), np.radians(dec0)
        h = np.sin((d - d0) / 2) ** 2 + np.cos(d) * np.cos(d0) * np.sin((a - a0) / 2) ** 2
        return np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))
    rq = float(np.nanmax(_sep(ra, dec)))
    from bp3m.gaia_release import ref_epochs as _ref_epochs
    dt = np.abs((mjd - 51544.5) / 365.25 + 2000.0 - _ref_epochs(G)) + 0.1
    pm = np.nan_to_num(np.hypot(G.pmra.to_numpy(float), G.pmdec.to_numpy(float)))
    pad = (MATCH_MAS + pm * dt + 1.1 * np.abs(np.nan_to_num(G.parallax.to_numpy(float)))) / MAS_PER_DEG + 10.0 / 3600
    return np.flatnonzero(_sep(G.ra.to_numpy(float), G.dec.to_numpy(float)) <= rq + pad)


def _propagate(G, mjd_mid, pos_km):
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    import astropy.units as u
    t = Time(mjd_mid, format='mjd', scale='utc')
    b = get_body_barycentric('earth', t.tcb).xyz.to_value(u.AU) + np.asarray(pos_km, float) / AU_KM
    from bp3m.gaia_release import ref_epochs as _ref_epochs
    dt = t.tcb.jyear - _ref_epochs(G)            # 12-03: the table's own ref_epoch (DR4 2017.5); never a hard-coded 2016.0
    ra = np.radians(G.ra.to_numpy(float)); de = np.radians(G.dec.to_numpy(float))
    Pa = b[0] * np.sin(ra) - b[1] * np.cos(ra)
    Pd = b[0] * np.sin(de) * np.cos(ra) + b[1] * np.sin(de) * np.sin(ra) - b[2] * np.cos(de)
    plx = G.parallax.to_numpy(float)
    gra = G.ra.to_numpy(float) + (G.pmra.to_numpy(float) * dt + plx * Pa) / MAS_PER_DEG / np.cos(de)
    gde = G.dec.to_numpy(float) + (G.pmdec.to_numpy(float) * dt + plx * Pd) / MAS_PER_DEG
    # propagated position error (diagonal approximation; the init only needs weights)
    sg = np.sqrt(G.ra_error.to_numpy(float) ** 2 + (G.pmra_error.to_numpy(float) * dt) ** 2
                 + (G.parallax_error.to_numpy(float) * np.hypot(Pa, Pd)) ** 2)
    from bp3m.gaia_release import table_release as _trel
    if _trel(G) == 'dr4':                       # init weights only: 12-09 d4k (table errors as given) / explicit interim x 1.165
        from bp3m.gaia_model import GaiaModel, DR4_INTERIM, current as _gm_cur, d4k_status_of as _d4s, _check_d4k_status
        _m = _gm_cur() if _gm_cur().release == 'dr4' else GaiaModel.parse(DR4_INTERIM)
        _check_d4k_status(_m, _d4s(G), len(G), 'Euclid store init weights')
        sg = sg * (1.0 if _m.is_d4k else _m.inflate_factor)
    return gra, gde, sg


def _read_exposure(cat_path: Path):
    from astropy.io import fits
    rows = []
    with fits.open(cat_path, memmap=True) as h:
        P = h[0].header
        meta = dict(obs=int(P['OBS_ID']), dith=int(P['DITHOBS']), expn=int(P['EXPNUM']), exptime=float(P['EXPTIME']),
                    mjd=float(P['MJD-OBS']) + float(P['EXPTIME']) / 2.0 / 86400.0, ra0=float(P['RA']), dec0=float(P['DEC']),
                    pa=float(P['PA']), pos_km=(float(P['POS_X']), float(P['POS_Y']), float(P['POS_Z'])))
        if len(h) != 289:
            raise RuntimeError(f'{cat_path.name}: {len(h)} HDUs (expected 289 = primary + 144 x 2)')
        for det, i in enumerate(range(1, len(h), 2)):
            hd = fits.Header.fromstring('\n'.join(h[i].data[0][0]), sep='\n'); d = h[i + 1].data
            q = pd.DataFrame({'x': d['XPSF_IMAGE'].astype(float), 'y': d['YPSF_IMAGE'].astype(float),
                              'ra': d['ALPHAPSF_J2000'].astype(float), 'dec': d['DELTAPSF_J2000'].astype(float),
                              'err_a': d['ERRAPSF_WORLD'].astype(float), 'err_b': d['ERRBPSF_WORLD'].astype(float),
                              'err_th': d['ERRTHETAPSF_J2000'].astype(float),
                              'mag': d['MAG_PSF'].astype(float), 'magerr': d['MAGERR_PSF'].astype(float),
                              'sex_flags': d['FLAGS'].astype(int), 'spread_model': d['SPREAD_MODEL'].astype(float)})
            q['src_index'] = np.arange(len(q)); q['det'] = det; q['extname'] = hd['EXTNAME']
            rows.append(q)
    return meta, pd.concat(rows, ignore_index=True)


def _affine_fit(xp, yp, xg, yg, w):
    """xg = A xp + B yp + tx ; yg = C xp + D yp + ty (weighted LS).  Returns params, sigmas, residual rms."""
    X = np.c_[xp, yp, np.ones_like(xp)]
    Wx = X * w[:, None]
    N = X.T @ Wx
    px = np.linalg.solve(N, Wx.T @ xg); py = np.linalg.solve(N, Wx.T @ yg)
    rx = xg - X @ px; ry = yg - X @ py
    chi2 = float(np.sum(w * (rx ** 2 + ry ** 2))) / max(2 * len(xp) - 6, 1)
    cov = np.linalg.inv(N) * max(chi2, 1.0)
    s = np.sqrt(np.diag(cov))
    return px, py, s, rx, ry


def _no_link(p):
    if Path(p).is_symlink():
        raise RuntimeError(f'euclid prepare_field: {p} is a symlink: refusing to write through it')


def prepare_field(output_dir, field, euclid_dir=DEFAULT_ROOT, gaia_model=None, force=False, verbose=True, gaia_list=None):
    """Build <euclid_dir>/bp3m/<field>/ from the downloaded catalogues of the field manifest.  Returns the field root.
    gaia_model is required (11-28: the v3real4c default is gone); exposures reused from an existing prep must have been
    aligned with the same Gaia model (hard error otherwise -- rebuild with force=True)."""
    if not gaia_model:
        raise ValueError('euclid prepare_field: gaia_model is required (--euclid_gaia_model)')
    output_dir, euclid_dir = Path(output_dir), Path(euclid_dir)
    # 11-28 (Euclid agent, item 2): a calibrated store's units.csv / prep.json / quads / matched_gaia are (symlinks into) the
    # camera store; rewriting them would corrupt it and drop its 'calibrated' record.  Refuse, and never write through a link.
    _root0 = euclid_dir / 'bp3m' / field
    if _root0.exists() and is_calibrated_store(_root0):
        raise RuntimeError(f'euclid prepare_field: {_root0} is a CALIBRATED store (t13 / t14x / t14x2): its prep is not rebuilt '
                           f'here (use it as it is)')
    for _n in ('', 'units.csv', 'prep.json', 'quads', 'matched_gaia'):
        if (_root0 / _n).is_symlink():
            raise RuntimeError(f'euclid prepare_field: {_root0 / _n} is a symlink: refusing to write through it')
    man = euclid_dir / 'fields' / field / 'euclid_frames.csv'
    if not man.exists():
        raise FileNotFoundError(f'{field}: no Euclid manifest {man} (run euclid_fetch.py {field} first)')
    M = pd.read_csv(man)
    bad = M[~M.status.astype(str).str.startswith('ok')]
    if len(bad):
        raise RuntimeError(f'{field}: {len(bad)} manifest exposures not downloaded / valid: {bad.cat_file.tolist()[:5]}')
    root = euclid_dir / 'bp3m' / field
    (root / 'quads').mkdir(parents=True, exist_ok=True); (root / 'matched_gaia').mkdir(exist_ok=True)
    from bp3m import gaia_store as _gstore
    if _gstore.enabled():          # 12-16 store1: Gaia rows per exposure from the shared store (no whole-field table)
        _gstore.set_root(None, output_dir)        # store5: env BP3M_GAIA_STORE_ROOT, else <output_dir>/gaia_store
        G = None; _GS = _StoreGaia(output_dir / field, gaia_model, gaia_list)
    else:
        G = _field_gaia(output_dir / field, gaia_model, gaia_list) if gaia_list else _field_gaia(output_dir / field, gaia_model)
    U = []
    old = pd.read_csv(root / 'units.csv') if (root / 'units.csv').exists() and not force else None
    for k, r in enumerate(M.itertuples(), 1):
        cat = euclid_dir / 'store' / str(int(r.observation_id)) / r.cat_file
        mt = _TAG.search(r.cat_file)
        unit = unit_of(*mt.groups())
        if old is not None and unit in set(old.unit) and (root / 'quads' / f'{unit}.parquet').exists() \
                and str(old.set_index('unit').loc[unit, 'cat_file']) == r.cat_file:
            _gm_old = old.set_index('unit').loc[unit].get('gaia_model') if 'gaia_model' in old.columns else None
            if _gm_old is not None and str(_gm_old) != str(gaia_model):
                raise RuntimeError(f'{field}: Euclid exposure {unit} was prepared with Gaia model {_gm_old}, not '
                                   f'{gaia_model} (--euclid_gaia_model); rebuild the prep (force) instead of mixing models')
            U.append(old.set_index('unit').loc[unit].to_dict() | {'unit': unit}); continue
        meta, Q = _read_exposure(cat)
        if unit_of(meta['obs'], meta['dith'], meta['expn']) != unit:
            raise RuntimeError(f'{r.cat_file}: header OBS_ID/DITHOBS/EXPNUM disagree with the file name')
        Q = Q[(Q['sex_flags'] <= 3) & np.isfinite(Q.x) & np.isfinite(Q.ra) & (Q.mag < 90) & (Q.err_a > 0)].reset_index(drop=True)
        cxx, cyy, cxy = _psf_cov_mas2(Q.err_a, Q.err_b, Q.err_th)
        Q['cov_xx'], Q['cov_yy'], Q['cov_xy'] = cxx, cyy, cxy
        # Gaia calibrators at the exposure epoch for the L2 observer
        # 12-16 RAMFIX: only the Gaia rows that can match this exposure (_exposure_rows) -- same matches, no whole-table temporaries
        if G is None:
            Gx = _GS.rows(Q.ra, Q.dec, meta['ra0'], meta['dec0'], meta['mjd'])
        else:
            Gx = G.iloc[_exposure_rows(G, Q.ra, Q.dec, meta['ra0'], meta['dec0'], meta['mjd'])].reset_index(drop=True) \
                if os.environ.get('BP3M_RAMFIX') == '1' else G
        gra, gde, sg = _propagate(Gx, meta['mjd'], meta['pos_km'])
        from scipy.spatial import cKDTree
        gx, gy = _gnom(gra, gde, meta['ra0'], meta['dec0'])
        px, py = _gnom(Q.ra, Q.dec, meta['ra0'], meta['dec0'])
        dd, j = cKDTree(np.c_[gx, gy]).query(np.c_[px, py], distance_upper_bound=MATCH_MAS)
        m = np.isfinite(dd)
        P = pd.DataFrame({'i': np.where(m)[0], 'gi': j[m], 'dd': dd[m]}).sort_values('dd').drop_duplicates('gi')
        P['G'] = Gx.gmag.to_numpy()[P.gi]
        et = 560 if meta['exptime'] > 300 else 89
        lo, hi = USABLE_G[et]
        point = (Q.spread_model.abs() < POINT_SPREAD).to_numpy()
        good = point[P.i] & (P.G >= lo).to_numpy() & (P.G < hi).to_numpy()
        C = P[good]
        # saturation cut in MAG_PSF: G_lo + median(MAG_PSF - G) of the calibrators
        if len(C) < 20:
            raise RuntimeError(f'{r.cat_file}: only {len(C)} Gaia calibrators -- outside the field Gaia coverage?')
        zp = float(np.median(Q.mag.to_numpy()[C.i] - C.G.to_numpy()))
        mag_sat = lo + zp
        # exposure-level affine, 3 x 4-sigma clipping
        w_e = (Q.cov_xx.to_numpy()[C.i] + Q.cov_yy.to_numpy()[C.i]) / 2 + sg[C.gi] ** 2 + ALIGN_FLOOR_MAS ** 2
        keep = np.ones(len(C), bool)
        for _ in range(3):
            prm_x, prm_y, s, rx, ry = _affine_fit(px[C.i][keep], py[C.i][keep], gx[C.gi][keep], gy[C.gi][keep], 1 / w_e[keep])
            rall_x = gx[C.gi] - (prm_x[0] * px[C.i] + prm_x[1] * py[C.i] + prm_x[2])
            rall_y = gy[C.gi] - (prm_y[0] * px[C.i] + prm_y[1] * py[C.i] + prm_y[2])
            keep = np.hypot(rall_x, rall_y) / np.sqrt(w_e) < 4.0
        rms = float(np.sqrt(np.mean(rx ** 2 + ry ** 2) / 2))
        # aligned sky positions (all detections, still at the Euclid epoch)
        xa = prm_x[0] * px + prm_x[1] * py + prm_x[2]; ya = prm_y[0] * px + prm_y[1] * py + prm_y[2]
        Q['ra_al'], Q['dec_al'] = _ignom(xa, ya, meta['ra0'], meta['dec0'])
        Q['saturated_cut'] = Q.mag < mag_sat
        _no_link(root / 'quads' / f'{unit}.parquet'); _no_link(root / 'matched_gaia' / f'{unit}.parquet')
        Q.drop(columns=['err_a', 'err_b', 'err_th']).to_parquet(root / 'quads' / f'{unit}.parquet')
        mg = pd.DataFrame({'det': Q.det.to_numpy()[C.i][keep], 'src_index': Q.src_index.to_numpy()[C.i][keep],
                           'gaia_source_id': Gx.source_id.to_numpy()[C.gi][keep].astype(str)})
        # 12-03 (user): DR4 matched tables carry q0 class / C* / crowding of each Gaia star ({} on DR3: unchanged)
        for _c, _v in __import__('bp3m.gaia_quality', fromlist=['match_carry']).match_carry(
                Gx.reset_index(drop=True), C.gi.to_numpy()[keep], what=f'Euclid unit {unit} matched_gaia').items():
            mg[_c] = _v
        mg.to_parquet(root / 'matched_gaia' / f'{unit}.parquet')
        row = dict(unit=unit, obs=meta['obs'], dith=meta['dith'], expn=meta['expn'], exptime=meta['exptime'],
                   mjd=meta['mjd'], ra0=meta['ra0'], dec0=meta['dec0'], pa=meta['pa'],
                   obs_dx_au=meta['pos_km'][0] / AU_KM, obs_dy_au=meta['pos_km'][1] / AU_KM, obs_dz_au=meta['pos_km'][2] / AU_KM,
                   zp_magpsf_minus_G=zp, mag_sat=mag_sat, A=prm_x[0], B=prm_x[1], tx_mas=prm_x[2], C=prm_y[0], D=prm_y[1],
                   ty_mas=prm_y[2], sigma_A=s[0], sigma_B=s[1], sigma_tx_mas=s[2], n_cal=int(keep.sum()), n_cal_all=len(C),
                   rms_mas=rms, n_det=len(Q), cat_file=r.cat_file, gaia_model=gaia_model)
        U.append(row)
        if verbose:
            print(f'  euclid prep [{k}/{len(M)}] {unit} ({meta["exptime"]:.0f} s): {len(Q)} detections, {int(keep.sum())}/{len(C)} '
                  f'Gaia calibrators, rms {rms:.1f} mas/axis, MAG_PSF sat cut {mag_sat:.2f}', flush=True)
    _no_link(root / 'units.csv'); _no_link(root / 'prep.json')
    pd.DataFrame(U).sort_values('unit').to_csv(root / 'units.csv', index=False)
    from bp3m import gaia_release as _GR
    _rel = ({} if _GR.current().name == 'dr3' else      # DR3 prep.json unchanged (unstamped = DR3)
            dict(gaia_release=_GR.current().name, gaia_ref_epoch=_GR.current().ref_epoch,
                 gaia_list=str(gaia_list or field_gaia_list_path(output_dir / field)), calibrator_rule=calibrator_rule()))
    (root / 'prep.json').write_text(json.dumps(dict(field=field, gaia_model=gaia_model, n_units=len(U), manifest=str(man), **_rel,
                                                    distortion='pipeline TPV (ALPHAPSF/DELTAPSF); bp3m fits linear terms',
                                                    usable_G=USABLE_G, point_spread=POINT_SPREAD), indent=1))
    return root


CAL_T14X2 = 'calibration_t14x2.json'          # the t14x2 store's file (11-28); stores of later versions carry their own


def store_version(root) -> "str | None":
    """The store's DECLARED version: t13.json 'version' (e.g. 't14x2', 't14x2h', 't14x2hy'), or None."""
    f = Path(root) / 't13.json'
    if not f.exists():
        return None
    return json.loads(f.read_text()).get('version') or None


def calibration_file(root) -> "Path | None":
    """11-29 (Euclid agent): the store's calibration provenance file, chosen by its DECLARED version -- never by trying names
    in turn: calibration_<store_version>.json.  A store with a declared version but without that file while another
    calibration_<v>.json is present is a hard error (version / file mismatch); without any: None (older stores, t13j / t14x).
    A store without a declared version (no t13.json): its single calibration_<v>.json, if exactly one (two or more is an
    error: ambiguous)."""
    r = Path(root)
    present = sorted(p.name for p in r.glob('calibration_*.json'))
    v = store_version(r)
    if v is not None:
        f = r / f'calibration_{v}.json'
        if f.exists():
            return f
        if present:
            raise ValueError(f'Euclid store {r}: declared version {v} but no calibration_{v}.json (present: {present})')
        return None
    if len(present) > 1:
        raise ValueError(f'Euclid store {r}: no declared version (t13.json) and several calibration files {present}')
    return r / present[0] if present else None
_FLOOR_RE = re.compile(r'BP3M_EUCLID_FLOOR_MAS\s*=\s*([0-9.eE+-]+)')


def store_floor_mas(root):
    """The detection floor [mas] a calibrated store was built for (11-28, E3): t13.json 'floor_env' and / or
    calibration_t14x2.json 'floor_env_required' ('BP3M_EUCLID_FLOOR_MAS=<v> ...': the calibrated covariances already carry the
    error model, so the 2 mas first-look default would double count).  None when the store declares none; an unparsed value
    or two declarations that disagree are errors."""
    vals = []
    _cf = calibration_file(root)
    for name, key in (('t13.json', 'floor_env'), ((_cf.name if _cf is not None else None), 'floor_env_required')):
        if name is None:
            continue
        f = Path(root) / name
        if not f.exists():
            continue
        fe = json.loads(f.read_text()).get(key)
        if fe in (None, ''):
            continue
        m = _FLOOR_RE.match(str(fe).strip())
        if m is None:
            raise ValueError(f'{f}: unparsed {key} {fe!r} (expected BP3M_EUCLID_FLOOR_MAS=<mas>)')
        vals.append((name, float(m.group(1))))
    if len({v for _, v in vals}) > 1:
        raise ValueError(f'{root}: the store declares different floors {vals}')
    return vals[0][1] if vals else None


def is_calibrated_store(root) -> bool:
    """A calibrated (camera-model) store: t13.json / calibration_t14x2.json present, a 'calibrated' key in prep.json, or
    units.csv / prep.json / quads / matched_gaia symlinked into another (camera) store."""
    r = Path(root)
    if (r / 't13.json').exists() or any(r.glob('calibration_*.json')):
        return True
    if any((r / n).is_symlink() for n in ('units.csv', 'prep.json', 'quads', 'matched_gaia')):
        return True
    try:
        return 'calibrated' in json.loads((r / 'prep.json').read_text())
    except (FileNotFoundError, ValueError):
        return False


def run_gaia_tag():
    """The run's corrected-Gaia table tag (the <model> of Gaia/corrected*/..._gaiacorr_<model>.csv in the override list), or
    None when the run uses no corrected tables.  Mixed tags are an error."""
    from bp3m.gaia_model import override_files
    tags = {m.group(1) for m in (re.search(r'_gaiacorr_(.+)\.csv$', str(p)) for p in (override_files() or [])) if m}
    if len(tags) > 1:
        raise ValueError(f'the run\'s Gaia tables mix models: {sorted(tags)}')
    return next(iter(tags), None)


def resolve_euclid_gaia_model(cli_value, root):
    """11-28 (Euclid agent, item 3): --euclid_gaia_model defaults to the RUN's corrected-Gaia model; an explicit value must
    equal it, and an existing store prep (prep.json gaia_model) must equal it too (hard errors).
    12-03: the prep's Gaia release (prep.json gaia_release; none = DR3) must be the run's, both ways."""
    run = run_gaia_tag()
    if cli_value is not None and run is not None and str(cli_value) != run:
        raise SystemExit(f'--euclid_gaia_model {cli_value} differs from the run\'s Gaia model {run}')
    gm = cli_value if cli_value is not None else run
    if gm is None:
        raise SystemExit('--use_euclid: no corrected Gaia tables in this run and no --euclid_gaia_model (the Euclid exposures '
                         'must be aligned to a named Gaia model)')
    pj = Path(root) / 'prep.json'
    if pj.exists():
        P = json.loads(pj.read_text())
        rec = P.get('gaia_model')
        from bp3m.gaia_release import is_dr4 as _is_dr4, current as _gr_cur
        # unstamped preps: DR3 by convention, except a prep on the DR4 tpb tables (dr4-1202 preps carry gaia_model tpb only)
        prel = str(P.get('gaia_release') or ('dr4' if str(rec) == 'tpb' else 'dr3')).lower()
        if prel != _gr_cur().name:
            raise SystemExit(f'Euclid store {root}: prep.json is Gaia {prel.upper()} but this run uses Gaia {_gr_cur().name.upper()} '
                             f'(DR3 and DR4 stores are never mixed; build the store on the run\'s release)')
        if _is_dr4() and str(rec) != str(gm):    # 12-02: a DR4 run never adopts a prep that does not record the DR4 tpb tables
            raise SystemExit(f'Euclid store {root}: prep.json gaia_model {rec} is not the DR4 run\'s {gm} (a DR3 prep; re-prep on DR4)')
        if rec is not None and str(rec) != str(gm):
            raise SystemExit(f'Euclid store {root}: prep.json gaia_model {rec} differs from {gm}')
    return gm


# 12-03 (user: "the current imperfect Euclid calibration may be used as a STOP-GAP" while the DR4 Gaia systematics model is built):
# a DR4 store whose calibration declares itself PROVISIONAL (calibration_<version>.json 'provisional': {'id', 'reason'}) is used by
# a DR4 run ONLY when the run names that id (bp3m_run --euclid_provisional_calibration ID, or this variable); recorded in
# run_config (gaia_provisional + euclid_stores[...].calibration.provisional).  Never a silent fallback.
PROVISIONAL_ENV = 'BP3M_EUCLID_PROVISIONAL_CAL'


def _check_dr4_calibration(root, f, c, run):
    """DR4 run x calibrated store (12-03).  The store must have been BUILT on Gaia DR4 (calibration gaia_release dr4, store prep on
    the run's table tag); a camera / error model trained with a Gaia model other than the run's (gaia_model_spec) must be declared
    provisional; a provisional calibration needs the explicit opt-in (PROVISIONAL_ENV / --euclid_provisional_calibration)."""
    import os
    from bp3m.gaia_model import current as _gm_cur
    if str(c.get('gaia_release') or 'dr3').lower() != 'dr4':
        raise SystemExit(f'{f}: the store was built on Gaia {str(c.get("gaia_release") or "dr3").upper()} (no gaia_release dr4): a DR4 run '
                         f'needs a store whose Gaia matches / exposure alignment were made on Gaia DR4')
    if str(c.get('gaia_model_store')) != str(run):
        raise SystemExit(f'{f}: store Gaia tables {c.get("gaia_model_store")} differ from the run\'s {run}')
    prov = c.get('provisional') or None
    spec_run = _gm_cur().spec
    if c.get('gaia_model_spec') != spec_run and not prov:
        raise SystemExit(f'{f}: the camera / error model were trained with Gaia model {c.get("gaia_model_spec")!r}, not the run\'s '
                         f'{spec_run!r}, and the calibration is not declared provisional')
    if prov:
        pid = str(prov.get('id') or '')
        if not pid:
            raise SystemExit(f'{f}: provisional calibration without an id')
        got = os.environ.get(PROVISIONAL_ENV, '')
        if got != pid:
            raise SystemExit(f'Euclid store {root}: calibration {pid} is PROVISIONAL ({prov.get("reason")}); a Gaia DR4 run uses it only '
                             f'when asked: --euclid_provisional_calibration {pid} (env {PROVISIONAL_ENV}={pid}); now '
                             f'{got or "unset"}')
        print(f'  Euclid store {Path(root).name}: PROVISIONAL calibration {pid} accepted ({PROVISIONAL_ENV}): {prov.get("reason")}')


def check_store_provenance(root, label='euclid'):
    """11-28 (Euclid agent, item 5): a store with calibration_t14x2.json must be NEP-only (nep_only true) and aligned to the
    run's Gaia model (hard errors).  Older calibrated stores (t13j / t14x, no calibration_t14x2.json) keep working with a
    WARNING.  Returns the calibration record (digest) or None."""
    f = calibration_file(root)
    if f is None:
        if is_calibrated_store(root):
            from bp3m.gaia_release import is_dr4 as _is_dr4
            if _is_dr4():                        # 12-02 (user): no DR3-calibrated product on a DR4 run, never only a warning
                raise SystemExit(f'Euclid store {root} (version {store_version(root)}): no calibration_<version>.json, so its '
                                 f'Gaia model cannot be verified; a DR4 run needs a store calibrated on Gaia DR4')
            print(f'  WARNING: Euclid store {root} (version {store_version(root)}) has no calibration_<version>.json: its '
                  f'calibration provenance (camera / error model / '
                  f'NEP-only training / Gaia model) can NOT be verified')
        return None
    c = json.loads(f.read_text())
    if c.get('nep_only') is not True:
        raise ValueError(f'{f}: nep_only is {c.get("nep_only")!r}: the camera / error model must be trained on NEP only')
    run = run_gaia_tag()
    from bp3m.gaia_release import is_dr4 as _is_dr4
    if _is_dr4():
        _check_dr4_calibration(root, f, c, run)          # 12-03: DR4 store + explicit provisional opt-in
        check_fp_registration(root, f, c)                # 12-07: pixel-defined focal plane
        return calibration_digest(root)
    if str(c.get('gaia_release') or 'dr3').lower() != 'dr3':
        raise SystemExit(f'{f}: a Gaia {str(c.get("gaia_release")).upper()} store on a Gaia DR3 run')
    gm = c.get('gaia_model')
    if gm is None or run is None or str(gm) != str(run):
        raise ValueError(f'{f}: store Gaia model {gm} differs from the run\'s {run}')
    check_fp_registration(root, f, c)                    # 12-07: pixel-defined focal plane
    return calibration_digest(root)


LEGACY_FP_ENV = 'BP3M_EUCLID_ALLOW_LEGACY_FP'


def check_fp_registration(root, f, c):
    """12-07 (user-confirmed 12-06 night): the camera's focal-plane coordinates must be the PIXEL-defined ones (bp3m.pipeline.euclid_fp):
    the legacy apply step referenced fp to the header RA/DEC, which is the apparent (annually aberrated) pointing, so every fp-dependent
    camera term (static map, fp polynomials, map-mode loadings) was misregistered by the aberration difference to the NEP training visits
    (~39" in the southern fields).  A camera-corrected store must record fp_registration.kind == 'pixel' in its calibration file; older
    stores are refused unless the run sets BP3M_EUCLID_ALLOW_LEGACY_FP=1 (recorded by run_provenance)."""
    import os
    reg = c.get('fp_registration') or {}
    if reg.get('kind') == 'pixel':
        return
    if os.environ.get(LEGACY_FP_ENV, '') == '1':
        print(f'  WARNING: Euclid store {root}: legacy header-referenced focal plane (no fp_registration in {Path(f).name}); '
              f'accepted because {LEGACY_FP_ENV}=1')
        return
    raise SystemExit(f'Euclid store {root}: {Path(f).name} has no pixel-defined focal plane (fp_registration.kind == "pixel"); the camera '
                     f'terms of this store were evaluated at the header-aberrated fp.  Rebuild the store with euclid_fp (--fp_ref) or set '
                     f'{LEGACY_FP_ENV}=1 to use it knowingly')


def calibration_digest(root):
    """run_config record of a store's calibration_t14x2.json: ids, the sha256 of every input (camera, pixel base, E1, F8 /
    E2 table, ...) and of every output quad file (None when the file is absent)."""
    f = calibration_file(root)
    if f is None:
        return None
    c = json.loads(f.read_text())
    return {'file': str(f.resolve()), 'store_version': store_version(root), 'name': c.get('name'), 'gaia_model': c.get('gaia_model'), 'camera_id': c.get('camera_id'),
            'error_model_id': c.get('error_model_id'), 'nep_only': c.get('nep_only'),
            'inputs': {str(i.get('role')): i.get('sha256') for i in (c.get('inputs') or [])},
            'output_quads': c.get('output_quads'),
            # 12-03: DR4 stores only (DR3 digests unchanged): release, table tag, training model, provisional record
            **{k: c.get(k) for k in ('gaia_release', 'gaia_model_store', 'gaia_model_spec', 'gaia_ref_epoch', 'provisional', 'fp_registration', 'step2') if k in c}}


from bp3m.pipeline.ground_stores import StoreBase as _StoreBase   # noqa: E402  (12-09: capability defaults)


class EuclidStore(_StoreBase):
    """Euclid VIS store (store interface of bp3m.pipeline.ground_stores).  unit = exposure, det = quadrant (0-143).

    Capabilities (12-09 step 0 of the Roman integration; before, these were 'euclid' label-prefix gates in data_loader_ground,
    the solver and telescopes): filled from the Euclid environment variables, read at call time exactly where the gates read them."""
    frame = 'sky'
    exposure_group_family = 'euclid'            # all euclid* labels share one family (the old gate grouped every euclid* image by expnum)
    group_sigma_env = 'BP3M_EUCLID_GROUP_SIGMA'
    test3_astrom_only = True                    # BP3M_EUCLID_TEST3 / _TEST3_PT / _TEST3_CLASSES (solver)
    gaia_list_label = 'euclid'
    gaia_list_env = 'BP3M_EUCLID_GAIA_LIST'
    N_QUAD = 144

    def detectors(self, unit):
        return range(self.N_QUAD)

    def exposure_frame(self):
        import os as _o
        return _o.environ.get('BP3M_EUCLID_EXPFRAME') == '1'

    def expand_detectors(self, all_units=False):
        """(all_dets, all_units): BP3M_EUCLID_ALLQUADS / BP3M_EUCLID_ALLUNITS (11-13 / 11-18), all_units=True = telescope mode
        without HST (11-24).  Same hard errors as before."""
        import os as _o
        _au, _aq = _o.environ.get('BP3M_EUCLID_ALLUNITS') == '1', _o.environ.get('BP3M_EUCLID_ALLQUADS') == '1'
        if _au and not _aq:
            raise SystemExit('BP3M_EUCLID_ALLUNITS=1 needs BP3M_EUCLID_ALLQUADS=1 (and BP3M_EUCLID_EXPFRAME=1)')
        allq = _aq or bool(all_units)
        if allq and not self.exposure_frame():
            raise SystemExit('BP3M_EUCLID_ALLQUADS=1 needs BP3M_EUCLID_EXPFRAME=1 (exposure-frame quadrants + exposure groups)')
        return allq, allq and (_au or bool(all_units))

    def detector_list(self):
        import os as _o
        return _o.environ.get('BP3M_EUCLID_QUAD_LIST', '')

    def corr_noise(self):
        from bp3m.data_loader_ground import load_corr_noise
        return load_corr_noise()

    def corr_noise_groups(self, unit, det):
        return int(det), int(self.units.loc[int(unit)].obs)          # (quadrant, Euclid visit)

    def mode_store(self):
        import os as _o
        if not _o.environ.get('BP3M_EUCLID_MODES'):
            return None
        from bp3m.data_loader_ground import EuclidModeStore
        return EuclidModeStore(self.root)

    def gaia_2p(self):
        import os as _o
        return _o.environ.get('BP3M_EUCLID_GAIA2P') == '1'

    def gaia_only_join_error(self):
        if not self.exposure_frame():
            return 'Euclid needs BP3M_EUCLID_EXPFRAME=1 (exposure frame + exposure groups)'
        return None

    label = 'euclid'
    title = 'HST x Euclid VIS cross-match'
    step = '4f'
    pscale_mas = 100.0            # VIS 0.1"/px pseudo-pixels
    pos_floor_mas = 2.0           # added in quadrature to the PSFEx position covariance (first look 11-12: ~1.9 mas excess)
    half_deg = 0.55               # VIS focal plane half-diagonal: per-HST-image exposure gate
    # per-quadrant prior widths BEFORE x prior_inflate (bulk_posterior): rotation / scale ~ 2e-6 (0.4 mas at the quadrant
    # edge), pointing 1 mas -> with the default x10: 2e-5 and 10 mas, wide against the pipeline's per-quadrant offsets
    # (rsd 1-2.5 mas, 11-12 first look)
    quad_sigma_abcd = 2e-6
    quad_sigma_pointing_mas = 1.0

    def __init__(self, field_root, tag=None):
        self.root = Path(field_root)
        # tagged variant (user 2026-11-15: Euclid variants live in the MAIN field folder, no field copies): every product
        # name follows the label -> matched_euclid_<tag>*.csv, xmatch_euclid_<tag>_status.json, images euclid_<tag>_<unit>_<det>
        self.tag = tag or None
        # measured detection floor (11-15 errcal: 0.75 mas, inflation 1, flat in magnitude): BP3M_EUCLID_FLOOR_MAS overrides the
        # 11-12 first-look 2.0 mas; recorded on the instance so run logs show it
        import os as _os
        # 11-28 (audit E3): a calibrated store says which floor its error model was built for (t13.json 'floor_env', e.g.
        # 'BP3M_EUCLID_FLOOR_MAS=0': the calibrated errors already include it).  That value is used; an environment value
        # that differs is a hard error (before, a missing env silently added the 2 mas first-look floor on top).
        self.store_floor_mas = store_floor_mas(self.root)
        _env = _os.environ.get('BP3M_EUCLID_FLOOR_MAS')
        if self.store_floor_mas is None and is_calibrated_store(self.root):
            raise ValueError(f'EuclidStore {self.root}: a calibrated store that declares no floor (t13.json floor_env / '
                             f'calibration_<version>.json floor_env_required): the 2 mas default would double count its error model')
        if self.store_floor_mas is not None:
            if _env not in (None, '') and abs(float(_env) - self.store_floor_mas) > 1e-12:
                raise ValueError(f'EuclidStore {self.root}: BP3M_EUCLID_FLOOR_MAS={_env} differs from the store calibration\'s '
                                 f'declared floor ({self.store_floor_mas:g} mas)')
            self.pos_floor_mas = self.store_floor_mas
            print(f'  EuclidStore: position floor {self.pos_floor_mas:g} mas (store calibration\'s declared floor)')
        elif _env:
            self.pos_floor_mas = float(_env)
            print(f'  EuclidStore: position floor {self.pos_floor_mas:g} mas (BP3M_EUCLID_FLOOR_MAS)')
        if self.tag:
            import re as _re
            if not _re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', self.tag) or _re.fullmatch(r'v\d+', self.tag):
                raise ValueError(f'euclid tag must be alphanumeric, start with a letter and not look like a version (v<N>), got {tag!r}')
            self.label = f'euclid_{self.tag}'
        self.calibration = check_store_provenance(self.root)      # 11-28: NEP-only + run's Gaia model, or a WARNING
        self.units = pd.read_csv(self.root / 'units.csv').set_index('unit')
        self._q, self._fp, self._tele = {}, {}, {}

    def _quads(self, unit):
        unit = int(unit)
        if unit not in self._q:
            self._q = {unit: pd.read_parquet(self.root / 'quads' / f'{unit}.parquet')}   # one exposure in memory
        return self._q[unit]

    def observer_offset_au(self, unit):
        u = self.units.loc[int(unit)]
        return np.array([u.obs_dx_au, u.obs_dy_au, u.obs_dz_au], float)

    def tele_xyz(self, unit):
        """Barycentric ICRS position [AU] of Euclid at the exposure's mid-time: barycentric Earth (astropy, as
        get_tele_position) + the header POS_X/Y/Z offset.  Same meaning as the JWST loaders' meta['tele_xyz'] (which reads
        JWST_X/Y/Z), so the solver's observer handling is one code path; checked 11-12: the offset points along the
        Earth's heliocentric direction (L2), i.e. equatorial ICRS."""
        unit = int(unit)
        if unit not in self._tele:
            from astropy.time import Time
            from bp3m.astro_utils import get_tele_position
            u = self.units.loc[unit]
            xyz = get_tele_position(Time(float(u.mjd), format='mjd'), curr_id='earth') + self.observer_offset_au(unit)
            if not (np.all(np.isfinite(xyz)) and 0.5 < np.linalg.norm(xyz) < 1.5):
                raise RuntimeError(f'Euclid unit {unit}: implausible observer position {xyz}')
            self._tele[unit] = xyz
        return self._tele[unit]

    def inventory(self, ra, dec, radius_deg):
        U = self.units.reset_index()
        sep = np.hypot((U.ra0 - ra) * np.cos(np.radians(dec)), U.dec0 - dec)
        out = U[sep < radius_deg + self.half_deg][['unit', 'mjd', 'ra0', 'dec0']].copy()
        out['sep_deg'] = sep[sep < radius_deg + self.half_deg]
        return out.reset_index(drop=True)

    def extended_star_ids(self, matches, thresh=POINT_SPREAD):
        """Faint HST+Euclid stars (star_id < 0) whose MEDIAN SPREAD_MODEL over their matched VIS detections exceeds thresh
        (point-like = |SPREAD_MODEL| < POINT_SPREAD, the calibrator definition).  User 2026-11-15: galaxies stay OUT of the
        alignment until their centroid systematics are understood (11-14 centroid swap: as alignment stars they moved faint member
        PMs by 0.01-0.04 mas/yr).  Inclusive on purpose: compact stars Euclid calls extended (Ret II: 91 of 203 'galaxies' with
        Re < 1.5 px) also leave the alignment, which costs alignment stars but cannot bias the frame.  Gaia stars are untouched.
        Returns (set of star ids, dict of counts)."""
        L = self.label
        k = [f'{L}_expnum', f'{L}_ext', f'{L}_src_index']
        m = matches[k + ['star_id', 'is_gaia']].drop_duplicates(k)
        parts = []
        for unit, g in m.groupby(f'{L}_expnum'):
            Q = self._quads(unit)[['det', 'src_index', 'spread_model']]
            parts.append(g.merge(Q, left_on=[f'{L}_ext', f'{L}_src_index'], right_on=['det', 'src_index'], how='left')
                         [['star_id', 'is_gaia', 'spread_model']])
        if not parts:
            return set(), dict(n_faint=0, n_faint_extended=0, n_gaia_extended_untouched=0, n_no_spread=0)
        S = pd.concat(parts, ignore_index=True)
        med = S.groupby('star_id').agg(spread=('spread_model', 'median'), gaia=('is_gaia', 'first'))
        g = med.gaia.astype(bool).to_numpy(); sid = med.index.to_numpy(np.int64)
        ext = (med.spread > thresh).to_numpy()
        ids = set(sid[ext & ~g & (sid < 0)].tolist())
        return ids, dict(n_faint=int((~g).sum()), n_faint_extended=len(ids), n_gaia_extended_untouched=int((ext & g).sum()),
                         n_no_spread=int(med.spread.isna().sum()))

    def footprints(self, unit):
        Q = self._quads(unit)
        return (Q.groupby('det').agg(ra_min=('ra_al', 'min'), ra_max=('ra_al', 'max'), dec_min=('dec_al', 'min'),
                                     dec_max=('dec_al', 'max'), n_src=('ra', 'size')).reset_index())

    # ── 11-19 (src_1119_ev4, coordinator-approved): saturated-star fragments, opt-in BP3M_EUCLID_SATFRAG=1 ──────────────────────
    # In exposure u a star brighter than mag_sat(u) is saturated and cut (saturated_cut is a magnitude cut only), but the long exposures
    # keep VIS ~21-22 FRAGMENTS of its core 20-400 mas away (HVS3: 4 of its 7 merged Euclid detections).  With the switch on, every
    # detection of u within R of a star saturated in u and more than SATFRAG_DM mag fainter than that star is dropped here, so the anchor,
    # the class-aware / direct match, v2 and the likelihood all see the same detections.  Saturated-in-u stars: (i) store detections of the
    # SHORT exposures with VIS < mag_sat(u); (ii) Gaia stars of BP3M_EUCLID_GAIA_LIST (all of them, also out-of-domain ones: masking only)
    # with G + zp_magpsf_minus_G(u) < mag_sat(u) + SATFRAG_GMARGIN, 5D-propagated to the exposure epoch for the Euclid observer.
    # R = SATFRAG_R0 x 10^(0.2 max(0, mag_sat - 2 - m)), capped at SATFRAG_RMAX.  Off: nothing here runs (bit-identical).
    SATFRAG_R0_AS, SATFRAG_RMAX_AS, SATFRAG_DM, SATFRAG_GMARGIN = 1.0, 5.0, 1.0, 0.3
    # 11-19 (src_1119_ev5): the short-exposure bright list is SOURCES (detections of the short exposures merged within SATFRAG_MERGE_AS),
    # kept only if POINT-LIKE by the source-level median SPREAD_MODEL over its short-exposure detections (<= SATFRAG_SPREAD) -- bright
    # galaxies are not saturated stars (COSMOS 11-19 dry count: they masked faint galaxy pairings); the masked area is deduplicated
    SATFRAG_MERGE_AS, SATFRAG_SPREAD = 0.3, 0.005

    def _satfrag_on(self):
        import os as _o
        return _o.environ.get('BP3M_EUCLID_SATFRAG', '') == '1'

    def _satfrag_sources(self):
        """Cached (short-exposure bright detections, Gaia bright rows) for the whole store."""
        if getattr(self, '_sf_src', None) is not None:
            return self._sf_src
        import os as _o, json as _j
        U = self.units
        msat_max = float(U.mag_sat.max())
        short = U.index[U.mag_sat < msat_max - 1.0]
        S = []
        for u in short:
            q = pd.read_parquet(self.root / 'quads' / f'{int(u)}.parquet', columns=['ra_al', 'dec_al', 'mag', 'spread_model', 'saturated_cut'])
            q = q[~q.saturated_cut & (q.mag < msat_max)]
            S.append(pd.DataFrame({'ra': q.ra_al.to_numpy(), 'dec': q.dec_al.to_numpy(), 'mag': q.mag.to_numpy(), 'spread': q.spread_model.to_numpy()}))
        S = pd.concat(S, ignore_index=True) if S else pd.DataFrame(columns=['ra', 'dec', 'mag', 'spread'])
        self._sf_short_stats = dict(n_short_detections=int(len(S)))
        if len(S):
            from scipy.spatial import cKDTree
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            from ground_to_gaia_xmatch.geometry import gnomonic
            ra0, de0 = float(np.median(S.ra)), float(np.median(S.dec))
            x, y = gnomonic(S.ra.to_numpy(float), S.dec.to_numpy(float), ra0, de0)
            pr = cKDTree(np.c_[x, y]).query_pairs(self.SATFRAG_MERGE_AS * 1000.0, output_type='ndarray')
            n = len(S)
            A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
            _, S['src'] = connected_components(A, directed=False)
            S = S.groupby('src').agg(ra=('ra', 'mean'), dec=('dec', 'mean'), mag=('mag', 'median'), spread=('spread', 'median'), n=('mag', 'size')).reset_index(drop=True)
            self._sf_short_stats.update(n_short_sources=int(len(S)), n_short_pointlike=int((S.spread <= self.SATFRAG_SPREAD).sum()))
            S = S[S.spread <= self.SATFRAG_SPREAD]
        S = S.assign(kind='short')[['ra', 'dec', 'mag', 'kind']] if len(S) else pd.DataFrame(columns=['ra', 'dec', 'mag', 'kind'])
        lst = _o.environ.get('BP3M_EUCLID_GAIA_LIST', '')
        if not lst:
            raise RuntimeError('BP3M_EUCLID_SATFRAG=1 needs BP3M_EUCLID_GAIA_LIST (the Gaia tables of the bright-star mask; no fallback)')
        gh = Path(_o.environ.get('BP3M_GAIAHUB_ROOT', '/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results'))
        paths = [Path(p) if Path(p).is_absolute() else gh / p for p in _j.loads(Path(lst).read_text())]
        gmax = msat_max - float(U.zp_magpsf_minus_G.min()) + self.SATFRAG_GMARGIN
        cols = ('source_id', 'SOURCE_ID', 'ra', 'dec', 'ra_error', 'dec_error', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec',
                'pmdec_error', 'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr',
                'dec_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr', 'gmag', 'phot_g_mean_mag', 'ref_epoch')
        G = []
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f'BP3M_EUCLID_SATFRAG: Gaia table {p} missing (no fallback)')
            # 12-23 (audit YE-04): through the release-aware reader, so a DR4 table brings its 2p_flagged rows (bright stars with no
            # 5p solution must be masked too); a DR3 table is read exactly as before
            from bp3m import gaia_quality as _GQ
            g = _GQ.read_gaia_csv(p, usecols=lambda c: c in cols, what='Euclid saturated-star mask Gaia table').rename(columns={'SOURCE_ID': 'source_id', 'phot_g_mean_mag': 'gmag'})
            G.append(g[g.gmag < gmax])
        G = pd.concat(G, ignore_index=True).drop_duplicates('source_id') if G else pd.DataFrame(columns=['ra', 'dec', 'gmag'])
        self._sf_src = (S, G.reset_index(drop=True))
        return self._sf_src

    def _satfrag_stars(self, unit):
        """Stars saturated in this exposure: DataFrame x, y [mas, gnomonic about the exposure pointing], mag (VIS scale), R [mas], kind."""
        unit = int(unit)
        if not hasattr(self, '_sf_stars'):
            self._sf_stars = {}
        if unit in self._sf_stars:
            return self._sf_stars[unit]
        from astropy.time import Time
        from ground_to_gaia_xmatch.geometry import gnomonic
        S, G = self._satfrag_sources()
        u = self.units.loc[unit]; msat = float(u.mag_sat)
        s = S[S.mag < msat]
        parts = [pd.DataFrame({'ra': s.ra.to_numpy(), 'dec': s.dec.to_numpy(), 'mag': s.mag.to_numpy(), 'kind': 'short'})]
        if len(G):
            gm = G.gmag.to_numpy(float) + float(u.zp_magpsf_minus_G)
            g = G[gm < msat + self.SATFRAG_GMARGIN].copy(); g['mag'] = gm[gm < msat + self.SATFRAG_GMARGIN]
            if len(g):
                ra, de = g.ra.to_numpy(float).copy(), g.dec.to_numpy(float).copy()
                five = np.isfinite(g.pmra.to_numpy(float)) & np.isfinite(g.pmdec.to_numpy(float)) & np.isfinite(g.parallax.to_numpy(float))
                if five.any():
                    # 12-23 (audit YE-04): positions only.  gaia_at_epoch also built a covariance nobody used here, and its DR4
                    # error model stopped the run ("not a d4k copy") because this table is read without d4k_status.
                    from bp3m.pipeline.euclid_anchor import positions_at_epoch
                    r5, d5 = positions_at_epoch(g[five], Time(float(u.mjd), format='mjd').jyear, self.tele_xyz(unit))
                    ra[five], de[five] = r5, d5
                parts.append(pd.DataFrame({'ra': ra, 'dec': de, 'mag': g.mag.to_numpy(), 'kind': 'gaia'}))
        B = pd.concat(parts, ignore_index=True)
        x, y = gnomonic(B.ra.to_numpy(float), B.dec.to_numpy(float), float(u.ra0), float(u.dec0))
        B['x'], B['y'] = np.asarray(x, float), np.asarray(y, float)          # gnomonic() returns mas
        B['R'] = np.minimum(self.SATFRAG_R0_AS * 10 ** (0.2 * np.maximum(0.0, msat - 2.0 - B.mag.to_numpy())), self.SATFRAG_RMAX_AS) * 1000.0
        self._sf_stars[unit] = B
        return B

    def _satfrag_filter(self, unit, det, src):
        """Keep mask for the detections src of (unit, det); per-(unit, det) stats appended to BP3M_EUCLID_SATFRAG_LOG (jsonl) once."""
        import os as _o, json as _j
        from scipy.spatial import cKDTree
        from ground_to_gaia_xmatch.geometry import gnomonic
        B = self._satfrag_stars(unit)
        keep = np.ones(len(src), bool); nb = 0
        if len(B) and len(src):
            u = self.units.loc[int(unit)]
            x, y = gnomonic(src.ra_al.to_numpy(float), src.dec_al.to_numpy(float), float(u.ra0), float(u.dec0))
            x, y = np.asarray(x, float), np.asarray(y, float)                    # mas
            near = cKDTree(np.c_[x, y]).query_ball_point(np.c_[B.x, B.y], B.R.to_numpy())
            m = src.mag.to_numpy(float)
            for k, h in enumerate(near):
                if h:
                    h = np.asarray(h, int); h = h[m[h] > B.mag.iat[k] + self.SATFRAG_DM]
                    if len(h):
                        keep[h] = False; nb += 1
            inside = ((B.x > x.min()) & (B.x < x.max()) & (B.y > y.min()) & (B.y < y.max())).to_numpy() if len(x) else np.zeros(len(B), bool)
            area = 0.0
            if inside.any():                       # deduplicated: the same object from Gaia and the short exposures counts once (largest R)
                Bi = B[inside]
                pr = cKDTree(np.c_[Bi.x, Bi.y]).query_pairs(self.SATFRAG_MERGE_AS * 1000.0, output_type='ndarray')
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                n_ = len(Bi)
                A_ = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n_, n_)) if len(pr) else coo_matrix((n_, n_))
                _, cl = connected_components(A_, directed=False)
                area = float((np.pi * (pd.Series(Bi.R.to_numpy()).groupby(cl).max() / 1000.0) ** 2).sum())
        else:
            area = 0.0
        if not hasattr(self, '_sf_logged'):
            self._sf_logged = set()
        lg = _o.environ.get('BP3M_EUCLID_SATFRAG_LOG', '')
        if lg and (int(unit), int(det)) not in self._sf_logged:
            self._sf_logged.add((int(unit), int(det)))
            with open(lg, 'a') as fh:
                fh.write(_j.dumps(dict(store=str(self.root), unit=int(unit), det=int(det), n_det=int(len(src)), n_dropped=int((~keep).sum()),
                                       dropped_src_index=[int(v) for v in src.src_index.to_numpy()[~keep]], n_masking_stars=int(nb),
                                       masked_area_arcsec2=area)) + '\n')
        return keep

    def load_detector(self, unit, det):
        Q = self._quads(unit)
        src = Q[(Q.det == int(det)) & ~Q.saturated_cut].copy()
        if self._satfrag_on():
            src = src[self._satfrag_filter(unit, det, src)]
        src['sig_mas'] = np.sqrt(0.5 * (src.cov_xx + src.cov_yy) + self.pos_floor_mas ** 2)
        mg = pd.read_parquet(self.root / 'matched_gaia' / f'{int(unit)}.parquet')
        mg = mg[(mg.det == int(det)) & mg.src_index.isin(src.src_index)][['src_index', 'gaia_source_id']].reset_index(drop=True)
        u = self.units.loc[int(unit)]
        t = dict(mjd=float(u.mjd), ra0=float(u.ra0), dec0=float(u.dec0), posterior_align=True)
        return src.reset_index(drop=True), mg, t

    def load_detector_2p(self, unit, det, src_index_ok):
        """11-16 (src_1116_g2p): Gaia 2-parameter stars matched to this detector (matched_gaia_2p/<unit>.parquet, written by
        runs_1115/fullfield/build_gaia2p_matches.py; absent file -> none).  Astrometry-only: they never enter the alignment."""
        import os as _os_x
        _xd = _os_x.environ.get('BP3M_EUCLID_EXTRA_DIR')      # 11-16 src_1116_rcut2: e.g. matched_gaia_extra_sat (saturation-limited rebuild)
        if _xd:
            f = self.root / _xd / f'{int(unit)}.parquet'
            if not f.exists():
                raise FileNotFoundError(f'BP3M_EUCLID_EXTRA_DIR={_xd}: {f} missing (no fallback)')
            m = pd.read_parquet(f)
            return m[(m.det == int(det)) & m.src_index.isin(src_index_ok)][['src_index', 'gaia_source_id']].reset_index(drop=True)
        f = self.root / 'matched_gaia_extra' / f'{int(unit)}.parquet'      # 11-16 src_1116_gx: every non-calibrator Gaia source (build_gaia_extra_matches.py)
        if not f.exists():
            f = self.root / 'matched_gaia_2p' / f'{int(unit)}.parquet'
        if not f.exists():
            return pd.DataFrame(columns=['src_index', 'gaia_source_id'])
        m = pd.read_parquet(f)
        return m[(m.det == int(det)) & m.src_index.isin(src_index_ok)][['src_index', 'gaia_source_id']].reset_index(drop=True)

    def bulk_posterior(self, unit, det):
        u = self.units.loc[int(unit)]
        # the exposure-level alignment is already applied to ra_al / dec_al (identity init); per-quadrant widths are the
        # documented constants above (the exposure fit's own sigmas would be ~100x tighter than quadrant-level freedom)
        return dict(abcd=(1.0, 0.0, 0.0, 1.0),
                    sigma_abcd=(self.quad_sigma_abcd,) * 4,
                    sigma_pointing_mas=(self.quad_sigma_pointing_mas,) * 2,
                    ra0=float(u.ra0), dec0=float(u.dec0), mjd=float(u.mjd), n_stars=int(u.n_cal))

    def _kidx(self, unit):
        return int(np.searchsorted(self.units.index.to_numpy(), int(unit)))

    def encode(self, unit, det, src):
        return self._kidx(unit) * 10**9 + int(det) * 10**6 + np.asarray(src, dtype=np.int64)

    def decode(self, sid):
        sid = np.asarray(sid, dtype=np.int64)
        return self.units.index.to_numpy()[sid // 10**9], (sid // 10**6) % 1000, sid % 10**6

    def band(self, unit):
        return 'VIS'

    def lam_nm(self, unit):
        return 715.0                  # VIS 550-900 nm broad band

    def image_name(self, unit, det):
        return f'{self.label}_{int(unit)}_{int(det):03d}'

    def image_meta(self, unit, det):
        u = self.units.loc[int(unit)]
        return dict(instrument='EUCLID', detector='VIS', filter='VIS', exptime=float(u.exptime),
                    tele_xyz=self.tele_xyz(unit))


__all__ = ['EuclidStore', 'prepare_field', 'unit_of', 'USABLE_G']
