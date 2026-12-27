"""
Euclid-anchored HST images (user 2026-11-17: "I want the HST images to be recovered through comparisons with Euclid").

OPT-IN: BP3M_EUCLID_ANCHOR=1 (bp3m_run --euclid_anchor sets it).  With the switch off nothing in this module runs and every
caller takes its original code path (verified bit-identical, README_eanchor.txt).

Two kinds of HST image get their cross-match and STARTING frame from the CALIBRATED Euclid store instead of from Gaia:
  euclid_recovered  the per-image HST x Gaia cross-match failed (no transformation.csv / matched_gaia.csv: too few usable Gaia stars);
  euclid_rescued    a Gaia frame exists but the Euclid frame is clearly better and disagrees with it: the HST x Euclid frame check
                    (median |Gaia projected - HST| over the image's own matched_gaia pairs, cross_match_direct) fails, or the two
                    frames differ by more than RESCUE_DIFF_MAS somewhere inside the image; in both cases only with >= RESCUE_STAR_RATIO x
                    more Euclid anchors than Gaia cross-match stars.
Every other image keeps class 'gaia' and the standard direct match (cross_match_direct.match_image_direct, unchanged).

Anchor (per image, all in the image's GDC PIXEL frame -- user 11-12 rule, never RA/Dec matching):
  * header frame from the FLC + catalogue (gaia_cross_match.get_hst_params: CRVAL/CRPIX, ORIENTAT fitted in the GDC frame,
    instrument scale x VAFACTOR) = the same frame every HST image starts from;
  * Euclid reference: the calibrated store's detections (ra_al / dec_al, unsaturated) of every exposure overlapping the image,
    merged across exposures within CLUSTER_AS into sources; class per source: 'gaia' (Euclid calibrator with a 5p/6p Gaia solution
    -> the GAIA position, full 5D propagation with its 5x5 covariance to the HST epoch for the Earth observer), 'ext' (median
    SPREAD_MODEL > EXT_SPREAD: galaxies / compact extended, zero PM and parallax -> the Euclid position as is), 'pt' (point-like
    without Gaia: field-typical PM, NOT used for the frame unless fewer than MIN_FIT anchors exist, then with a PM-scatter variance);
  * offset search (pairs within SEARCH_AS, 1-px histogram, small rotation scan) -> chance false-alarm probability of the peak;
  * iterative weighted affine fit (A, B, C, D, xt_o, yt_o about the header pivot) on 'gaia' + 'ext' anchors, 4-sigma clipping,
    galaxy centroid floor estimated from the data (robust rms of the ext residuals);
  * HST x Gaia match in the anchored frame (5p/6p, 5D-propagated, mutual nearest neighbours) -> matched_gaia_<label>_anchor.csv.
Outputs per image (new files only): transformation_<label>_anchor.csv (transformation.csv schema), matched_gaia_<label>_anchor.csv,
<label>_anchor.json (class, all numbers).  The HST x Euclid match of anchored images (match_image_anchored) then runs through the
anchor frame with class-aware propagation: Gaia rows 5D (Euclid position + Gaia PM / parallax, as the standard matcher), 'ext'
rows zero PM, 'pt' rows field-typical PM with radius hypot(MATCH_RADIUS_AS, PM_TOL x |dt|) (PM_TOL default 10 mas/yr,
BP3M_EUCLID_ANCHOR_PMTOL) for the unknown PMs of faint field stars over up to 20 yr; Euclid sources detected in a single exposure
('single': cosmic rays / noise) are left out.

Joint fit (no double counting, user HARD rule): the Euclid detections enter ONCE, as their own Euclid images (unchanged).  The
anchor transformation only (1) finds the matches and (2) sets r_init (a, b, c, d) of the anchored HST image.  Its prior is the
standard HST prior, centred on the HEADER (rotation = -ORIENTAT, scale = instrument x VAFACTOR, pointing offset 0 +- 5"), exactly as
for every Gaia-anchored image -- nothing in the prior comes from Euclid, so the image's transformation is determined by the joint
likelihood through its shared stars.  Rescued images leave the standard HST loader (their few, possibly false Gaia pairs are
replaced by the Gaia pairs found in the anchored frame) and are never warm-started from their individual (Gaia-only) fit.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENV = 'BP3M_EUCLID_ANCHOR'
PMTOL_ENV = 'BP3M_EUCLID_ANCHOR_PMTOL'
PM_TOL_DEFAULT = 10.0         # mas/yr: unknown-PM allowance of point-like non-Gaia sources in the anchored match
EXT_SPREAD = 0.005            # = EuclidStore POINT_SPREAD (calibrator / extended definition)
CLUSTER_AS = 0.08             # merge radius of one source's detections over the Euclid exposures (one epoch)
SEARCH_AS = 4.0               # offset-search radius around the header frame [arcsec] (GSC-era headers: <~2")
ROT_SCAN_DEG = np.arange(-0.10, 0.1001, 0.02)
GAL_FLOOR_MAS0 = 30.0         # starting galaxy-centroid floor (HST vs VIS centroid of extended objects); re-estimated
MIN_FIT = 20                  # anchors needed for the frame fit
ANCHOR_MIN_NDET = 3           # a frame anchor must be detected in >= 3 Euclid exposures (single-exposure VIS detections are
                              # dominated by cosmic rays / noise: COSMOS j8pu2tepq box, 216k of 229k merged sources are singletons)
MAX_FAP = 1e-6                # offset-peak chance false-alarm probability
FRAME_CHECK_MAS = 60.0        # = cross_match_direct frame-check threshold
RESCUE_DIFF_MAS = 60.0        # Gaia vs Euclid frame difference inside the image that triggers a rescue
RESCUE_STAR_RATIO = 10.0      # ... only when Euclid has >= this many times more anchors than the Gaia cross-match had stars
# 11-18 (user-approved for the UFD rerun): rescue rule.  BP3M_EUCLID_ANCHOR_RESCUE=strict (DEFAULT in src_1118_ev2): rescue only when the
# Gaia frame check fails, or when the image has fewer than RESCUE_MIN_GAIA Gaia cross-match stars and the frames differ by > RESCUE_DIFF_MAS
# (an image with >= RESCUE_MIN_GAIA Gaia stars and a passing frame check keeps its Gaia frame even if Euclid disagrees: Draco's 18
# 20-25-star images at 61-74 mas).  'loose' = the 11-17 rule (frame check fails OR frames differ by > RESCUE_DIFF_MAS).  Both need
# RESCUE_STAR_RATIO.  Only read when BP3M_EUCLID_ANCHOR=1 (anchor off: nothing here runs).
RESCUE_MIN_GAIA = 8


def rescue_rule() -> str:
    r = os.environ.get('BP3M_EUCLID_ANCHOR_RESCUE', 'strict').strip().lower()
    if r not in ('strict', 'loose'):
        raise ValueError(f'BP3M_EUCLID_ANCHOR_RESCUE={r!r}: use strict or loose')
    return r
MAS_PER_DEG = 3.6e6
CLASSES = ('gaia', 'euclid_recovered', 'euclid_rescued')
LAST_JOIN: dict = {}          # label -> classes / per-image counts of the last join_ground (run outputs)


def enabled() -> bool:
    return os.environ.get(ENV, '') == '1'


def pm_tol() -> float:
    return float(os.environ.get(PMTOL_ENV, PM_TOL_DEFAULT))


def names(label):
    return dict(trans=f'transformation_{label}_anchor.csv', gaia=f'matched_gaia_{label}_anchor.csv', status=f'{label}_anchor.json')


# ── frames ────────────────────────────────────────────────────────────────────

def header_frame(img_dir: Path) -> dict:
    """The image's header frame (the starting frame of every HST image), via the Gaia cross-match's own reader."""
    from gaia_cross_match.cross_match import get_hst_params
    name = img_dir.name
    p = get_hst_params(str(img_dir / f'{name}_flc.fits'), str(img_dir / f'{name}_flc_catalog.fits'))
    if p is None:
        raise RuntimeError(f'{name}: no header frame')
    s = float(p['initial_scale'])
    return dict(A=s, B=0.0, C=0.0, D=s, xs_o=float(p['x_cen']), ys_o=float(p['y_cen']), xt_o=float(p['x_cen']), yt_o=float(p['y_cen']),
                ra_cen=float(p['ra_cen']), dec_cen=float(p['dec_cen']), x_cen=float(p['x_cen']), y_cen=float(p['y_cen']),
                pixel_scale=float(p['pixel_scale']), orientat=float(p['orientat']), initial_scale=s,
                orientat_header=float(p.get('orientat_header', p['orientat'])))


def sky_to_target(ra, dec, t):
    """Sky -> the pseudo-image frame XY_t of the transformation convention (cross_match_ground.load_hst_image):
    (xi, eta) = R(-orientat) diag(-1, +1) (XY_t - [x_cen, y_cen]) ps."""
    from ground_to_gaia_xmatch.geometry import gnomonic
    ps = float(t['pixel_scale']) * 1000.0
    xi, eta = gnomonic(np.asarray(ra, float), np.asarray(dec, float), float(t['ra_cen']), float(t['dec_cen']))
    rot = np.radians(-float(t['orientat']))
    aa = np.cos(rot) * xi + np.sin(rot) * eta; bb = -np.sin(rot) * xi + np.cos(rot) * eta
    return float(t['x_cen']) - aa / ps, float(t['y_cen']) + bb / ps


def target_to_gdc(Xt, Yt, t):
    M = np.array([[t['A'], t['B']], [t['C'], t['D']]], float)
    v = np.linalg.solve(M, np.vstack([np.asarray(Xt) - float(t['xt_o']), np.asarray(Yt) - float(t['yt_o'])]))
    return v[0] + float(t['xs_o']), v[1] + float(t['ys_o'])


def gdc_to_sky(x, y, t):
    """GDC px -> sky through a transformation (forward convention of cross_match_ground.load_hst_image)."""
    from ground_to_gaia_xmatch.geometry import inverse_gnomonic
    ps = float(t['pixel_scale']) * 1000.0
    M = np.array([[t['A'], t['B']], [t['C'], t['D']]], float)
    v = M @ np.vstack([np.asarray(x, float) - float(t['xs_o']), np.asarray(y, float) - float(t['ys_o'])])
    Xt, Yt = v[0] + float(t['xt_o']), v[1] + float(t['yt_o'])
    a = -(Xt - float(t['x_cen'])) * ps; b = (Yt - float(t['y_cen'])) * ps
    rot = np.radians(-float(t['orientat']))
    xi = np.cos(rot) * a - np.sin(rot) * b; eta = np.sin(rot) * a + np.cos(rot) * b
    return inverse_gnomonic(xi, eta, float(t['ra_cen']), float(t['dec_cen']))


def frame_difference(t1, t2, x, y, x1=None, y1=None):
    """Sky difference [mas] of two transformations over GDC px points (x, y): (median, max, centre, translation, rotation [deg],
    scale [ppm]).  The affine part of the difference is fitted so rotation / scale / translation are reported separately."""
    from ground_to_gaia_xmatch.geometry import gnomonic
    # x1, y1 (optional, 11-18): the same detections in t1's own pixel system (t1 = a GaiaHub transformation fitted on matched_gaia's
    # hst_x_gdc, i.e. catalogue x_gdc minus the match-time learned GDC model), so both frames are compared on the same detections
    x1 = x if x1 is None else x1; y1 = y if y1 is None else y1
    r1, d1 = gdc_to_sky(x1, y1, t1); r2, d2 = gdc_to_sky(x, y, t2)
    xi1, et1 = gnomonic(r1, d1, float(t1['ra_cen']), float(t1['dec_cen']))
    xi2, et2 = gnomonic(r2, d2, float(t1['ra_cen']), float(t1['dec_cen']))
    dx, dy = xi2 - xi1, et2 - et1
    d = np.hypot(dx, dy)
    X = np.c_[xi1 - xi1.mean(), et1 - et1.mean(), np.ones_like(xi1)]
    px = np.linalg.lstsq(X, dx, rcond=None)[0]; py = np.linalg.lstsq(X, dy, rcond=None)[0]
    rot = np.degrees(0.5 * (py[0] - px[1]))
    scl = 0.5 * (px[0] + py[1]) * 1e6
    xc, yc = float(np.mean(x)), float(np.mean(y)); xc1, yc1 = float(np.mean(x1)), float(np.mean(y1))
    rc1, dc1 = gdc_to_sky([xc1], [yc1], t1); rc2, dc2 = gdc_to_sky([xc], [yc], t2)
    xa, ea = gnomonic(rc2, dc2, rc1[0], dc1[0])
    return dict(diff_median_mas=float(np.median(d)), diff_max_mas=float(np.max(d)), diff_centre_mas=float(np.hypot(xa[0], ea[0])),
                diff_dx_mas=float(px[2]), diff_dy_mas=float(py[2]), diff_rot_deg=float(rot), diff_scale_ppm=float(scl))


# ── Gaia at the HST epoch (full 5D) ───────────────────────────────────────────

_G_COLS = ('source_id', 'SOURCE_ID', 'ra', 'dec', 'ra_error', 'dec_error', 'parallax', 'parallax_error', 'pmra', 'pmra_error',
           'pmdec', 'pmdec_error', 'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr',
           'dec_pmra_corr', 'dec_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr', 'gmag', 'ref_epoch',
           'astrometric_params_solved', 'gaia_release', 'd4k_status')


def load_gaia(paths) -> pd.DataFrame:
    """5p / 6p Gaia rows (finite PM and parallax) of the field's Gaia tables (the same tables the direct match reads)."""
    from bp3m import gaia_quality as GQ             # 12-03 (user): the one DR4 reader (sidecar + q0); DR3 = pd.read_csv
    G = pd.concat([GQ.read_gaia_csv(p, usecols=lambda c: c in _G_COLS, dtype={'source_id': np.int64, 'SOURCE_ID': np.int64},
                                    what='Euclid anchor Gaia table')
                   .rename(columns={'SOURCE_ID': 'source_id'}) for p in paths], ignore_index=True).drop_duplicates('source_id')
    ok = G.pmra.notna() & G.pmdec.notna() & G.parallax.notna() & G.ra_error.notna()
    if 'q0_clean' in G.columns:                     # DR4: calibration grade q0 (no RUWE), DR4 epoch 2017.5
        GQ.require_dr4_epoch(G, 'Euclid anchor Gaia tables')
        ok &= GQ.calibrator_mask(G, 'Euclid anchor Gaia tables')
    if 'astrometric_params_solved' in G:
        ok &= G.astrometric_params_solved.isin(__import__('bp3m.gaia_release', fromlist=['astrometric_codes']).astrometric_codes())   # 12-03
    G = G[ok].reset_index(drop=True)
    G['gaia_source_id'] = G.source_id.astype(str)
    return G


def _propagate(G: pd.DataFrame, t_jyear: float, tele_xyz):
    """Positions [deg] at t_jyear for an observer (proper motion from the table's own epoch, parallax), plus dt and the
    parallax factors.  The position half of gaia_at_epoch."""
    from bp3m.astro_utils import get_parallax_factors
    ref = G['ref_epoch'].to_numpy(float) if 'ref_epoch' in G else np.full(len(G), __import__('bp3m.gaia_release', fromlist=['current']).current().ref_epoch)
    dt = t_jyear - ref
    p_ra, p_de = get_parallax_factors(G.ra.to_numpy(float), G.dec.to_numpy(float), tele_xyz)
    cosd = np.cos(np.radians(G.dec.to_numpy(float)))
    ra = G.ra.to_numpy(float) + (G.pmra.to_numpy(float) * dt + G.parallax.to_numpy(float) * p_ra) / MAS_PER_DEG / cosd
    de = G.dec.to_numpy(float) + (G.pmdec.to_numpy(float) * dt + G.parallax.to_numpy(float) * p_de) / MAS_PER_DEG
    return ra, de, dt, p_ra, p_de


def positions_at_epoch(G: pd.DataFrame, t_jyear: float, tele_xyz):
    """12-23 (audit YE-04): the positions of gaia_at_epoch WITHOUT its covariance, for callers that only place stars (the Euclid
    saturated-star mask).  Same propagation, same numbers; no error columns and no Gaia error model are needed, so it also
    runs on a DR4 table read without d4k_status."""
    ra, de, _, _, _ = _propagate(G, t_jyear, tele_xyz)
    return ra, de


def gaia_at_epoch(G: pd.DataFrame, t_jyear: float, tele_xyz):
    """Full 5D propagation of Gaia sources to an epoch for an observer: positions [deg] and the 2x2 (ra*, dec) covariance [mas^2]
    from the 5x5 Gaia covariance (correlations included)."""
    ra, de, dt, p_ra, p_de = _propagate(G, t_jyear, tele_xyz)
    n = len(G)
    s = np.c_[G.ra_error, G.dec_error, G.pmra_error, G.pmdec_error, G.parallax_error].astype(float)    # order: ra dec pmra pmdec plx
    c = lambda k: G[k].to_numpy(float) if k in G else np.zeros(n)
    C = np.zeros((n, 5, 5))
    pairs = {(0, 1): 'ra_dec_corr', (0, 2): 'ra_pmra_corr', (0, 3): 'ra_pmdec_corr', (0, 4): 'ra_parallax_corr',
             (1, 2): 'dec_pmra_corr', (1, 3): 'dec_pmdec_corr', (1, 4): 'dec_parallax_corr', (2, 3): 'pmra_pmdec_corr',
             (2, 4): 'parallax_pmra_corr', (3, 4): 'parallax_pmdec_corr'}
    for i in range(5):
        C[:, i, i] = s[:, i] ** 2
    for (i, j), k in pairs.items():
        v = np.nan_to_num(c(k)) * s[:, i] * s[:, j]
        C[:, i, j] = C[:, j, i] = v
    U = np.zeros((n, 2, 5))
    U[:, 0, 0] = 1; U[:, 1, 1] = 1; U[:, 0, 2] = dt; U[:, 1, 3] = dt; U[:, 0, 4] = p_ra; U[:, 1, 4] = p_de
    if _gr_table(G) == 'dr4':
        # 12-09: the DR4 model of the process -- d4k: the d4k copy's covariance as given (a non-d4k table is a hard error); the explicit
        # interim spec: x 1.165 (parallax already the tpb copy's).  DR3 runs are unchanged.
        from bp3m.gaia_model import inflate as _inflate, DR4_INTERIM, current as _gm_cur, d4k_status_of as _d4s
        _inflate(C, np.zeros(n, bool), np.zeros(n, bool), model=_gm_cur() if _gm_cur().release == 'dr4' else DR4_INTERIM,
                 d4k_status=_d4s(G))
    Ct = np.einsum('nij,njk,nlk->nil', U, C, U)
    return ra, de, Ct


def _gr_table(G):
    from bp3m.gaia_release import table_release
    return table_release(G)


# ── Euclid reference sources ──────────────────────────────────────────────────

def euclid_sources(store, units, box, det_cache, ra_c, dec_c):
    """Calibrated Euclid detections (load_detector: unsaturated, ra_al / dec_al, sig_mas) inside box = (ra_lo, ra_hi, dec_lo, dec_hi)
    over every overlapping exposure, merged into sources (CLUSTER_AS).  Returns (detections D with column cid, sources S)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from ground_to_gaia_xmatch.geometry import gnomonic
    lo_r, hi_r, lo_d, hi_d = box
    parts = []
    for unit in units.unit.astype(np.int64):
        fpk = ('fp', int(unit))
        if fpk not in det_cache:
            det_cache[fpk] = store.footprints(unit)
        fp = det_cache[fpk]
        hit = fp[(fp.ra_min < hi_r) & (fp.ra_max > lo_r) & (fp.dec_min < hi_d) & (fp.dec_max > lo_d)]
        for det in hit.det:
            key = (int(unit), int(det))
            if key not in det_cache:
                try:
                    det_cache[key] = store.load_detector(unit, det)
                except Exception:
                    det_cache[key] = None
            if det_cache[key] is None:
                continue
            src, mg, t = det_cache[key]
            s = src[(src.ra_al > lo_r) & (src.ra_al < hi_r) & (src.dec_al > lo_d) & (src.dec_al < hi_d)]
            if not len(s):
                continue
            d = pd.DataFrame({'unit': int(unit), 'det': int(det), 'src_index': s.src_index.to_numpy(np.int64),
                              'ra': s.ra_al.to_numpy(float), 'dec': s.dec_al.to_numpy(float), 'sig_mas': s.sig_mas.to_numpy(float),
                              'mag': s.mag.to_numpy(float), 'magerr': s.magerr.to_numpy(float),
                              'spread': s.spread_model.to_numpy(float), 'mjd': float(t['mjd'])})
            if len(mg):
                d = d.merge(mg[['src_index', 'gaia_source_id']].astype({'gaia_source_id': str}), on='src_index', how='left')
            else:
                d['gaia_source_id'] = np.nan
            parts.append(d)
    if not parts:
        return None, None
    D = pd.concat(parts, ignore_index=True)
    D = D[np.isfinite(D.sig_mas) & (D.sig_mas > 0)].reset_index(drop=True)
    D['source_id'] = _encode_all(store, D)
    xi, eta = gnomonic(D.ra.to_numpy(), D.dec.to_numpy(), ra_c, dec_c)
    D['xi'], D['eta'] = xi, eta
    pr = cKDTree(np.c_[xi, eta]).query_pairs(CLUSTER_AS * 1000.0, output_type='ndarray')
    N = len(D)
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(N, N)) if len(pr) else coo_matrix((N, N))
    _, lab = connected_components(g, directed=False)
    D['cid'] = lab
    w = 1.0 / D.sig_mas.to_numpy() ** 2
    D['_wx'], D['_wy'], D['_w'] = w * xi, w * eta, w
    D['_g'] = D.gaia_source_id.where(D.gaia_source_id.astype(str).str.len() > 3)
    S = D.groupby('cid').agg(wx=('_wx', 'sum'), wy=('_wy', 'sum'), w=('_w', 'sum'), n_det=('ra', 'size'), spread=('spread', 'median'),
                             mag=('mag', 'median'), magerr=('magerr', 'median'), gaia_source_id=('_g', 'first'), mjd=('mjd', 'mean'))
    S['xi'], S['eta'] = S.wx / S.w, S.wy / S.w
    S['sig_mas'] = 1.0 / np.sqrt(S.w)
    from ground_to_gaia_xmatch.geometry import inverse_gnomonic
    S['ra'], S['dec'] = inverse_gnomonic(S.xi.to_numpy(), S.eta.to_numpy(), ra_c, dec_c)
    D = D.drop(columns=['_wx', '_wy', '_w', '_g'])
    return D, S.drop(columns=['wx', 'wy', 'w']).reset_index()


def _encode_all(store, D):
    out = np.empty(len(D), np.int64)
    for (u, dd), idx in D.groupby(['unit', 'det'], sort=False).groups.items():
        idx = np.asarray(idx)
        out[idx] = store.encode(u, dd, D.src_index.to_numpy()[idx])
    return out


CR_MIN_COVER = 3              # a single-detection source is flagged a likely cosmic ray / artefact when >= 3 Euclid exposures cover it


def coverage_count(ra, dec, units, det_cache, store=None):
    """Number of Euclid exposures whose quadrant footprint (bounding box of the quadrant's detections, store.footprints) contains
    each position."""
    ra = np.asarray(ra, float); dec = np.asarray(dec, float)
    n = np.zeros(len(ra), int)
    if not len(ra):
        return n
    lo_r, hi_r, lo_d, hi_d = ra.min(), ra.max(), dec.min(), dec.max()
    for unit in units.unit.astype(np.int64):
        fpk = ('fp', int(unit))
        if fpk not in det_cache:
            det_cache[fpk] = store.footprints(unit)
        fp = det_cache[fpk]
        fp = fp[(fp.ra_min < hi_r) & (fp.ra_max > lo_r) & (fp.dec_min < hi_d) & (fp.dec_max > lo_d)]
        if not len(fp):
            continue
        inside = np.zeros(len(ra), bool)
        for r in fp.itertuples():
            inside |= (ra >= r.ra_min) & (ra <= r.ra_max) & (dec >= r.dec_min) & (dec <= r.dec_max)
        n += inside
    return n


def classify_sources(S, has_gaia, units, det_cache, store=None):
    """Per merged Euclid source (euclid_sources S): 'gaia' (Gaia 5p/6p counterpart), 'ext' (>= 2 Euclid detections, median SPREAD_MODEL
    > EXT_SPREAD: zero PM), 'pt' (point-like, or a single detection that few exposures cover: field-typical PM, widened radius), 'cr'
    (ONE Euclid detection although >= CR_MIN_COVER exposures cover the position: likely cosmic ray / artefact, excluded from the
    class-aware match and counted).  Adds columns n_cover, likely_cr, cls."""
    single = (S.n_det.to_numpy() == 1) & ~np.asarray(has_gaia, bool)
    nc = np.full(len(S), -1, int)
    if single.any():
        nc[single] = coverage_count(S.ra.to_numpy()[single], S.dec.to_numpy()[single], units, det_cache, store)
    S['n_cover'] = nc
    S['likely_cr'] = single & (nc >= CR_MIN_COVER)
    S['cls'] = np.where(has_gaia, 'gaia', np.where(S.likely_cr, 'cr',
                        np.where((S.n_det >= 2) & (S.spread > EXT_SPREAD), 'ext', 'pt')))
    return S


def class_lookup(D, S):
    """Euclid detection source_id -> (class, n_det, median spread, n_cover) of its merged source (the per-row audit columns)."""
    Si = S.set_index('cid')
    c = Si.cls.reindex(D.cid).to_numpy(); nd = Si.n_det.reindex(D.cid).to_numpy(); sp = Si.spread.reindex(D.cid).to_numpy()
    nc = Si.n_cover.reindex(D.cid).to_numpy() if 'n_cover' in Si else np.full(len(D), -1)
    return {int(k): (a, int(b), float(cc), int(e)) for k, a, b, cc, e in zip(D.source_id.to_numpy(np.int64), c, nd, sp, nc)}


def image_source_classes(store, img_dir, units, t, det_cache, G):
    """Class lookup of every calibrated Euclid detection around an HST image (footprint through the frame t, +2")."""
    H = hst_catalog(Path(img_dir))
    rr, dd = gdc_to_sky(H.x.to_numpy(), H.y.to_numpy(), t)
    pad = 2.0 / 3600.0; cosd = np.cos(np.radians(float(t['dec_cen'])))
    box = (rr.min() - pad / cosd, rr.max() + pad / cosd, dd.min() - pad, dd.max() + pad)
    D, S = euclid_sources(store, units, box, det_cache, float(t['ra_cen']), float(t['dec_cen']))
    if S is None:
        return {}
    has_g = (S.gaia_source_id.notna() & S.gaia_source_id.astype(str).isin(set(G.gaia_source_id))).to_numpy()
    classify_sources(S, has_g, units, det_cache, store)
    return class_lookup(D, S)


# ── HST side ──────────────────────────────────────────────────────────────────

def hst_catalog(img_dir: Path):
    from astropy.io import fits
    name = img_dir.name
    with fits.open(img_dir / f'{name}_flc_catalog.fits') as h:
        d = h[1].data
        H = pd.DataFrame({'x': np.asarray(d['x_gdc'], float), 'y': np.asarray(d['y_gdc'], float), 'mag': np.asarray(d['mag'], float),
                          'mag_err': np.asarray(d['mag_err'], float), 'n_sat': np.asarray(d['n_sat'], int),
                          'sx': np.sqrt(np.clip(np.asarray(d['cov_xx_gdc'], float), 0, None)),
                          'sy': np.sqrt(np.clip(np.asarray(d['cov_yy_gdc'], float), 0, None))})
    H['hst_index'] = np.arange(len(H))
    return H[np.isfinite(H.x) & np.isfinite(H.y)].reset_index(drop=True)


# ── the anchor fit ────────────────────────────────────────────────────────────

def _offset_search(hx, hy, ex, ey, rad_px):
    """Peak of the pair-displacement histogram (HST - Euclid) within rad_px: (dx, dy, peak count, background per 3x3 box, FA prob)."""
    from scipy.spatial import cKDTree
    from scipy.stats import poisson
    te = cKDTree(np.c_[ex, ey])
    lists = te.query_ball_point(np.c_[hx, hy], r=rad_px)
    ii = np.repeat(np.arange(len(hx)), [len(l) for l in lists]); jj = np.concatenate([np.asarray(l, int) for l in lists]) if len(ii) else np.zeros(0, int)
    if not len(ii):
        return None
    dx, dy = hx[ii] - ex[jj], hy[ii] - ey[jj]
    nb = int(np.ceil(rad_px)); edges = np.arange(-nb, nb + 1.0001, 1.0)
    Hh, _, _ = np.histogram2d(dx, dy, bins=[edges, edges])
    from scipy.ndimage import uniform_filter
    box = uniform_filter(Hh, size=3, mode='constant') * 9.0
    k = np.unravel_index(np.argmax(box), box.shape)
    peak = float(box[k])
    nbins = int(np.pi * nb * nb)
    lam = max(len(dx) / max(np.pi * rad_px ** 2, 1.0) * 9.0, 1e-3)
    fap = float(min(1.0, nbins * poisson.sf(peak - 1, lam)))
    cx, cy = 0.5 * (edges[k[0]] + edges[k[0] + 1]), 0.5 * (edges[k[1]] + edges[k[1] + 1])
    sel = (np.abs(dx - cx) < 2.0) & (np.abs(dy - cy) < 2.0)
    return float(np.median(dx[sel])), float(np.median(dy[sel])), peak, lam, fap


def _wfit(hx, hy, Xt, Yt, w, xs_o, ys_o):
    """Weighted LS: Xt = A (hx - xs_o) + B (hy - ys_o) + xt_o ; Yt = C (..) + D (..) + yt_o.  Returns params, residuals, cov of (A,B,xt)."""
    X = np.c_[hx - xs_o, hy - ys_o, np.ones_like(hx)]
    Wx = X * w[:, None]; N = X.T @ Wx
    px = np.linalg.solve(N, Wx.T @ Xt); py = np.linalg.solve(N, Wx.T @ Yt)
    return px, py, Xt - X @ px, Yt - X @ py, np.linalg.inv(N)


def compute_anchor(store, img_dir, units, G, fill, det_cache, verbose=False):
    """The Euclid anchor of one HST image.  Returns (transformation dict or None, info dict, matched-Gaia DataFrame or None,
    source-class lookup {Euclid detection source_id -> 'gaia'|'ext'|'pt'})."""
    from astropy.io import fits
    from astropy.time import Time
    from scipy.spatial import cKDTree
    from bp3m.astro_utils import get_tele_position
    img_dir = Path(img_dir); name = img_dir.name
    info = dict(image=name, anchor_ok=False)
    t0 = header_frame(img_dir)
    ps_mas = t0['pixel_scale'] * 1000.0
    H = hst_catalog(img_dir)
    info['n_hst'] = int(len(H))
    mjd = float(fits.getheader(img_dir / f'{name}_flc.fits', 0).get('EXPSTART'))
    th = Time(mjd, format='mjd'); tele = get_tele_position(th, curr_id='earth')
    # footprint of the HST detections through the header frame (+ search radius)
    rr, dd = gdc_to_sky(H.x.to_numpy(), H.y.to_numpy(), t0)
    pad = (SEARCH_AS + 2.0) / 3600.0
    cosd = np.cos(np.radians(t0['dec_cen']))
    box = (rr.min() - pad / cosd, rr.max() + pad / cosd, dd.min() - pad, dd.max() + pad)
    D, S = euclid_sources(store, units, box, det_cache, t0['ra_cen'], t0['dec_cen'])
    if S is None or not len(S):
        info['reason'] = 'no Euclid detections in the footprint'
        return None, info, None, {}
    # class + position at the HST epoch
    Gi = G.set_index('gaia_source_id')
    has_g = S.gaia_source_id.notna() & S.gaia_source_id.astype(str).isin(Gi.index)
    classify_sources(S, has_g.to_numpy(), units, det_cache, store)
    dt_e = th.jyear - Time(S.mjd.to_numpy(), format='mjd').jyear
    ra_h, de_h = S.ra.to_numpy().copy(), S.dec.to_numpy().copy()
    var_mas2 = S.sig_mas.to_numpy() ** 2
    pt = S.cls.isin(['pt', 'cr']).to_numpy()
    cd = np.cos(np.radians(de_h))
    ra_h[pt] += fill['pmra'] * dt_e[pt] / MAS_PER_DEG / cd[pt]; de_h[pt] += fill['pmdec'] * dt_e[pt] / MAS_PER_DEG
    var_pt = (float(fill.get('pm_sig', 5.0)) * dt_e) ** 2
    if has_g.any():
        Gs = Gi.loc[S.gaia_source_id[has_g].astype(str)].reset_index()
        gra, gde, gC = gaia_at_epoch(Gs, th.jyear, tele)
        ra_h[has_g.to_numpy()], de_h[has_g.to_numpy()] = gra, gde
        var_mas2[has_g.to_numpy()] = 0.5 * (gC[:, 0, 0] + gC[:, 1, 1])
    S['ra_h'], S['de_h'] = ra_h, de_h
    info.update(n_ref=int(len(S)), n_ref_gaia=int((S.cls == 'gaia').sum()), n_ref_ext=int((S.cls == 'ext').sum()),
                n_ref_pt=int((S.cls == 'pt').sum()), n_ref_single=int((S.n_det == 1).sum()), n_ref_cr=int((S.cls == 'cr').sum()),
                n_ref_ndet3=int((S.n_det >= ANCHOR_MIN_NDET).sum()), dt_yr=float(np.median(dt_e)), hst_mjd=mjd)
    # ---- offset search (bright subsets) with a small rotation scan
    hs = H[(H.n_sat == 0) & np.isfinite(H.mag)].nsmallest(3000, 'mag')
    es = S[(S.n_det >= ANCHOR_MIN_NDET) | (S.cls == 'gaia')].nsmallest(4000, 'mag')
    best = None
    for drot in ROT_SCAN_DEG:
        t = dict(t0); t['orientat'] = t0['orientat'] + drot
        Xt, Yt = sky_to_target(es.ra_h.to_numpy(), es.de_h.to_numpy(), t)
        ex, ey = target_to_gdc(Xt, Yt, t)
        r = _offset_search(hs.x.to_numpy(), hs.y.to_numpy(), ex, ey, SEARCH_AS * 1000.0 / ps_mas)
        if r is not None and (best is None or r[2] > best[1][2]):
            best = (drot, r)
    if best is None:
        info['reason'] = 'offset search: no pairs'
        return None, info, None, {}
    drot, (odx, ody, peak, lam, fap) = best
    info.update(search_rot_deg=float(drot), search_dx_px=odx, search_dy_px=ody, search_peak=peak, search_bg=lam, search_fap=fap)
    if fap > MAX_FAP or peak < 8:
        info['reason'] = f'offset search not significant (peak {peak:.0f} vs {lam:.2f} by chance, FAP {fap:.1e})'
        return None, info, None, {}
    t = dict(t0); t['orientat'] = t0['orientat'] + drot
    # a GDC-px shift (odx, ody) of the HST positions relative to the projected Euclid ones = xt_o -= M (odx, ody)
    M0 = np.array([[t['A'], t['B']], [t['C'], t['D']]])
    sh = M0 @ np.array([odx, ody]); t['xt_o'] -= sh[0]; t['yt_o'] -= sh[1]
    # ---- iterative weighted affine fit on 'gaia' + 'ext' anchors (+ 'pt' when too few)
    use_cls = ['gaia', 'ext']
    elig = lambda uc: (S.cls.isin(uc) & ((S.n_det >= ANCHOR_MIN_NDET) | (S.cls == 'gaia'))).to_numpy()
    if int(elig(use_cls).sum()) < MIN_FIT:
        use_cls = ['gaia', 'ext', 'pt']
    sel_a = elig(use_cls)
    A = S[sel_a].reset_index(drop=True)
    XtA, YtA = sky_to_target(A.ra_h.to_numpy(), A.de_h.to_numpy(), t)       # the target frame does not depend on the fit
    vA = var_mas2[sel_a] + np.where(A.cls == 'pt', var_pt[sel_a], 0.0)
    gal_floor = GAL_FLOOR_MAS0
    th_tree = cKDTree(np.c_[H.x, H.y])
    rad = 3.0
    for it in range(8):
        ex, ey = target_to_gdc(XtA, YtA, t)
        d1, j1 = th_tree.query(np.c_[ex, ey], distance_upper_bound=rad)
        te = cKDTree(np.c_[ex, ey]); okq = np.isfinite(d1)
        d2, j2 = te.query(np.c_[H.x, H.y], distance_upper_bound=rad)
        ia = np.where(okq)[0]; ih = j1[okq]
        mut = j2[ih] == ia
        ia, ih = ia[mut], ih[mut]
        if len(ia) < MIN_FIT // 2:
            info['reason'] = f'too few anchor pairs ({len(ia)}) in the fit (iteration {it})'
            return None, info, None, {}
        hx, hy = H.x.to_numpy()[ih], H.y.to_numpy()[ih]
        sh2 = (H.sx.to_numpy()[ih] ** 2 + H.sy.to_numpy()[ih] ** 2) / 2 + 0.02 ** 2          # px^2
        cls = A.cls.to_numpy()[ia]
        var = sh2 + (vA[ia] + np.where(cls == 'ext', gal_floor ** 2, 0.0) + np.where(cls == 'gaia', 2.0 ** 2, 0.0)) / ps_mas ** 2
        keep = np.ones(len(ia), bool)
        for _ in range(4):
            px, py, rx, ry, Ninv = _wfit(hx[keep], hy[keep], XtA[ia][keep], YtA[ia][keep], 1.0 / var[keep], t['xs_o'], t['ys_o'])
            Xf = np.c_[hx - t['xs_o'], hy - t['ys_o'], np.ones_like(hx)]
            rxa, rya = XtA[ia] - Xf @ px, YtA[ia] - Xf @ py
            keep = np.hypot(rxa, rya) / np.sqrt(var) < 4.0
            if keep.sum() < MIN_FIT // 2:
                break
        t.update(A=float(px[0]), B=float(px[1]), xt_o=float(px[2]), C=float(py[0]), D=float(py[1]), yt_o=float(py[2]))
        e_ext = keep & (cls == 'ext')
        if e_ext.sum() >= 20:                                   # galaxy centroid floor from the data: robust per-axis scatter - measurement
            comp = np.concatenate([rxa[e_ext], rya[e_ext]]) * ps_mas
            rob = 1.4826 * np.median(np.abs(comp - np.median(comp)))
            meas2 = float(np.median(var[e_ext] * ps_mas ** 2 - gal_floor ** 2))
            gal_floor = float(np.sqrt(max(rob ** 2 - meas2, 5.0 ** 2)))
        rms_px = np.sqrt(np.median(rxa[keep] ** 2 + rya[keep] ** 2) / 2 / 0.4549)    # robust per-axis rms
        rad = float(np.clip(5.0 * rms_px, 0.5, 3.0))
    chi2 = float(np.sum((rxa[keep] ** 2 + rya[keep] ** 2) / var[keep]) / max(2 * keep.sum() - 6, 1))
    sig = np.sqrt(np.diag(Ninv) * max(chi2, 1.0))
    res = lambda m: dict(n=int(m.sum()), rms_mas=float(np.sqrt(np.mean(rxa[m] ** 2 + rya[m] ** 2) / 2) * ps_mas) if m.any() else np.nan,
                         med_mas=float(np.median(np.hypot(rxa[m], rya[m])) * ps_mas) if m.any() else np.nan,
                         mean_dx_mas=float(np.mean(rxa[m]) * ps_mas) if m.any() else np.nan,
                         mean_dy_mas=float(np.mean(rya[m]) * ps_mas) if m.any() else np.nan)
    info.update(fit_classes='+'.join(use_cls), n_fit=int(keep.sum()), n_pairs=int(len(ia)), fit_chi2_red=chi2,
                gal_floor_mas=float(gal_floor), match_rad_px=rad,
                fit_gaia=res(keep & (cls == 'gaia')), fit_ext=res(keep & (cls == 'ext')), fit_pt=res(keep & (cls == 'pt')),
                sigma_A=float(sig[0]), sigma_B=float(sig[1]), sigma_xt_mas=float(sig[2] * ps_mas))
    # offset of the anchored frame from the header frame (what the header WCS got wrong)
    info['header'] = frame_difference(t0, t, H.x.to_numpy(), H.y.to_numpy())
    # ---- HST x Gaia in the anchored frame (5p/6p, full 5D to the HST epoch, Earth observer), mutual nearest neighbours
    rG, dG = gdc_to_sky(np.array([H.x.min(), H.x.max()]), np.array([H.y.min(), H.y.max()]), t)
    gsel = G[(G.ra > rr.min() - pad / cosd) & (G.ra < rr.max() + pad / cosd) & (G.dec > dd.min() - pad) & (G.dec < dd.max() + pad)]
    MG = None
    if len(gsel):
        gra, gde, gC = gaia_at_epoch(gsel, th.jyear, tele)
        gx, gy = target_to_gdc(*sky_to_target(gra, gde, t), t)
        sg = np.sqrt(0.5 * (gC[:, 0, 0] + gC[:, 1, 1]))
        rad_g = np.clip(np.hypot(120.0, 4.0 * sg), 120.0, 300.0) / ps_mas
        tg = cKDTree(np.c_[gx, gy])
        d1, j1 = th_tree.query(np.c_[gx, gy], distance_upper_bound=float(rad_g.max()))
        d2, j2 = tg.query(np.c_[H.x, H.y], distance_upper_bound=float(rad_g.max()))
        ok = np.isfinite(d1); gi = np.where(ok)[0]; hi = j1[ok]
        m = (j2[hi] == gi) & (d1[ok] < rad_g[gi])
        gi, hi = gi[m], hi[m]
        MG = pd.DataFrame({'hst_index': H.hst_index.to_numpy()[hi], 'hst_x_gdc': H.x.to_numpy()[hi], 'hst_y_gdc': H.y.to_numpy()[hi],
                           'gaia_source_id': gsel.gaia_source_id.to_numpy()[gi], 'gaia_ra_prop': gra[gi], 'gaia_dec_prop': gde[gi],
                           'gaia_gmag': gsel.gmag.to_numpy()[gi] if 'gmag' in gsel else np.nan,
                           'residual_x': H.x.to_numpy()[hi] - gx[gi], 'residual_y': H.y.to_numpy()[hi] - gy[gi],
                           'gaia_sig_mas': sg[gi], 'hst_n_sat': H.n_sat.to_numpy()[hi], 'match_method': 'euclid_anchor_gaia_5d'})
        info['n_gaia_anchor_match'] = int(len(MG))
        if len(MG):
            rres = np.hypot(MG.residual_x, MG.residual_y) * ps_mas
            info['gaia_anchor_match_med_mas'] = float(np.median(rres))
            info['gaia_anchor_match_mean_dx_mas'] = float(np.mean(MG.residual_x) * ps_mas)
            info['gaia_anchor_match_mean_dy_mas'] = float(np.mean(MG.residual_y) * ps_mas)
    else:
        info['n_gaia_anchor_match'] = 0
    # source classes of every Euclid detection in the footprint (for the class-aware HST x Euclid match)
    cls_lookup = class_lookup(D, S)
    info['anchor_ok'] = True
    info['n_anchor'] = int(keep.sum())
    out_t = {k: t[k] for k in ('A', 'B', 'C', 'D', 'xs_o', 'ys_o', 'xt_o', 'yt_o', 'ra_cen', 'dec_cen', 'x_cen', 'y_cen', 'pixel_scale', 'orientat')}
    return out_t, info, MG, cls_lookup


def write_transformation(path: Path, t: dict, info: dict):
    A, B, C, D = t['A'], t['B'], t['C'], t['D']
    rows = [('A', A), ('B', B), ('C', C), ('D', D), ('xs_o', t['xs_o']), ('ys_o', t['ys_o']), ('xt_o', t['xt_o']), ('yt_o', t['yt_o']),
            ('ratio', np.sqrt(A * D - B * C)), ('rot_deg', np.degrees(np.arctan2(B - C, A + D))), ('on_skew', 0.5 * (A - D)),
            ('off_skew', 0.5 * (B + C)), ('zp', np.nan), ('ra_cen', t['ra_cen']), ('dec_cen', t['dec_cen']), ('x_cen', t['x_cen']),
            ('y_cen', t['y_cen']), ('pixel_scale', t['pixel_scale']), ('orientat', t['orientat']),
            ('n_chance_expected', info.get('search_bg', np.nan)), ('chance_fa_prob', info.get('search_fap', np.nan))]
    pd.DataFrame(rows, columns=['parameter', 'value']).to_csv(path, index=False, float_format='%.17g')


# ── classification of every image of the run ─────────────────────────────────

def _gaia_frame_check(img_dir, t_gaia, pos=False):
    """The direct match's own frame check (cross_match_direct.match_image_direct), recomputed: median |Gaia projected - HST| [mas]."""
    from bp3m.pipeline.cross_match_direct import sky_to_gdc_px
    mg = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'matched'), dtype={'gaia_source_id': str})
    if os.environ.get('BP3M_GAIA_MAGGATE', '') == '1' or (pos and os.environ.get('BP3M_GAIA_POSGATE', '') == '1'):
        # 11-18 opt-in GaiaHub-pair gates (gaia_pair_gate); off: unchanged.  pos=False inside the anchor stage (the anchor JSON it reads is
        # written there); pos=True for the class-aware match of the Gaia-frame images, which runs after the anchor stage
        from bp3m.pipeline import gaia_pair_gate as _gpg
        mg, _img_ok = _gpg.gated_match(img_dir, mg, pos=pos)
        if not _img_ok:
            mg = mg.iloc[0:0]
    gx, gy, ps_mas = sky_to_gdc_px(mg.gaia_ra_prop, mg.gaia_dec_prop, t_gaia)
    return (float(np.median(np.hypot(gx - mg.hst_x_gdc, gy - mg.hst_y_gdc))) * ps_mas if len(mg) else np.nan), mg


def pixel_system_map(mg, H, min_rows=3):
    """Affine catalogue x_gdc -> matched_gaia hst_x_gdc from the image's matched_gaia rows (the same detections in both systems), as a
    callable with .info (n, rms_px, max edge displacement px); None with < min_rows rows."""
    Hi = H.set_index('hst_index')
    hi = mg.hst_index.to_numpy(int)
    cx = Hi.x.reindex(hi).to_numpy(); cy = Hi.y.reindex(hi).to_numpy()
    gx = mg.hst_x_gdc.to_numpy(float); gy = mg.hst_y_gdc.to_numpy(float)
    ok = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(gx) & np.isfinite(gy)
    if ok.sum() < min_rows:
        return None
    A = np.c_[cx[ok] - 2048.0, cy[ok] - 2048.0, np.ones(ok.sum())]
    px = np.linalg.lstsq(A, gx[ok], rcond=None)[0]; py = np.linalg.lstsq(A, gy[ok], rcond=None)[0]
    res = np.hypot(gx[ok] - A @ px, gy[ok] - A @ py)

    def f(x, y):
        B = np.c_[np.asarray(x, float) - 2048.0, np.asarray(y, float) - 2048.0, np.ones(len(x))]
        return B @ px, B @ py
    edge = float(np.hypot((px[0] - 1) * 2048 + px[1] * 2048, py[0] * 2048 + (py[1] - 1) * 2048))
    f.info = dict(n=int(ok.sum()), rms_px=float(np.sqrt(np.mean(res ** 2))), edge_px=edge,
                  coef_x=[float(v) for v in px], coef_y=[float(v) for v in py])
    return f


POSGATE_PM_2P = 5.0          # mas/yr: unknown motion of a 2p star (GaiaHub propagates 2p stars without motion)
POSGATE_HST_FLOOR = 5.0      # mas


def own_pair_posgate(d, t, mg, G, H, info):
    """Per matched_gaia row: separation [mas] and z = separation / sigma of the Gaia star vs its HST detection through the anchor frame t
    (sigma^2 = anchor translation sigma^2 + HST floor^2 + Gaia position variance at the HST epoch)."""
    from astropy.time import Time
    from bp3m.astro_utils import get_tele_position
    from bp3m.pipeline.cross_match_direct import sky_to_gdc_px
    mjd = float(info.get('hst_mjd'))
    tj = Time(mjd, format='mjd'); tele = get_tele_position(tj, curr_id='earth')
    Hi = H.set_index('hst_index')
    hi = mg.hst_index.to_numpy(int)
    cx = Hi.x.reindex(hi).to_numpy(); cy = Hi.y.reindex(hi).to_numpy()
    ra = mg.gaia_ra_prop.to_numpy(float).copy(); de = mg.gaia_dec_prop.to_numpy(float).copy()
    dt = tj.jyear - __import__('bp3m.gaia_release', fromlist=['current']).current().ref_epoch
    sg = np.full(len(mg), POSGATE_PM_2P * abs(dt))
    is5 = np.zeros(len(mg), bool)
    if len(G):
        Gi = G.set_index('gaia_source_id')
        sid = mg.gaia_source_id.astype(str).to_numpy()
        have = np.array([s_ in Gi.index for s_ in sid], bool)
        if have.any():
            g = Gi.loc[sid[have]].reset_index()
            r5, d5, C5 = gaia_at_epoch(g, tj.jyear, tele)
            ra[have], de[have] = r5, d5
            sg[have] = np.sqrt(0.5 * (C5[:, 0, 0] + C5[:, 1, 1])); is5 = have
    ex, ey, ps = sky_to_gdc_px(ra, de, t)
    sep = np.hypot(ex - cx, ey - cy) * ps
    sxt = float(info.get('sigma_xt_mas') or 0.0)
    z = sep / np.sqrt(sxt ** 2 + POSGATE_HST_FLOOR ** 2 + sg ** 2)
    f = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in a]
    return dict(own_gaia_pairs_hst_index=[int(v) for v in hi], own_gaia_pairs_sep_cat_mas=f(sep), own_gaia_pairs_posgate_z=f(z),
                own_gaia_pairs_5d=[bool(v) for v in is5], posgate_sigma_xt_mas=sxt)


def anchor_field(store, field_dir: Path, img_dirs, units, gl_paths, fill, det_cache, out_dir=None, write_files=True):
    """Classify and anchor every image directory in img_dirs (the run's selection with a catalogue).  Writes the per-image anchor
    files for anchored classes and <label>_anchor.json for every image; returns a DataFrame (one row per image) and a dict
    image -> (transformation, Gaia pairs, class lookup) for the anchored ones."""
    from bp3m.pipeline.cross_match_ground import read_transformation
    from bp3m.pipeline.ground_stores import _is_num
    L = store.label; nm = names(L)
    G = load_gaia(gl_paths)
    rows, anchored = [], {}
    t_start = time.time()
    for k, d in enumerate(img_dirs, 1):
        d = Path(d)
        has_gaia = (__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched')).exists() and (__import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')).exists()
        try:
            t, info, MG, cl = compute_anchor(store, d, units, G, fill, det_cache)
        except Exception as e:                                   # an anchor failure never stops the field; recorded
            t, info, MG, cl = None, dict(image=d.name, anchor_ok=False, reason=f'error: {e!r}'), None, {}
        info['has_gaia_frame'] = bool(has_gaia)
        cls = 'gaia' if has_gaia else 'failed'
        if has_gaia:
            tg = {kk: (float(v) if _is_num(v) else v) for kk, v in read_transformation(__import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')).items()}
            fc, mg = _gaia_frame_check(d, tg)
            mg_all = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched'), dtype={'gaia_source_id': str})     # every row: only the pixel-system map uses it
            info['gaia_frame_check_mas'] = fc
            info['n_gaia_xmatch'] = int(len(mg))
            if t is not None:
                H = hst_catalog(d)
                # 11-18 fix (coordinator): the GaiaHub transformation lives in matched_gaia's pixel system (catalogue x_gdc minus the
                # match-time learned GDC model; ACS 2020s: up to 60-70 mas affine at the edge) and the anchor in the catalogue x_gdc
                # system -> map the catalogue points into the GaiaHub system by the affine fitted on the image's own matched_gaia rows
                # (hst_x_gdc vs catalogue x_gdc of the same detections; residual ~0.02 px), then compare.  The raw comparison is kept.
                info['gaia_vs_euclid_rawpix'] = frame_difference(tg, t, H.x.to_numpy(), H.y.to_numpy())
                _mx = pixel_system_map(mg_all, H)
                if _mx is not None:
                    _x1, _y1 = _mx(H.x.to_numpy(), H.y.to_numpy())
                    info['gaia_vs_euclid'] = frame_difference(tg, t, H.x.to_numpy(), H.y.to_numpy(), _x1, _y1)
                    info['pixel_system_map'] = _mx.info
                else:
                    info['gaia_vs_euclid'] = info['gaia_vs_euclid_rawpix']; info['pixel_system_map'] = None
                # the image's own Gaia pairs seen through the Euclid frame: consistent (within 0.12") or not
                from bp3m.pipeline.cross_match_direct import sky_to_gdc_px
                ex, ey, ps_mas = sky_to_gdc_px(mg.gaia_ra_prop, mg.gaia_dec_prop, t)
                # 11-18: the detections at their CATALOGUE x_gdc (the anchor's pixel system), not matched_gaia's hst_x_gdc
                _Hi = H.set_index('hst_index'); _hi = mg.hst_index.to_numpy(int)
                _cx = _Hi.x.reindex(_hi).to_numpy(); _cy = _Hi.y.reindex(_hi).to_numpy()
                rr = np.hypot(ex - _cx, ey - _cy) * ps_mas
                info['own_gaia_pairs_in_euclid_frame_mas'] = [round(float(v), 1) for v in rr]
                info['n_own_gaia_consistent'] = int((rr < 120.0).sum())
                # 11-18 positional check of the GaiaHub pairs (gaia_pair_gate, BP3M_GAIA_POSGATE; stored for every image, used only when that
                # switch is on): the HST detection at its CATALOGUE x_gdc (matched_gaia's hst_x_gdc carry a different linear GDC term: up to
                # ~1 px = 50 mas in 2020s ACS, the Draco 'z 10-15' group) through the Euclid anchor frame vs the Gaia star FULLY 5D-propagated
                # (5x5 covariance, Earth observer) for 5p/6p stars, GaiaHub's position + POSGATE_PM_2P |dt| for 2p stars
                try:
                    info.update(own_pair_posgate(d, t, mg, G, H, info))
                except Exception as e:                       # bookkeeping only; never stops the field
                    info['own_gaia_pairs_posgate_error'] = repr(e)
                better = info['n_anchor'] >= RESCUE_STAR_RATIO * max(len(mg), 1)
                fc_fail = (not np.isfinite(fc)) or fc > FRAME_CHECK_MAS
                differ = info['gaia_vs_euclid']['diff_max_mas'] > RESCUE_DIFF_MAS
                info['rescue_rule'] = rescue_rule()
                bad = fc_fail or (differ and (info['rescue_rule'] == 'loose' or len(mg) < RESCUE_MIN_GAIA))
                if better and bad:
                    cls = 'euclid_rescued'
                    # the image's own Gaia pairs that the Euclid frame CONFIRMS (< 120 mas) join the anchored-frame Gaia pairs (they may
                    # include 2p / saturated-in-Euclid stars the 5p/6p anchored match cannot see); the others were false pairs
                    ok_own = (rr < 120.0)
                    if ok_own.any():
                        own = pd.DataFrame({'hst_index': mg.hst_index.to_numpy(int)[ok_own], 'hst_x_gdc': mg.hst_x_gdc.to_numpy()[ok_own],
                                            'hst_y_gdc': mg.hst_y_gdc.to_numpy()[ok_own], 'gaia_source_id': mg.gaia_source_id.astype(str).to_numpy()[ok_own],
                                            'gaia_ra_prop': mg.gaia_ra_prop.to_numpy()[ok_own], 'gaia_dec_prop': mg.gaia_dec_prop.to_numpy()[ok_own],
                                            'residual_x': (mg.hst_x_gdc.to_numpy() - ex)[ok_own], 'residual_y': (mg.hst_y_gdc.to_numpy() - ey)[ok_own],
                                            'match_method': 'own_gaia_xmatch_confirmed_by_euclid'})
                        MG = own if MG is None or not len(MG) else pd.concat([MG, own], ignore_index=True)
                        MG = MG.drop_duplicates('hst_index', keep='first').drop_duplicates('gaia_source_id', keep='first').reset_index(drop=True)
                        info['n_gaia_anchor_match_incl_own'] = int(len(MG))
                    info['rescue_reason'] = (f'frame check {fc:.0f} mas' if fc_fail else
                                             f'Gaia vs Euclid frame differ by up to {info["gaia_vs_euclid"]["diff_max_mas"]:.0f} mas') + \
                                            f'; {info["n_anchor"]} Euclid anchors vs {len(mg)} Gaia stars; rule {info["rescue_rule"]}'
        elif t is not None:
            cls = 'euclid_recovered'
        info['class'] = cls
        if cls in ('euclid_recovered', 'euclid_rescued'):
            if write_files:
                write_transformation(d / nm['trans'], t, info)
                (MG if MG is not None else pd.DataFrame(columns=['hst_index', 'gaia_source_id'])).to_csv(d / nm['gaia'], index=False)
            anchored[d.name] = (t, MG, cl, info)
        if write_files:
            (d / nm['status']).write_text(json.dumps(_jsonable(info), indent=1))
        elif out_dir is not None:                                  # dry run: per-image status into out_dir only
            (Path(out_dir) / 'status').mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / 'status' / f'{d.name}_{nm["status"]}').write_text(json.dumps(_jsonable(info), indent=1))
        row = {'image': d.name, 'class': cls, 'anchor_ok': info.get('anchor_ok'), 'reason': info.get('reason', ''),
               'n_hst': info.get('n_hst'), 'n_anchor': info.get('n_anchor'), 'n_ref_gaia': info.get('n_ref_gaia'),
               'n_ref_ext': info.get('n_ref_ext'), 'n_ref_pt': info.get('n_ref_pt'), 'fit_classes': info.get('fit_classes'),
               'rms_gaia_mas': (info.get('fit_gaia') or {}).get('rms_mas'), 'n_fit_gaia': (info.get('fit_gaia') or {}).get('n'),
               'rms_ext_mas': (info.get('fit_ext') or {}).get('rms_mas'), 'n_fit_ext': (info.get('fit_ext') or {}).get('n'),
               'gal_floor_mas': info.get('gal_floor_mas'), 'search_fap': info.get('search_fap'), 'search_peak': info.get('search_peak'),
               'header_offset_mas': (info.get('header') or {}).get('diff_centre_mas'),
               'header_rot_deg': (info.get('header') or {}).get('diff_rot_deg'),
               'n_gaia_xmatch': info.get('n_gaia_xmatch'), 'gaia_frame_check_mas': info.get('gaia_frame_check_mas'),
               'gaia_vs_euclid_max_mas': (info.get('gaia_vs_euclid') or {}).get('diff_max_mas'),
               'gaia_vs_euclid_centre_mas': (info.get('gaia_vs_euclid') or {}).get('diff_centre_mas'),
               'gaia_vs_euclid_rot_deg': (info.get('gaia_vs_euclid') or {}).get('diff_rot_deg'),
               'gaia_vs_euclid_scale_ppm': (info.get('gaia_vs_euclid') or {}).get('diff_scale_ppm'),
               'n_own_gaia_consistent': info.get('n_own_gaia_consistent'), 'n_gaia_anchor_match': info.get('n_gaia_anchor_match'),
               'gaia_anchor_match_med_mas': info.get('gaia_anchor_match_med_mas'), 'dt_yr': info.get('dt_yr')}
        rows.append(row)
        print(f'  anchor [{k:3d}/{len(img_dirs)}] {d.name}: {cls:16s} ' +
              (f"{info['n_anchor']} anchors ({(info.get('fit_gaia') or {}).get('n', 0)} Gaia {(info.get('fit_gaia') or {}).get('rms_mas', np.nan):.1f} mas, "
               f"{(info.get('fit_ext') or {}).get('n', 0)} ext {(info.get('fit_ext') or {}).get('rms_mas', np.nan):.1f} mas), header off "
               f"{info['header']['diff_centre_mas']:.0f} mas" if info.get('anchor_ok') else f"anchor failed: {info.get('reason')}") +
              (f"; Gaia frame: check {info.get('gaia_frame_check_mas', np.nan):.0f} mas, vs Euclid max "
               f"{(info.get('gaia_vs_euclid') or {}).get('diff_max_mas', np.nan):.0f} mas" if has_gaia else ''), flush=True)
    R = pd.DataFrame(rows)
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        R.to_csv(Path(out_dir) / f'{L}_anchor_summary.csv', index=False)
    print(f'  anchor stage: {len(R)} images, classes {R["class"].value_counts().to_dict()} ({time.time() - t_start:.0f}s)', flush=True)
    return R, anchored


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ── the HST x Euclid match of an anchored image ───────────────────────────────

def match_image_anchored(store, img_dir, units, gaia_lookup, fill, det_cache, t, MG, cls_lookup, frame_chk, radius_as):
    """Euclid-anchored image: the class-aware match through the ANCHOR frame t; HST-side Gaia ids from the anchored-frame Gaia match MG."""
    hgid = dict(zip(MG.hst_index.astype(int), MG.gaia_source_id.astype(str))) if MG is not None and len(MG) else {}
    return match_image_classaware(store, img_dir, units, gaia_lookup, fill, det_cache, t, hgid, cls_lookup, frame_chk, radius_as,
                                  method='euclid_anchor_gdc_px')


def match_image_gaiaframe(store, img_dir, units, gaia_lookup, fill, det_cache, G, radius_as):
    """BP3M_EUCLID_CLASSMATCH=1 for an image with its own Gaia frame: the standard frame check of match_image_direct (same rule, same
    failure), then the class-aware match through transformation.csv with the HST-side Gaia ids of matched_gaia.csv."""
    from bp3m.pipeline.cross_match_ground import read_transformation
    from bp3m.pipeline.ground_stores import _is_num
    img_dir = Path(img_dir)
    t = {k: (float(v) if _is_num(v) else v) for k, v in read_transformation(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'transformation')).items()}
    chk, mg = _gaia_frame_check(img_dir, t, pos=True)
    if not np.isfinite(chk) or chk > 60.0:
        return None, f'HST frame check failed ({chk:.0f} mas)', {}
    hgid = dict(zip(mg.hst_index.astype(int), mg.gaia_source_id.astype(str)))
    cl = image_source_classes(store, img_dir, units, t, det_cache, G)
    return match_image_classaware(store, img_dir, units, gaia_lookup, fill, det_cache, t, hgid, cl, chk, radius_as,
                                  method='classmatch_gdc_px')


def match_image_classaware(store, img_dir, units, gaia_lookup, fill, det_cache, t, hgid, cls_lookup, frame_chk, radius_as, method):
    """cross_match_direct.match_image_direct through the frame t with CLASS-AWARE propagation of the Euclid detections (src_1118_classmatch,
    COSMOS 11-18 diagnosis: the standard matcher moves zero-PM galaxies with the field-typical STAR PM, (-1.4, -4.0) mas/yr in COSMOS =
    86 mas at 2004, so their counterparts sit at the edge of the 0.12" window):
      gaia : Euclid calibrator with Gaia astrometry -> Euclid position + Gaia PM / parallax (as the standard matcher), radius r0;
      ext  : >= 2 Euclid detections, median SPREAD_MODEL > EXT_SPREAD -> zero PM and parallax, radius r0;
      pt   : point-like non-Gaia (or a single detection few exposures cover) -> field-typical PM / parallax (standard), radius
             hypot(r0, PM_TOL |dt|);
      cr   : ONE Euclid detection although >= CR_MIN_COVER exposures cover it -> likely cosmic ray / artefact: not matched, COUNTED.
    Mutual nearest neighbours.  Per row audit columns: src_class, src_ndet, src_spread_med, src_ncover, pm_model, radius_mas,
    n_within_radius (Euclid detections of the same exposure inside the row's radius around the HST detection: > 1 = confusion).
    Returns (matches or None, reason or None, stats)."""
    from astropy.io import fits
    from astropy.time import Time
    from scipy.spatial import cKDTree
    from bp3m.astro_utils import get_tele_position, get_parallax_factors
    from bp3m.pipeline.cross_match_ground import build_ext_df
    from bp3m.pipeline.cross_match_direct import sky_to_gdc_px, _hst_extra_columns
    L = store.label; img_dir = Path(img_dir); name = img_dir.name
    with fits.open(img_dir / f'{name}_flc_catalog.fits') as h:
        d = h[1].data
        hx = np.asarray(d['x_gdc'], float); hy = np.asarray(d['y_gdc'], float)
    mjd_hst = float(fits.getheader(img_dir / f'{name}_flc.fits', 0).get('EXPSTART'))
    t_hst = Time(mjd_hst, format='mjd'); tele = get_tele_position(t_hst, curr_id='earth')
    ok_h = np.isfinite(hx) & np.isfinite(hy); hidx = np.where(ok_h)[0]
    th = cKDTree(np.c_[hx[ok_h], hy[ok_h]])
    _, _, ps_mas = sky_to_gdc_px(np.array([t['ra_cen']]), np.array([t['dec_cen']]), t)
    r0 = radius_as * 1000.0 / ps_mas
    ptol = pm_tol()
    lo_r, hi_r, lo_d, hi_d = (lambda r, dd: (r.min(), r.max(), dd.min(), dd.max()))(*gdc_to_sky(hx[ok_h], hy[ok_h], t))
    pad = 30.0 / 3600.0
    parts = []
    st = dict(n_cr_flagged_in_hit_quads=0, n_cr_near_hst=0, n_unclassified_near_hst=0, cr_rule=f'n_det == 1 and n_cover >= {CR_MIN_COVER}', pm_tol_masyr=ptol)
    for unit in units.unit.astype(np.int64):
        fpk = ('fp', int(unit))
        if fpk not in det_cache:
            det_cache[fpk] = store.footprints(unit)
        fp = det_cache[fpk]
        hit = fp[(fp.ra_min - pad < hi_r) & (fp.ra_max + pad > lo_r) & (fp.dec_min - pad < hi_d) & (fp.dec_max + pad > lo_d)]
        if not len(hit):
            continue
        E = build_ext_df(store, unit, list(hit.det), gaia_lookup, fill, det_cache)
        if E is None or not len(E):
            continue
        dt = (t_hst.jyear - Time(E[f'{L}_mjd'].iloc[0], format='mjd').jyear)
        sid = E.source_id.astype(np.int64).to_numpy()
        info_ = [cls_lookup.get(int(s_)) for s_ in sid]
        known = np.array([i_ is not None for i_ in info_], bool)
        cls = np.array([i_[0] if i_ is not None else 'pt' for i_ in info_], dtype=object)
        ndet = np.array([i_[1] if i_ is not None else -1 for i_ in info_]); spr = np.array([i_[2] if i_ is not None else np.nan for i_ in info_])
        ncov = np.array([i_[3] if i_ is not None else -1 for i_ in info_])
        egid0 = E.gaia_source_id.fillna('').astype(str).replace({'nan': '', 'None': ''}).to_numpy()
        is_g = np.array([len(a) > 3 for a in egid0], bool) & E.has_gaia.to_numpy(bool)
        cls = np.where(is_g, 'gaia', np.where(cls == 'gaia', 'pt', cls))      # a Gaia source without Gaia astrometry here: unknown PM
        ext = cls == 'ext'
        pmra = np.where(ext, 0.0, E.pmra.to_numpy()); pmde = np.where(ext, 0.0, E.pmdec.to_numpy())
        plx = np.where(ext, 0.0, E.parallax.to_numpy())
        # build_ext_df barycentric-ised every row with its (fill) parallax at the Euclid epoch: undo it for the zero-parallax rows
        _obs = store.tele_xyz(unit)
        cosd = np.cos(np.radians(E.dec.to_numpy()))
        pe_ra, pe_de = get_parallax_factors(E.ra.to_numpy(), E.dec.to_numpy(), _obs)
        ra_b = E.ra.to_numpy() + np.where(ext, E.parallax.to_numpy() * pe_ra / MAS_PER_DEG / cosd, 0.0)
        de_b = E.dec.to_numpy() + np.where(ext, E.parallax.to_numpy() * pe_de / MAS_PER_DEG, 0.0)
        p_ra, p_de = get_parallax_factors(ra_b, de_b, tele)
        ra_p = ra_b + (pmra * dt + plx * p_ra) / MAS_PER_DEG / cosd
        de_p = de_b + (pmde * dt + plx * p_de) / MAS_PER_DEG
        ex, ey, _ = sky_to_gdc_px(ra_p, de_p, t)
        # likely cosmic rays / artefacts: out of the match, counted (and how many sat within r0 of an HST detection)
        crm = cls == 'cr'
        if crm.any():
            st['n_cr_flagged_in_hit_quads'] += int(crm.sum())
            dcr, _ = th.query(np.c_[ex[crm], ey[crm]], distance_upper_bound=r0)
            st['n_cr_near_hst'] += int(np.isfinite(dcr).sum())
        if (~known).any():                                         # outside the classified box (> 2" beyond the image): treated 'pt'
            dun, _ = th.query(np.c_[ex[~known], ey[~known]], distance_upper_bound=r0)
            st['n_unclassified_near_hst'] += int(np.isfinite(dun).sum())
        keepE = ~crm
        if not keepE.any():
            continue
        sel = np.where(keepE)[0]
        ex, ey = ex[sel], ey[sel]
        rad_e = np.where(cls[sel] == 'pt', np.hypot(r0, ptol * abs(dt) / ps_mas), r0)
        rmax = float(rad_e.max())
        te = cKDTree(np.c_[ex, ey])
        d1, j1 = te.query(np.c_[hx[ok_h], hy[ok_h]], distance_upper_bound=rmax)
        d2, j2 = th.query(np.c_[ex, ey], distance_upper_bound=rmax)
        okm = np.isfinite(d1)
        hl = np.where(okm)[0]; ej = j1[okm]
        mutual = (j2[ej] == hl) & (d1[okm] < rad_e[ej])
        hl, ej = hl[mutual], ej[mutual]
        if not len(hl):
            continue
        hi = hidx[hl]
        egid = egid0[sel][ej]
        hg = np.array([hgid.get(int(i), '') for i in hi])
        eg_ok = np.array([len(a) > 3 for a in egid], bool); hg_ok = np.array([len(a) > 3 for a in hg], bool)
        conflict = eg_ok & hg_ok & (egid != hg)
        keep = ~conflict
        hi, ej, egid, hg = hi[keep], ej[keep], egid[keep], hg[keep]
        gid = np.where([len(a) > 3 for a in egid], egid, np.where([len(a) > 3 for a in hg], hg, ''))
        # confusion: Euclid detections of this exposure inside the row's radius around the HST detection
        nwin = np.array([len(l_) for l_ in te.query_ball_point(np.c_[hx[hi], hy[hi]], r=rad_e[ej])], int)
        rx, ry = hx[hi] - ex[ej], hy[hi] - ey[ej]
        ee = sel[ej]
        sig_e = E.ra_error.to_numpy()[ee] / ps_mas
        s_pm = np.where(cls[ee] == 'ext', 0.0, np.hypot(E.pmra_error.to_numpy()[ee], E.pmdec_error.to_numpy()[ee]) / np.sqrt(2) * abs(dt) / ps_mas)
        res_sig = np.hypot(rx, ry) / np.sqrt(sig_e ** 2 + s_pm ** 2 + 0.5 ** 2)
        u_, d_, s_ = store.decode(sid[ee])
        pm_model = np.where(cls[ee] == 'gaia', 'gaia5d', np.where(cls[ee] == 'ext', 'zero', 'fill'))
        m = pd.DataFrame({'hst_index': hi, 'hst_x_gdc': hx[hi], 'hst_y_gdc': hy[hi],
                          f'{L}_source_id': sid[ee],
                          f'{L}_ra_prop': ra_p[ee], f'{L}_dec_prop': de_p[ee], f'{L}_ra_hst_epoch': ra_p[ee], f'{L}_dec_hst_epoch': de_p[ee],
                          f'{L}_x_hst': ex[ej], f'{L}_y_hst': ey[ej], f'{L}_rmag': E.mag.to_numpy()[ee],
                          'residual_x': rx, 'residual_y': ry, 'residual_sigma': res_sig,
                          f'{L}_expnum': u_, f'{L}_ext': d_, f'{L}_src_index': s_, f'{L}_mjd': float(E[f'{L}_mjd'].iloc[0]),
                          'gaia_source_id': gid, 'match_method': method, 'frame_check_mas': frame_chk,
                          'src_class': cls[ee], 'src_ndet': ndet[ee], 'src_spread_med': spr[ee], 'src_ncover': ncov[ee],
                          'pm_model': pm_model, 'radius_mas': rad_e[ej] * ps_mas, 'n_within_radius': nwin})
        parts.append(m)
    if not parts:
        return None, 'no matches', st
    M = pd.concat(parts, ignore_index=True)
    for k, v in _hst_extra_columns(img_dir, M.hst_index.to_numpy(int)).items():
        M[k] = v
    for c_ in ('gaia', 'ext', 'pt'):
        mm = M.src_class == c_
        st[f'n_rows_{c_}'] = int(mm.sum()); st[f'n_confused_{c_}'] = int((M.n_within_radius[mm] > 1).sum())
    return M, None, st


# ── joint fit: classes, rescued-image removal, anchored HST images ─────────────

def image_classes(field_dir: Path, label: str, images=None) -> dict:
    """image -> class from <label>_anchor.json (only images that have one)."""
    hst_root = Path(field_dir) / 'HST' / 'mastDownload' / 'HST'
    out = {}
    fn = names(label)['status']
    for d in sorted(hst_root.iterdir()):
        if images is not None and d.name not in images:
            continue
        f = d / fn
        if f.exists():
            try:
                out[d.name] = json.loads(f.read_text()).get('class')
            except Exception:
                raise RuntimeError(f'unreadable {f}')
    return out


def drop_rescued(imgs, spi, classes):
    """Rescued images leave the standard (Gaia transformation.csv + matched_gaia.csv) HST path; they come back anchored."""
    drop = [n for n in list(spi) if (n[:-3] if n.endswith(('_hi', '_lo')) else n) in
            {k for k, v in classes.items() if v == 'euclid_rescued'}]
    for n in drop:
        spi.pop(n, None)
        if isinstance(imgs, dict):
            imgs.pop(n, None)
    return drop


def build_anchored_hst_images(field_dir, label, matches, classes, pos_err_floor, pos_corr_table=None, pos_corr_model=None, min_rows=5,
                              use_anchor_gaia=True):
    """Anchored HST images for the joint solve: meta from transformation_<label>_anchor.csv (prior = the standard header prior,
    r_init (a, b, c, d) = the anchor), stars = the Euclid match rows (star ids after assign_faint_star_ids: Gaia ids or faint
    negatives) + the anchored-frame Gaia pairs (matched_gaia_<label>_anchor.csv); an HST detection with two different ids is dropped,
    and a star id on two HST detections keeps the better one.  Returns (images, stars_per_image, set of Gaia ids, per-image counts)."""
    from bp3m.data_loader_flc import _read_image_meta, _build_stars_df
    L = label; nm = names(L)
    pc = pcm = None
    if pos_corr_table is not None:
        from bp3m.pos_corr import PseudoGDCSet
        pc = PseudoGDCSet(pos_corr_table)
    if pos_corr_model is not None:
        from bp3m.pos_corr_basis import make_pos_corr
        pcm = make_pos_corr(pos_corr_model)
    hst_root = Path(field_dir) / 'HST' / 'mastDownload' / 'HST'
    images, spi, gids, counts = {}, {}, set(), {}
    for img, cls in sorted(classes.items()):
        if cls not in ('euclid_recovered', 'euclid_rescued'):
            continue
        d = hst_root / img
        if not (d / nm['trans']).exists():
            raise FileNotFoundError(f'{img}: class {cls} but {nm["trans"]} missing (no fallback)')
        meta = _read_image_meta(d, img, transformation_file=nm['trans'])
        if meta is None:
            raise FileNotFoundError(f'{img}: FLC / {nm["trans"]} unreadable')
        meta['euclid_anchor_class'] = cls
        meta[f'{L}_initialized'] = True
        g = matches[matches.hst_image == img] if len(matches) else matches
        rows = g[['hst_index', 'star_id']].rename(columns={'star_id': 'gaia_source_id'}) if len(g) else pd.DataFrame(columns=['hst_index', 'gaia_source_id'])
        rows = rows.assign(_q=g.residual_sigma.to_numpy(float) if len(g) else [])
        mgf = d / nm['gaia']
        if use_anchor_gaia and mgf.exists():           # (11-18 ev2: False under BP3M_EUCLID_V2 -- the v2 pass decided every identity)
            MG = pd.read_csv(mgf, dtype={'gaia_source_id': str})
            if len(MG):
                gr = pd.DataFrame({'hst_index': MG.hst_index.astype(int), 'gaia_source_id': MG.gaia_source_id.astype(np.int64),
                                   '_q': -1.0})                      # anchored-frame Gaia pairs first
                rows = pd.concat([gr, rows], ignore_index=True)
        rows['gaia_source_id'] = rows.gaia_source_id.astype(np.int64)
        rows = rows.drop_duplicates(['hst_index', 'gaia_source_id'])
        nid = rows.groupby('hst_index').gaia_source_id.nunique()
        amb = set(nid[nid > 1].index)                                    # one HST detection, two ids: drop
        rows = rows[~rows.hst_index.isin(amb)].sort_values(['_q', 'hst_index']).drop_duplicates('gaia_source_id')
        ov = rows[['hst_index', 'gaia_source_id']].reset_index(drop=True)
        st = _build_stars_df(d, img, None, pos_err_floor, pos_corr=pc, meta=meta, match_override=ov, pos_corr_model=pcm,
                             require_match_file=False)
        counts[img] = dict(cls=cls, n_rows=int(len(ov)), n_gaia=int((ov.gaia_source_id > 0).sum()), n_faint=int((ov.gaia_source_id < 0).sum()),
                           n_ambiguous_dropped=len(amb), admitted=False)
        if st is None or int(st.use_for_alignment.sum()) < min_rows:
            print(f'    {img}: {cls} NOT admitted ({0 if st is None else len(st)} detections)')
            continue
        images[img] = meta; spi[img] = st; counts[img]['admitted'] = True
        gids.update(int(x) for x in ov.gaia_source_id if x > 0)
        print(f'    {img}: {cls} admitted (anchor {nm["trans"]}; {len(st)} detections: {counts[img]["n_gaia"]} Gaia, '
              f'{counts[img]["n_faint"]} faint)')
    return images, spi, gids, counts


def run_class_table(field_dir, image_names, imgs) -> pd.DataFrame:
    """One row per HST image of the run's selection (plus any HST image in the solve): how it was anchored ('gaia' = its own Gaia
    cross-match frame, 'euclid_recovered', 'euclid_rescued', 'failed'), whether it is in the solve, and the anchor numbers."""
    field_dir = Path(field_dir)
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    labels = [k for k in LAST_JOIN if k.startswith('euclid')]
    L = labels[0] if labels else None
    base = lambda n: n[:-3] if n.endswith(('_hi', '_lo')) else n
    hst_in = {base(n) for n in image_names if not any(n.startswith(p + '_') for p in ('euclid', 'cfht', 'lsst', 'delve'))}
    jw_root = field_dir / 'JWST' / 'mastDownload' / 'JWST'
    hst_in = {n for n in hst_in if not (jw_root / n).is_dir()}         # 12-27: JWST images were listed as HST rows
    sel_p = hst_root.parent.parent / f'{field_dir.name}_selected_obsids.json'
    sel = set(map(str, json.loads(sel_p.read_text()))) if sel_p.exists() else set()
    rows = []
    for img in sorted(sel | hst_in):
        st = {}
        if L is not None and (hst_root / img / names(L)['status']).exists():
            st = json.loads((hst_root / img / names(L)['status']).read_text())
        m = imgs.get(img) or imgs.get(img + '_hi') or imgs.get(img + '_lo') or {}
        cls = m.get('euclid_anchor_class') or st.get('class') or ('gaia' if img in hst_in else 'failed')
        if img in hst_in and cls not in ('euclid_recovered', 'euclid_rescued'):
            cls = 'gaia'
        c = (LAST_JOIN.get(L, {}).get('counts', {}) or {}).get(img, {}) if L else {}
        gve = st.get('gaia_vs_euclid') or {}
        rows.append(dict(image=img, anchor_class=cls, in_solve=img in hst_in, instrument=m.get('instrument'), filter=m.get('filter'),
                         hst_mjd=m.get('hst_time_mjd', st.get('hst_mjd')), n_anchor=st.get('n_anchor'),
                         anchor_rms_gaia_mas=(st.get('fit_gaia') or {}).get('rms_mas'), anchor_n_gaia=(st.get('fit_gaia') or {}).get('n'),
                         anchor_rms_ext_mas=(st.get('fit_ext') or {}).get('rms_mas'), anchor_n_ext=(st.get('fit_ext') or {}).get('n'),
                         header_offset_mas=(st.get('header') or {}).get('diff_centre_mas'), n_gaia_xmatch=st.get('n_gaia_xmatch'),
                         gaia_frame_check_mas=st.get('gaia_frame_check_mas'), gaia_vs_euclid_max_mas=gve.get('diff_max_mas'),
                         gaia_vs_euclid_centre_mas=gve.get('diff_centre_mas'), n_gaia_anchor_match=st.get('n_gaia_anchor_match'),
                         joint_rows=c.get('n_rows'), joint_rows_gaia=c.get('n_gaia'), joint_rows_faint=c.get('n_faint'),
                         reason=st.get('reason', st.get('rescue_reason', ''))))
    return pd.DataFrame(rows)


__all__ = ['enabled', 'anchor_field', 'compute_anchor', 'match_image_anchored', 'image_classes', 'drop_rescued',
           'build_anchored_hst_images', 'names', 'CLASSES']
