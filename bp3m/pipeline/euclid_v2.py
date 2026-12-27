"""
Euclid + HST v2 matching pass (src_1118_ev2; coordinator / user 2026-11-18).  OPT-IN: products are made only by v2_match(); the joint
solve uses them only with BP3M_EUCLID_V2=1 (off = the classmatch code path, bit-identical).

The v1 solution (image_transformations.csv frames, stellar_astrometry.csv + v_cov_marginalised.npy 5D stars) is a MATCHING AID ONLY: it
predicts where a star falls; nothing from v1 enters the v2 likelihood (no positions, PMs, frames, priors).  Every detection enters at most one
star.  Matching happens in each image's own pixel frame (HST GDC px incl. the learned GDC model, Euclid exposure pseudo-pixels).

Steps
 1. inputs: v1 frames + stars; ALL HST catalogue detections; ALL Euclid store detections of the solved quadrants (merged into sources,
    n_det over exposures, n = 1 / 2 included).
 2. seeded re-match: every v1 star predicted (full 5D + 5x5 covariance, Earth / L2 observer) into every HST image and Euclid quadrant
    through the FINAL v1 frame; chi2 gate (prediction + detection + frame covariance) at p = P_GATE (chi2_2 = 13.8); unique assignment
    by chi2.  Euclid: gate at the merged-source level first (motion over the exposures' days is negligible), then per-exposure detections.
    Expected chance accepts = sum(local density of unassigned detections x gate area), by class (gaia / ext / pt) and magnitude; in
    each bin the gates are opened in order of their chance probability p while sum p <= CHANCE_FRAC x accepts (the remaining, larger
    gates stay closed: that star gets no detection in that image from this step); all-gates-open numbers are reported next to them.
    Euclid per-exposure gate: detection covariance x alpha^2 per class (alpha^2 = max(1, median chi2 / 1.386)) IN THE GATE ONLY; the
    likelihood covariances stay the store's (E1 model), uninflated (audit columns gate_alpha2 + likelihood_cov; ground_join asserts).
    A matched_gaia.csv detection may only go to its own Gaia star, and is never offered to the unseeded linking (no double counting).
 3. unseeded linking of what is left (point-like): Euclid-anchored tracklets (Euclid n>=3 source + >= 2 HST epochs, one 5D motion,
    plx ~ N(0, 1 mas), |PM - fill| <= PM_MAX); HST-only tracklets (>= 3 HST epochs, same chi2 rule; the budget is
    split equally over the defining epoch pairs, each pair gets the largest |PM - fill| limit and k that fit its share); HST-only 2-epoch pairs only when
    both epoch-sources are confirmed (>= 2 detections in different images of the epoch), mutual-unique, inside a density-limited radius
    (sum lambda <= budget per field); the reachable PM range per epoch pair is reported.  Each family gets a false-link budget; total <= 1.
 4. Euclid single / double detections (n = 1, 2) join ONLY as one more epoch of a star established by >= 2 independent epochs, inside the
    chi2 gate, accepted in order of chance probability p = rho_single x A_gate while sum p <= SINGLE_BUDGET; separation-density test
    reported (and the step can be disabled: singles=False).
Outputs (new files, tag <TAG>; label euclid_<TAG>): per HST image matched_euclid_<TAG>.csv (HST x Euclid edges with the v2 star key in
v2_star + audit columns), hstonly_euclid_<TAG>.csv (HST detections of HST-only stars), gaiaplus_euclid_<TAG>.csv (HST detections of Gaia
stars not in matched_gaia.csv); field: euclid_<TAG>_v2_summary.json, euclid_<TAG>_v2_images.csv, euclid_<TAG>_v2_stars.csv.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENV = 'BP3M_EUCLID_V2'
P_GATE = 1e-3
CHI2_GATE = 13.8155           # chi2_2 at p = 1e-3
CHI2_TIGHT = (9.2103, 5.9915, 4.6052)
CHANCE_FRAC = 0.01
PM_MAX = 100.0
EPOCH_GAP_D = 60.0
MERGE_AS = 0.08
HST_FLOOR_MAS = 5.0
EU_FLOOR_MAS = 3.0
SEED_NDET2 = os.environ.get("BP3M_EV2_SEED_NDET2") == "1"
RECOVERED_META = os.environ.get("BP3M_EV2_RECOVERED_META") == "1"
# 11-19 ev8 (approved, opt-in): BP3M_EV2_SEED_MAXERR_AS=<arcsec>: a v1 star is not seeded at an epoch where its predicted position (full 5D
# propagation incl. parallax, v1 covariance) has a 1-sigma error > that radius on either axis (it goes through the tracklet / singles path);
# BP3M_EV2_GATE_PMAX=<p>: a gate whose own chance probability p >= PMAX stays closed even when the cumulative budget would open it.
SEED_MAXERR_MAS = float(os.environ['BP3M_EV2_SEED_MAXERR_AS']) * 1000.0 if os.environ.get('BP3M_EV2_SEED_MAXERR_AS') else None
GATE_PMAX = float(os.environ['BP3M_EV2_GATE_PMAX']) if os.environ.get('BP3M_EV2_GATE_PMAX') else None     # 11-19 ev6: v1 euclid_recovered images read their meta from the anchor transformation (default off)     # 11-19 ev6: n_det == 2 Euclid sources join the seeded step (default off)
SEED_TRUTH = os.environ.get("BP3M_EV2_SEED_TRUTH") == "1"     # 11-19 TEST ONLY: seeded-step truth check for Gaia stars (dry mode)
PLX_PRIOR_MAS = 1.0
K_GRID = (5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0)
BUDGET = dict(euclid=0.4, hst3=0.3, hst2=0.3)
SINGLE_BUDGET = 1.0
MAG_BINS = (-99, 20, 22, 24, 25, 26, 99)
MAS_PER_DEG = 3.6e6


def enabled() -> bool:
    return os.environ.get(ENV, '') == '1'


# ── small geometry helpers ──────────────────────────────────────────────────────
def _pp(ra, dec, ra0, dec0, ps):
    from bp3m.astro_utils import plane_project
    return plane_project(np.asarray(ra, float), np.asarray(dec, float), ra0, dec0, ps)


def _pf(ra, dec, tele):
    from bp3m.astro_utils import get_parallax_factors
    return get_parallax_factors(np.asarray(ra, float), np.asarray(dec, float), tele)


def _gn(ra, dec, ra0, dec0):
    from ground_to_gaia_xmatch.geometry import gnomonic
    return gnomonic(np.asarray(ra, float), np.asarray(dec, float), ra0, dec0)


def _ign(x, y, ra0, dec0):
    from ground_to_gaia_xmatch.geometry import inverse_gnomonic
    return inverse_gnomonic(np.asarray(x, float), np.asarray(y, float), ra0, dec0)


def _epochs(mjds):
    o = np.argsort(mjds); g = np.zeros(len(mjds), int); k = 0
    for i in range(1, len(o)):
        if mjds[o[i]] - mjds[o[i - 1]] > EPOCH_GAP_D:
            k += 1
        g[o[i]] = k
    return g


def fit_motion(t, x, y, sx, sy, Px, Py, t0):
    """x/y [mas] = p0 + mu (t - t0) + plx P with plx ~ N(0, PLX_PRIOR).  Returns (params, cov, chi2, dof) or None."""
    n = len(t); dt = t - t0
    A = np.zeros((2 * n + 1, 5)); b = np.zeros(2 * n + 1); w = np.zeros(2 * n + 1)
    A[:n, 0] = 1; A[:n, 2] = dt; A[:n, 4] = Px; b[:n] = x; w[:n] = 1 / sx ** 2
    A[n:2 * n, 1] = 1; A[n:2 * n, 3] = dt; A[n:2 * n, 4] = Py; b[n:2 * n] = y; w[n:2 * n] = 1 / sy ** 2
    A[-1, 4] = 1.0; w[-1] = 1 / PLX_PRIOR_MAS ** 2
    N = A.T @ (A * w[:, None])
    try:
        C = np.linalg.inv(N)
    except np.linalg.LinAlgError:
        return None
    p = C @ (A.T @ (w * b)); r = b - A @ p
    return p, C, float(np.sum(w * r ** 2)), 2 * n - 4


# ── v1 stars: predicted position + covariance at an epoch ───────────────────────
def _star_cov(sa):
    n = len(sa); C = np.zeros((n, 5, 5))
    s = np.c_[sa.sigma_delta_racosdec, sa.sigma_delta_dec, sa.sigma_pmra_bp3m, sa.sigma_pmdec_bp3m, sa.sigma_parallax_bp3m].astype(float)
    s = np.nan_to_num(s, nan=1e3)
    names = {(0, 1): 'corr_dra_ddec', (0, 2): 'corr_dra_pmra', (0, 3): 'corr_dra_pmdec', (0, 4): 'corr_dra_plx', (1, 2): 'corr_ddec_pmra',
             (1, 3): 'corr_ddec_pmdec', (1, 4): 'corr_ddec_plx', (2, 3): 'corr_pmra_pmdec', (2, 4): 'corr_pmra_plx', (3, 4): 'corr_pmdec_plx'}
    for i in range(5):
        C[:, i, i] = s[:, i] ** 2
    for (i, j), k in names.items():
        v = np.nan_to_num(sa[k].to_numpy(float)) * s[:, i] * s[:, j]
        C[:, i, j] = C[:, j, i] = v
    return C


def predict(sa, C5, t_jyear, tele):
    """Sky position [deg] and (ra*, dec) covariance [mas^2] of v1 stars at t for an observer."""
    ra = sa.ra.to_numpy(float); de = sa.dec.to_numpy(float)
    dt = t_jyear - sa.Gaia_time.to_numpy(float)
    Pa, Pd = _pf(ra, de, tele)
    cd = np.cos(np.radians(de))
    plx = np.nan_to_num(sa.parallax_bp3m.to_numpy(float))
    x = sa.delta_racosdec_bp3m.to_numpy(float) + sa.pmra_bp3m.to_numpy(float) * dt + plx * Pa
    y = sa.delta_dec_bp3m.to_numpy(float) + sa.pmdec_bp3m.to_numpy(float) * dt + plx * Pd
    n = len(sa); J = np.zeros((n, 2, 5)); J[:, 0, 0] = 1; J[:, 1, 1] = 1; J[:, 0, 2] = dt; J[:, 1, 3] = dt; J[:, 0, 4] = Pa; J[:, 1, 4] = Pd
    Cp = np.einsum('nij,njk,nlk->nil', J, C5, J)
    return ra + np.nan_to_num(x) / MAS_PER_DEG / cd, de + np.nan_to_num(y) / MAS_PER_DEG, Cp


# ── frames ──────────────────────────────────────────────────────────────────────
class Frame:
    """The FINAL v1 frame of one image: sky <-> image pixels (HST GDC px incl. the GDC model / Euclid pseudo-px)."""
    def __init__(self, r):
        self.M = np.array([[r.a, r.b], [r.c, r.d]], float); self.Mi = np.linalg.inv(self.M)
        self.ps = float(r.pixel_scale_mas) / np.sqrt(abs(r.a * r.d - r.b * r.c))
        self.ra0, self.dec0 = float(r.ra0_final), float(r.dec0_final)
        self.Xo, self.Yo = float(r.Xo_pivot), float(r.Yo_pivot)
        # sigma_dra0_mas is the error of the RA COORDINATE shift ((ra0_final - ra0) x 3.6e6), not of the shift on the sky: the
        # sky value is x cos(dec).  Without it the pointing term was too large in RA by 1 / cos(dec) (audit review 186 item 2b).
        self.s_pt = np.hypot(r.sigma_dra0_mas * np.cos(np.radians(self.dec0)), r.sigma_ddec0_mas) / np.sqrt(2) / self.ps   # px on the sky
        self.s_ab = float(np.nanmax([r.sigma_a, r.sigma_b, r.sigma_c, r.sigma_d]))

    def to_px(self, ra, dec, C_mas=None):
        x, y = _pp(ra, dec, self.ra0, self.dec0, self.ps)
        v = self.Mi @ np.vstack([x, y]); X, Y = v[0] + self.Xo, v[1] + self.Yo
        if C_mas is None:
            return X, Y, None
        Jm = self.Mi @ np.diag([-1.0 / self.ps, 1.0 / self.ps])
        return X, Y, np.einsum('ij,njk,lk->nil', Jm, C_mas, Jm)

    def var_frame(self, X, Y):
        return self.s_pt ** 2 + (np.hypot(X - self.Xo, Y - self.Yo) * self.s_ab) ** 2

    def to_sky(self, X, Y):
        v = self.M @ np.vstack([np.asarray(X) - self.Xo, np.asarray(Y) - self.Yo])
        # plane_project: x = -xi / ps, y = eta / ps
        return _ign(-v[0] * self.ps, v[1] * self.ps, self.ra0, self.dec0)


def _chi2_2(dx, dy, C):
    det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
    return (C[:, 1, 1] * dx * dx - 2 * C[:, 0, 1] * dx * dy + C[:, 0, 0] * dy * dy) / det, det


def _assign(pairs):
    """Unique assignment by chi2: pairs DataFrame (star, det, chi2, ...) -> accepted rows (each star once, each det once)."""
    if not len(pairs):
        return pairs
    p = pairs.sort_values('chi2', kind='stable')
    p = p.drop_duplicates('det', keep='first').drop_duplicates('star', keep='first')
    return p


# ── main ────────────────────────────────────────────────────────────────────────
def v2_match(field_dir, v1_dir, store, tag_out, pos_corr_model=None, pos_err_floor=0.01, blind_gaia=False, write=True, singles=True,
             out_dir=None, verbose=True):
    """See the module docstring.  store = the Euclid store of the v1 run (its label = the v1 label); outputs are labelled euclid_<tag_out>."""
    from astropy.io import fits
    from astropy.time import Time
    from scipy.spatial import cKDTree
    from bp3m.astro_utils import get_tele_position
    from bp3m.data_loader_flc import _read_image_meta, _build_stars_df, resolve_gaia_csvs
    from bp3m.data_loader_ground import collect_ground_matches, assign_faint_star_ids
    from bp3m.pipeline.cross_match_ground import field_typical_astrometry, read_transformation
    from bp3m.pipeline.cross_match_direct import _field_centre, _hst_extra_columns
    from bp3m.pipeline import euclid_anchor as ea
    from bp3m.pipeline.ground_stores import _is_num
    T0 = time.time()
    field_dir, v1_dir = Path(field_dir), Path(v1_dir)
    L1 = store.label; L2 = f'euclid_{tag_out}'
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    ra_c, dec_c = _field_centre(field_dir)
    say = (lambda *a: print('  [v2 %5.0fs]' % (time.time() - T0), *a, flush=True)) if verbose else (lambda *a: None)
    S1 = {}
    # ---------- 1. v1 inputs
    IT = pd.read_csv(v1_dir / 'image_transformations.csv')
    sa = pd.read_csv(v1_dir / 'stellar_astrometry.csv', low_memory=False)
    good = np.isfinite(sa.pmra_bp3m) & np.isfinite(sa.delta_racosdec_bp3m) & (sa.sigma_pmra_bp3m < 500)
    sa = sa[good].reset_index(drop=True)
    if blind_gaia:
        sa = sa[sa.Gaia_id < 0].reset_index(drop=True)
    C5 = _star_cov(sa)
    sid = sa.Gaia_id.to_numpy(np.int64)
    # v1 star -> Euclid detections and class (rebuild the v1 faint ids exactly as join_ground)
    sel_p = hst_root.parent.parent / f'{field_dir.name}_selected_obsids.json'
    sel = set(map(str, json.loads(sel_p.read_text()))) if sel_p.exists() else None
    m1 = collect_ground_matches(field_dir, L1, images=sel)
    m1 = assign_faint_star_ids({L1: m1})[L1]; m1 = m1[m1.is_gaia | m1.link_ok]
    gpaths = resolve_gaia_csvs(field_dir)[0]
    gl = pd.concat([pd.read_csv(p, usecols=lambda c: c in ('pmra', 'pmdec', 'parallax')) for p in gpaths])
    fill = field_typical_astrometry(gl.pmra.dropna(), gl.pmdec.dropna(), plx=gl.parallax.dropna())
    hst_names = [n for n in IT.image_name if not n.startswith('euclid')]
    eu_names = [n for n in IT.image_name if n.startswith(L1 + '_')]
    say(f'v1: {len(sa)} stars ({int((sid > 0).sum())} Gaia), {len(hst_names)} HST images, {len(eu_names)} Euclid quadrants; fill {fill["pmra"]:.2f} {fill["pmdec"]:.2f}')
    # ---------- HST detections (all), loader positions (learned GDC model applied as in v1)
    pcm = None
    if pos_corr_model:
        from bp3m.pos_corr_basis import make_pos_corr
        pcm = make_pos_corr(pos_corr_model)
    from bp3m.pipeline import euclid_maggate as _mg
    cls_v1 = ea.image_classes(field_dir, L1)          # v1 anchor classes (empty when the v1 run had no Euclid anchor)
    S1['v1_anchor_classes'] = {k: v for k, v in cls_v1.items() if v != 'gaia'}
    HD, frames, mjd_img, tele_img, truth_h, v1_gaia_h = [], {}, {}, {}, {}, {}
    ITi = IT.set_index('image_name')
    for nm in hst_names:
        base = nm[:-3] if nm.endswith(('_hi', '_lo')) else nm
        d = hst_root / base
        meta = _read_image_meta(d, base)
        if meta is None and RECOVERED_META and cls_v1.get(base) == 'euclid_recovered':
            # 11-19 (src_1119_ev6, approved, opt-in BP3M_EV2_RECOVERED_META=1): a v1 Euclid-recovered image has no GaiaHub
            # transformation.csv (its Gaia cross-match failed); its meta comes from the v1 anchor transformation (same schema / frame,
            # as the CFHT-relative fallback of the loader). Off: the image is skipped as before (0 detections in v2).
            meta = _read_image_meta(d, base, transformation_file=ea.names(L1)['trans'])
            S1.setdefault('recovered_meta_images', []).append(base)
        if meta is None:
            continue
        with fits.open(d / f'{base}_flc_catalog.fits') as h:
            c = h[1].data; nc = len(c)
            star = np.asarray(c['is_star_candidate'], bool); nsat = np.asarray(c['n_sat'], int); mab = np.asarray(c['mag_ab'], float)
        ov = pd.DataFrame({'hst_index': np.arange(nc), 'gaia_source_id': np.arange(nc, dtype=np.int64) + 1})
        st = _build_stars_df(d, base, None, pos_err_floor, meta=meta, match_override=ov, pos_corr_model=pcm, require_match_file=False)
        st['hst_index'] = ov.hst_index.to_numpy()[:len(st)] if len(st) == nc else st.Gaia_id.to_numpy() - 1
        st = st[np.isfinite(st.X) & np.isfinite(st.Y)]
        fr = Frame(ITi.loc[nm]); frames[nm] = fr
        mjd = float(meta['hst_time_mjd']); mjd_img[nm] = mjd
        tele_img[nm] = get_tele_position(Time(mjd, format='mjd'), curr_id='earth')
        _anc_g = d / ea.names(L1)['gaia']
        if cls_v1.get(base) in ('euclid_recovered', 'euclid_rescued'):
            # the v1 run anchored this image on Euclid (its own Gaia cross-match frame failed or was rejected): the anchored-frame Gaia
            # pairs bind detections, never matched_gaia.csv (j8pu5bn*: all GaiaHub pairs false)
            if _anc_g.exists():
                g = pd.read_csv(_anc_g, dtype={'gaia_source_id': str})
                v1_gaia_h.update({(nm, int(i)): s for i, s in zip(g.hst_index, g.gaia_source_id)})
        elif (__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched')).exists():
            g = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched'), dtype={'gaia_source_id': str})
            if os.environ.get('BP3M_GAIA_MAGGATE', '') == '1' or os.environ.get('BP3M_GAIA_POSGATE', '') == '1':   # 11-18 opt-in GaiaHub-pair gates
                from bp3m.pipeline import gaia_pair_gate as _gpg
                g, _ok = _gpg.gated_match(d, g)
                if not _ok:
                    g = g.iloc[0:0]
            v1_gaia_h.update({(nm, int(i)): s for i, s in zip(g.hst_index, g.gaia_source_id)})
        HD.append(pd.DataFrame({'image': nm, 'hst_index': st.hst_index.to_numpy(int), 'X': st.X.to_numpy(), 'Y': st.Y.to_numpy(),
                                'sx': st.x_hst_err.to_numpy(), 'sy': st.y_hst_err.to_numpy(), 'rxy': st.xy_hst_corr.to_numpy(),
                                'mag': st.mag.to_numpy(), 'pt': star[st.hst_index.to_numpy(int)] & (nsat[st.hst_index.to_numpy(int)] == 0),
                                'mag_ab': mab[st.hst_index.to_numpy(int)], 'hstar': star[st.hst_index.to_numpy(int)],
                                'filt': _mg.image_filter(d) if _mg.enabled() else ''}))
    HD = pd.concat(HD, ignore_index=True); HD['det'] = np.arange(len(HD))
    epoch_of = dict(zip(sorted(mjd_img), _epochs(np.array([mjd_img[n] for n in sorted(mjd_img)]))))
    HD['epoch'] = HD.image.map(epoch_of); HD['mjd'] = HD.image.map(mjd_img)
    say(f'HST: {len(HD)} detections in {len(frames)} images, {len(set(epoch_of.values()))} epochs')
    # match-time vs final frame per HST image
    img_rows = []
    for nm, fr in frames.items():
        base = nm[:-3] if nm.endswith(('_hi', '_lo')) else nm
        _tfp = __import__('bp3m.match_files', fromlist=['path']).path(hst_root / base, 'transformation')
        if RECOVERED_META and not _tfp.exists() and base in S1.get('recovered_meta_images', []):
            _tfp = hst_root / base / ea.names(L1)['trans']     # (ev6 RECOVERED_META) the match-time frame of a recovered image = its v1 anchor frame
        tf = {k: (float(v) if _is_num(v) else v) for k, v in read_transformation(_tfp).items()}
        g = HD[HD.image == nm]; gg = g.iloc[np.linspace(0, len(g) - 1, min(len(g), 400)).astype(int)]
        r1, d1 = ea.gdc_to_sky(gg.X.to_numpy(), gg.Y.to_numpy(), tf); r2, d2 = fr.to_sky(gg.X.to_numpy(), gg.Y.to_numpy())
        x1, y1 = _gn(r1, d1, ra_c, dec_c); x2, y2 = _gn(r2, d2, ra_c, dec_c); dd = np.hypot(x2 - x1, y2 - y1)
        img_rows.append(dict(image=nm, epoch=epoch_of[nm], mjd=mjd_img[nm], frame_shift_med_mas=float(np.median(dd)), frame_shift_max_mas=float(dd.max()),
                             frame_shift_dx_mas=float(np.median(x2 - x1)), frame_shift_dy_mas=float(np.median(y2 - y1))))
    IMG = pd.DataFrame(img_rows).set_index('image')
    # ---------- Euclid detections of the solved quadrants (+ merged sources)
    ED = []
    for nm in eu_names:
        u, dq = int(nm.split('_')[-2]), int(nm.split('_')[-1])
        src, mg, t = store.load_detector(u, dq)
        if not len(src):
            continue
        r = ITi.loc[nm]; fr = Frame(r); frames[nm] = fr
        ra0o = r.ra0_final - r.delta_ra0_mas / MAS_PER_DEG; de0o = r.dec0_final - r.delta_dec0_mas / MAS_PER_DEG
        xi, eta = _gn(src.ra_al, src.dec_al, ra0o, de0o)
        gm = dict(zip(mg.src_index, mg.gaia_source_id.astype(str))) if len(mg) else {}
        ED.append(pd.DataFrame({'image': nm, 'unit': u, 'qdet': dq, 'src_index': src.src_index.to_numpy(), 'ra': src.ra_al.to_numpy(), 'dec': src.dec_al.to_numpy(),
                                'X': -xi / fr.ps, 'Y': eta / fr.ps, 'sig': src.sig_mas.to_numpy() / fr.ps, 'mag': src.mag.to_numpy(),
                                'spread': src.spread_model.to_numpy(), 'mjd': float(t['mjd']), 'gaia': [gm.get(int(s), '') for s in src.src_index],
                                'cnisp': src.cal_c_nisp.to_numpy() if 'cal_c_nisp' in src else np.nan}))
    ED = pd.concat(ED, ignore_index=True)
    ED['source_id'] = _encode(store, ED)
    ED = ED[np.isfinite(ED.ra) & np.isfinite(ED.dec) & np.isfinite(ED.sig) & (ED.sig > 0)]
    ED = ED.drop_duplicates('source_id').reset_index(drop=True); ED['det'] = np.arange(len(ED))
    ex, ey = _gn(ED.ra, ED.dec, ra_c, dec_c)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(np.c_[ex, ey]).query_pairs(MERGE_AS * 1000.0, output_type='ndarray')
    N = len(ED); A_ = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(N, N)) if len(pr) else coo_matrix((N, N))
    _, ED['src'] = connected_components(A_, directed=False)
    ED['ex'], ED['ey'] = ex, ey
    w = 1.0 / (ED.sig * 1.0) ** 2
    ES = ED.assign(wx=w * ex, wy=w * ey, w=w).groupby('src').agg(wx=('wx', 'sum'), wy=('wy', 'sum'), w=('w', 'sum'), n_det=('det', 'size'),
                                                              spread=('spread', 'median'), mag=('mag', 'median'), mjd=('mjd', 'mean'),
                                                              gaia=('gaia', 'max'), sigmas=('sig', 'median'), cnisp=('cnisp', 'median'))
    ES['x'] = ES.wx / ES.w; ES['y'] = ES.wy / ES.w
    ps_eu = float(np.median([frames[n].ps for n in eu_names]))
    ES['sig'] = np.hypot(ES.sigmas * ps_eu / np.sqrt(ES.n_det), EU_FLOOR_MAS)
    ES['ra'], ES['dec'] = _ign(ES.x, ES.y, ra_c, dec_c)
    # Euclid single-detection sources that >= 3 exposures cover: likely cosmic rays (excluded from seeding / tracklets)
    one = ES.n_det == 1
    ES['n_cover'] = -1
    ES.loc[one, 'n_cover'] = ea.coverage_count(ES.ra[one].to_numpy(), ES.dec[one].to_numpy(), pd.DataFrame({'unit': sorted(set(ED.unit))}),
                                               {}, store)
    ES['cls'] = np.where(ES.gaia.astype(str).str.len() > 3, 'gaia', np.where(ES.n_det <= 2, 'single', np.where(ES.spread > ea.EXT_SPREAD, 'ext', 'pt')))
    if blind_gaia:
        truth_e = ES.gaia.astype(str).where(ES.gaia.astype(str).str.len() > 3, '')
        ES['cls'] = np.where(ES.cls == 'gaia', np.where(ES.spread > ea.EXT_SPREAD, 'ext', 'pt'), ES.cls)
    truth_seed = None
    if SEED_TRUTH:
        # 11-19 TEST ONLY (opt-in BP3M_EV2_SEED_TRUTH=1, dry mode): the Gaia stars stay seeded v1 stars, but the store's Gaia identity is
        # stripped from every Euclid source and detection (class by n_det / spread, no Gaia restriction, no forced store match); the seeded
        # source each Gaia star picks is then checked against the store's own Gaia match (truth).
        assert not blind_gaia and not write, 'BP3M_EV2_SEED_TRUTH is a dry-mode test'
        truth_seed = ES.gaia.astype(str).where(ES.gaia.astype(str).str.len() > 3, '')
        ES['gaia'] = ''; ED['gaia'] = ''
        ES['cls'] = np.where(ES.n_det <= 2, 'single', np.where(ES.spread > ea.EXT_SPREAD, 'ext', 'pt'))
    say(f'Euclid: {len(ED)} detections in {len(eu_names)} quadrants -> {len(ES)} sources (n=1 {int((ES.n_det == 1).sum())}, n=2 '
        f'{int((ES.n_det == 2).sum())}, n>=3 {int((ES.n_det >= 3).sum())}; likely-CR singles {int((ES.n_cover >= 3).sum())})')
    tele_E = store.tele_xyz(int(ED.unit.iloc[0])); tE_src = Time(ES.mjd.to_numpy(), format='mjd').jyear
    # v1 star class / magnitude
    m1f = m1[~m1.is_gaia]
    k = [f'{L1}_expnum', f'{L1}_ext', f'{L1}_src_index']
    sp = m1f.drop_duplicates(k)
    sp = sp.merge(ED[['unit', 'qdet', 'src_index', 'spread', 'mag']], left_on=k, right_on=['unit', 'qdet', 'src_index'], how='left')
    scls = sp.groupby('star_id').agg(spread=('spread', 'median'), vmag=('mag', 'median'), n_eu_v1=('spread', 'size'))
    sa['cls'] = np.where(sid > 0, 'gaia', np.where(sa.Gaia_id.map(scls.spread) > ea.EXT_SPREAD, 'ext', 'pt'))
    sa['vmag'] = np.where(sid > 0, sa.gmag, sa.Gaia_id.map(scls.vmag))
    sa['mbin'] = pd.cut(sa.vmag.fillna(30), MAG_BINS, labels=False)
    # ---------- 2a. seeded HST re-match
    # HST detection sky positions through the FINAL frames + within-epoch confirmation (a detection seen in ONE image although >= 2 of
    # its epoch's images cover it = likely cosmic ray: never a seed match, not counted in the densities)
    HD = _hst_confirm(HD, frames, ra_c, dec_c)
    S1['hst_detections'] = int(len(HD)); S1['hst_likely_cr'] = int(HD.cr.sum())
    elig = ~HD.cr.to_numpy()
    det_x = HD.X.to_numpy(); det_y = HD.Y.to_numpy()
    Cd = np.zeros((len(HD), 2, 2)); Cd[:, 0, 0] = HD.sx ** 2; Cd[:, 1, 1] = HD.sy ** 2; Cd[:, 0, 1] = Cd[:, 1, 0] = HD.rxy * HD.sx * HD.sy
    pairs, gates = [], []
    star_ra, star_de = sa.ra.to_numpy(), sa.dec.to_numpy()
    for nm, g in HD[elig].groupby('image'):
        fr = frames[nm]; idx = g.det.to_numpy()
        rr, dd = fr.to_sky(np.array([g.X.min(), g.X.max(), g.X.min(), g.X.max()]), np.array([g.Y.min(), g.Y.max(), g.Y.max(), g.Y.min()]))
        pad = 3.0 / 3600.0; cosd = np.cos(np.radians(dec_c))
        near = np.where((star_ra > rr.min() - pad / cosd) & (star_ra < rr.max() + pad / cosd) & (star_de > dd.min() - pad) & (star_de < dd.max() + pad))[0]
        if not len(near):
            continue
        pra, pde, Cp = predict(sa.iloc[near], C5[near], Time(mjd_img[nm], format='mjd').jyear, tele_img[nm])
        if SEED_MAXERR_MAS is not None:     # (ev8) not seeded at this epoch when the predicted 1-sigma error exceeds the radius on either axis
            _keep = np.sqrt(np.maximum(Cp[:, 0, 0], Cp[:, 1, 1])) <= SEED_MAXERR_MAS
            _sme = S1.setdefault('seed_maxerr', dict(radius_mas=SEED_MAXERR_MAS, hst_star_images_excluded=0, hst_stars_excluded=set(), euclid_stars_excluded=0))
            _sme['hst_star_images_excluded'] += int((~_keep).sum()); _sme['hst_stars_excluded'] |= set(near[~_keep].tolist())
            near, pra, pde, Cp = near[_keep], pra[_keep], pde[_keep], Cp[_keep]
            if not len(near):
                continue
        X, Y, Cx = fr.to_px(pra, pde, Cp)
        Cx = Cx + (fr.var_frame(X, Y) + np.median(g.sx) ** 2)[:, None, None] * np.eye(2)[None]
        inimg = (X > g.X.min()) & (X < g.X.max()) & (Y > g.Y.min()) & (Y < g.Y.max())
        area = np.pi * CHI2_GATE * np.sqrt(np.clip(Cx[:, 0, 0] * Cx[:, 1, 1] - Cx[:, 0, 1] ** 2, 0, None))
        gates.append(pd.DataFrame({'star': near[inimg], 'image': nm, 'area_px2': area[inimg]}))
        rad = np.sqrt(CHI2_GATE * np.maximum(Cx[:, 0, 0], Cx[:, 1, 1])) + 0.5
        tr = cKDTree(np.c_[g.X, g.Y])
        hits = tr.query_ball_point(np.c_[X, Y], r=np.minimum(rad, 50.0))
        si = np.repeat(np.arange(len(near)), [len(h) for h in hits]); hj = np.concatenate([np.asarray(h, int) for h in hits]) if len(si) else np.zeros(0, int)
        if not len(si):
            continue
        dj = idx[hj]
        c2, _ = _chi2_2(det_x[dj] - X[si], det_y[dj] - Y[si], Cx[si] - (np.median(g.sx) ** 2) * np.eye(2)[None] + Cd[dj])
        ok = c2 <= CHI2_GATE
        pairs.append(pd.DataFrame({'star': near[si[ok]], 'det': dj[ok], 'chi2': c2[ok], 'image': nm}))
    P = pd.concat(pairs, ignore_index=True); G = pd.concat(gates, ignore_index=True)
    if SEED_MAXERR_MAS is not None and 'seed_maxerr' in S1:
        S1['seed_maxerr']['hst_stars_excluded'] = len(S1['seed_maxerr']['hst_stars_excluded'])
        say(f"seed max-error {SEED_MAXERR_MAS:.0f} mas: {S1['seed_maxerr']['hst_star_images_excluded']} star-images ({S1['seed_maxerr']['hst_stars_excluded']} stars) not seeded in HST")
    if not blind_gaia:          # a detection in matched_gaia.csv may only go to ITS Gaia star (the standard loader keeps that pair)
        hg = np.array([v1_gaia_h.get((a, int(b)), '') for a, b in zip(HD.image.to_numpy()[P.det], HD.hst_index.to_numpy()[P.det])])
        P = P[(hg == '') | (hg == sid[P.star].astype(str))]
    P['si'] = P.star.astype(str) + '|' + P.image
    P = P.sort_values('chi2', kind='stable').drop_duplicates('det').drop_duplicates('si')
    # chance accepts: p_gate = (density of eligible detections not assigned) x gate area; per (class, mag) bin the gates are opened in
    # order of p while sum(p) <= CHANCE_FRAC x accepts (gates with larger p stay closed: those stars get no detection in that image here)
    nel = HD[elig].groupby('image').size()
    area_img = HD[elig].groupby('image').apply(lambda g: (g.X.max() - g.X.min()) * (g.Y.max() - g.Y.min()))
    nass = P.groupby('image').size().reindex(nel.index, fill_value=0)
    rho_img = ((nel - nass).clip(lower=0) / area_img).to_dict()
    G['p'] = G.area_px2 * G.image.map(rho_img).to_numpy()
    G['si'] = G.star.astype(str) + '|' + G.image
    G['acc'] = G.si.isin(set(P.si))
    P, G, rows_h = _open_gates(P, G, sa, 'hst_seeded')
    if os.environ.get('BP3M_EV2_FARLINK_DIAG') == '1':     # 11-19 ev8 diagnostic only (opt-in): accepted seeded HST pairs whose detection lies
        _far = []                                            # > 0.5" from the v1 star's predicted position at that epoch
        for _nm, _g in P.groupby('image'):
            _st = _g.star.to_numpy(int); _dt = _g.det.to_numpy(int)
            _pra, _pde, _ = predict(sa.iloc[_st], C5[_st], Time(mjd_img[_nm], format='mjd').jyear, tele_img[_nm])
            _ra, _de = frames[_nm].to_sky(det_x[_dt], det_y[_dt])
            _sep = np.hypot((np.asarray(_ra) - _pra) * np.cos(np.radians(_pde)), np.asarray(_de) - _pde) * 3600.0
            _far.append(pd.DataFrame({'star': _st, 'image': _nm, 'sep_as': _sep}))
        _far = pd.concat(_far) if _far else pd.DataFrame(columns=['star', 'image', 'sep_as'])
        S1['farlink_diag'] = dict(pairs=int(len(_far)), pairs_gt_0p5as=int((_far.sep_as > 0.5).sum()), stars_gt_0p5as=int(_far[_far.sep_as > 0.5].star.nunique()),
                                  pairs_gt_1as=int((_far.sep_as > 1.0).sum()), stars_gt_1as=int(_far[_far.sep_as > 1.0].star.nunique()))
        say(f"far-link diagnostic (seeded HST): {S1['farlink_diag']}")
    chance_rows = rows_h
    say(f'seeded HST: {len(P)} detections assigned to {P.star.nunique()} v1 stars ({int(G.open.sum())} of {len(G)} gates open; '
        f'expected chance accepts {G.p[G.open].sum():.1f})')
    # ---------- 2b. seeded Euclid: merged-source gate (n>=3 sources), then the source's per-exposure detections
    src_x, src_y = ES.x.to_numpy(), ES.y.to_numpy()
    seed_src = ES.index[(ES.cls != 'single')]
    if SEED_NDET2:      # 11-19 (src_1119_ev6, approved option B, opt-in BP3M_EV2_SEED_NDET2=1): n_det == 2 sources join the seeded step of the
        # v1 stars (only these seeds; tracklets / unseeded linking unchanged); the chance accounting is the same code (the source density
        # rho_src counts them because they are candidates now)
        seed_src = ES.index[(ES.cls != 'single') | (ES.n_det == 2)]
        S1['seed_ndet2'] = dict(n_ndet2_sources=int((ES.n_det == 2).sum()), n_seed_sources=int(len(seed_src)))
    trE = cKDTree(np.c_[src_x[seed_src], src_y[seed_src]])
    tE = float(np.median(tE_src))
    pra, pde, Cp = predict(sa, C5, tE, tele_E)
    px, py = _gn(pra, pde, ra_c, dec_c)
    rad = np.sqrt(CHI2_GATE * np.maximum(Cp[:, 0, 0], Cp[:, 1, 1]) + 9 * EU_FLOOR_MAS ** 2) + 5.0
    if SEED_MAXERR_MAS is not None:         # (ev8) not seeded at the Euclid epoch when the predicted 1-sigma error exceeds the radius
        _bad_e = np.sqrt(np.maximum(Cp[:, 0, 0], Cp[:, 1, 1])) > SEED_MAXERR_MAS
        px = np.where(_bad_e, 1e15, px); py = np.where(_bad_e, 1e15, py)     # far outside the field: no hit, no gate (outside the hull)
        _sme = S1.setdefault('seed_maxerr', dict(radius_mas=SEED_MAXERR_MAS, hst_star_images_excluded=0, hst_stars_excluded=set(), euclid_stars_excluded=0))
        _sme['euclid_stars_excluded'] = int(_bad_e.sum())
        say(f'seed max-error {SEED_MAXERR_MAS:.0f} mas: {int(_bad_e.sum())} v1 stars not seeded at the Euclid epoch')
    hits = trE.query_ball_point(np.c_[px, py], r=np.minimum(rad, 2000.0))
    si = np.repeat(np.arange(len(sa)), [len(h) for h in hits]); sj = seed_src.to_numpy()[np.concatenate([np.asarray(h, int) for h in hits])] if len(si) else np.zeros(0, int)
    Ct = Cp[si] + (ES.sig.to_numpy()[sj] ** 2)[:, None, None] * np.eye(2)[None]
    c2, _ = _chi2_2(src_x[sj] - px[si], src_y[sj] - py[si], Ct)
    ok = c2 <= CHI2_GATE
    PE = pd.DataFrame({'star': si[ok], 'det': sj[ok], 'chi2': c2[ok]})
    if not blind_gaia:          # a Euclid Gaia calibrator source may only go to ITS Gaia star
        eg = ES.gaia.astype(str).to_numpy()[PE.det]
        PE = PE[(np.char.str_len(eg.astype(str)) <= 3) | (eg == sid[PE.star].astype(str))]
    PE = PE.sort_values('chi2', kind='stable').drop_duplicates('det').drop_duplicates('star')
    from scipy.spatial import ConvexHull
    A_eu = ConvexHull(np.c_[src_x, src_y]).volume
    rho_src = max(len(seed_src) - len(PE), 0) / A_eu
    GE = pd.DataFrame({'star': np.arange(len(sa)), 'image': 'euclid',
                       'p': rho_src * np.pi * CHI2_GATE * np.sqrt(np.clip(Cp[:, 0, 0] * Cp[:, 1, 1] - Cp[:, 0, 1] ** 2, 0, None) + EU_FLOOR_MAS ** 4)})
    inside = (px > src_x.min()) & (px < src_x.max()) & (py > src_y.min()) & (py < src_y.max())
    GE = GE[inside]; GE['si'] = GE.star.astype(str) + '|euclid'; GE['acc'] = GE.star.isin(set(PE.star))
    PE['si'] = PE.star.astype(str) + '|euclid'
    PE, GE, rows_e = _open_gates(PE, GE, sa, 'euclid_seeded_source')
    chance_rows += rows_e
    if not blind_gaia:
        # 11-18 (src_1118_ev3, approved): a Gaia star with a store Gaia match uses ONLY that Euclid source (never a different source of
        # the same exposures); the forced pairs replace the seeded ones (the store's own Gaia match = the Euclid calibrator identity)
        _gs = ES[ES.gaia.astype(str).str.len() > 3].sort_values('n_det', ascending=False)
        _gs = _gs[~_gs.gaia.astype(str).duplicated()]
        _star_of = {str(int(g)): i for i, g in enumerate(sid) if g > 0}
        _F = pd.DataFrame([(_star_of[str(g)], int(s_)) for s_, g in zip(_gs.index, _gs.gaia.astype(str)) if str(g) in _star_of],
                          columns=['star', 'det'])
        _old = dict(zip(PE.star, PE.det))
        _nchg = int(sum(1 for a, b in zip(_F.star, _F.det) if a in _old and _old[a] != b)); _nadd = int(sum(1 for a in _F.star if a not in _old))
        PE = pd.concat([PE[~PE.star.isin(_F.star) & ~PE.det.isin(_F.det)],
                        _F.assign(chi2=np.nan, si=_F.star.astype(str) + '|euclid')], ignore_index=True)
        S1['gaia_store_match_forced'] = dict(n_gaia_with_store_match=int(len(_F)), n_seeded_source_replaced=_nchg, n_added=_nadd)
        say(f'Gaia stars bound to their store Gaia match: {len(_F)} ({_nchg} replaced a different seeded source, {_nadd} added)')
    # 11-18 (user), opt-in BP3M_EUCLID_MAGGATE=1: photometric-consistency GATE on every seeded (HST detection, Euclid source) pair of a star
    # (bp3m.pipeline.euclid_maggate; never in the likelihood).  A star whose pairs fail in >= half of its HST images loses the Euclid source;
    # otherwise the failing HST detections are dropped.  Gaia-class sources are never rejected.  Off: nothing changes.
    MG = None
    if _mg.enabled():
        P, PE, MG = _v2_maggate(P, PE, HD, ES, sa, store, eu_names, say)
        S1['maggate'] = MG['summary']
    if SEED_TRUTH:
        _gs = sid > 0
        _pe = PE[_gs[PE.star.to_numpy(int)]]
        _lab = truth_seed.reindex(_pe.det.to_numpy()).fillna('').to_numpy().astype(str)
        _nd = ES.n_det.reindex(_pe.det.to_numpy()).to_numpy()
        _ok = _lab == sid[_pe.star.to_numpy(int)].astype(str); _wrong = (_lab != '') & ~_ok; _none = _lab == ''
        _has_truth = set(truth_seed[truth_seed != ''].astype(str))
        _gids = set(sid[_gs].astype(str)); _with_src = set(sid[_pe.star.to_numpy(int)].astype(str))
        _rows = {}
        for _lbl, _m in (('n_det==2', _nd == 2), ('n_det>=3', _nd >= 3), ('n_det<=1', _nd <= 1)):
            _rows[_lbl] = dict(chosen=int(_m.sum()), correct=int((_ok & _m).sum()), wrong=int((_wrong & _m).sum()), none_unlabelled=int((_none & _m).sum()))
        _rows['gaia_stars_seeded'] = int(_gs.sum()); _rows['gaia_stars_with_store_truth'] = int(len(_gids & _has_truth))
        _rows['truth_but_no_source_chosen'] = int(len((_gids & _has_truth) - _with_src))
        # 11-19 split (test only): unlabelled picks by whether the star has store truth (with truth = wrong by definition), and the reasons
        # for truth-but-no-source: MAXERR exclusion at the Euclid epoch / truth source not a seed candidate (n_det <= 1, or == 2 without
        # NDET2) / the star's gate closed / other (gate open but the truth source not accepted: chi2, uniqueness, magnitude gate)
        _st_ids = sid[_pe.star.to_numpy(int)].astype(str); _ht = np.isin(_st_ids, list(_has_truth))
        _rows['unlabelled_pick_star_has_truth (wrong by definition)'] = int((_none & _ht).sum())
        _rows['unlabelled_pick_star_without_truth'] = int((_none & ~_ht).sum())
        _rows['correct_n2_n3'] = int(_ok.sum()); _rows['wrong_labelled_other_gaia'] = int(_wrong.sum())
        _tsrc = {v: k for k, v in truth_seed[truth_seed != ''].astype(str).items()}       # gaia id -> its truth source (last if several)
        _idx = {str(int(g_)): i for i, g_ in enumerate(sid) if g_ > 0}
        _ge_open = dict(zip(GE.star.astype(int), GE.open)) if 'open' in GE else {}
        _reasons = {'maxerr_excluded': 0, 'truth_source_not_seed_candidate': 0, 'gate_closed_or_outside': 0, 'other': 0}
        for _g in sorted((_gids & _has_truth) - _with_src):
            _i = _idx[_g]; _src = _tsrc.get(_g)
            if SEED_MAXERR_MAS is not None and '_bad_e' in dir() and bool(_bad_e[_i]):
                _reasons['maxerr_excluded'] += 1
            elif _src is not None and (int(ES.n_det.get(_src, 0)) <= 1 or (int(ES.n_det.get(_src, 0)) == 2 and not SEED_NDET2)):
                _reasons['truth_source_not_seed_candidate'] += 1
            elif not _ge_open.get(_i, False):
                _reasons['gate_closed_or_outside'] += 1
            else:
                _reasons['other'] += 1
        _rows['truth_but_no_source_reasons'] = _reasons
        S1['seed_truth'] = _rows
        say(f'SEED TRUTH: {_rows}')
    # per-exposure detections of the accepted sources, chi2 in the quadrant's own pseudo-pixel frame; the per-detection errors are scaled by
    # the class's empirical factor alpha (median chi2 / 1.386, >= 1: galaxy centroids and faint detections scatter beyond their PSF errors)
    rowsE = []
    srcstar = dict(zip(PE.det, PE.star))
    EDs = ED[ED.src.isin(srcstar)]
    if not blind_gaia:          # (ev3) a per-exposure detection the store matched to another Gaia star never joins this star
        _gid = sid[EDs.src.map(srcstar).to_numpy(int)]
        _eg = EDs.gaia.astype(str).to_numpy()
        _ok = (np.char.str_len(_eg.astype(str)) <= 3) | (_eg == np.array([str(int(v)) for v in _gid]))
        S1['euclid_dets_other_gaia_excluded'] = int((~_ok).sum()); EDs = EDs[_ok]
    for nm, g in EDs.groupby('image'):
        fr = frames[nm]; stars = g.src.map(srcstar).to_numpy()
        pra, pde, Cp1 = predict(sa.iloc[stars], C5[stars], Time(float(g.mjd.iloc[0]), format='mjd').jyear, store.tele_xyz(int(g.unit.iloc[0])))
        X, Y, Cx = fr.to_px(pra, pde, Cp1)
        Cx = Cx + (fr.var_frame(X, Y) + g.sig.to_numpy() ** 2)[:, None, None] * np.eye(2)[None]
        c2_, _ = _chi2_2(g.X.to_numpy() - X, g.Y.to_numpy() - Y, Cx)
        rowsE.append(pd.DataFrame({'star': stars, 'edet': g.det.to_numpy(), 'chi2': c2_}))
    RE = pd.concat(rowsE, ignore_index=True) if rowsE else pd.DataFrame(columns=['star', 'edet', 'chi2'])
    RE['cls'] = sa.cls.to_numpy()[RE.star.to_numpy(int)] if len(RE) else []
    alpha = {c: float(max(1.0, np.median(g.chi2) / 1.386)) for c, g in RE.groupby('cls')}
    RE['alpha2'] = RE.cls.map(alpha); RE['chi2n'] = RE.chi2 / RE.alpha2
    # user rule 11-18: alpha scales the MATCHING GATE only; the detection covariances of the v2 likelihood are the store's (E1 model), untouched
    # (build_ground_images reads them from EuclidStore.load_detector; nothing here writes an error column)
    n_rej = int((RE.chi2n > CHI2_GATE).sum()); RE = RE[RE.chi2n <= CHI2_GATE]
    S1['euclid_alpha2'] = alpha; S1['euclid_det_rejected'] = n_rej
    S1['seeded_source_sepnorm'] = np.sqrt(PE.chi2.to_numpy()).tolist()
    say(f'seeded Euclid: {len(PE)} sources -> {len(RE)} detections assigned ({n_rej} per-exposure detections failed their chi2; alpha^2 {alpha})')
    S1.update(chance=chance_rows)
    # ---------- 3. unseeded linking of the rest (point-like)
    used_h = set(P.det); used_src = set(PE.det)
    H_c = HD[~HD.det.isin(used_h) & HD.pt].copy()
    if not blind_gaia:          # no double counting: a matched_gaia.csv detection stays with its Gaia star (the standard loader keeps it)
        _ing = np.array([(a, int(b)) in v1_gaia_h for a, b in zip(H_c.image.to_numpy(), H_c.hst_index.to_numpy())], bool)
        S1['n_hst_matched_gaia_excluded_from_linking'] = int(_ing.sum()); H_c = H_c[~_ing].copy()
    E_c = ES[~ES.index.isin(used_src) & (ES.cls == 'pt') & (ES.n_det >= 3)].copy()
    # HST candidates on the sky through the FINAL frames
    xs, ys, sg = np.zeros(len(H_c)), np.zeros(len(H_c)), np.zeros(len(H_c))
    for nm, ix in H_c.groupby('image').groups.items():
        fr = frames[nm]; g = H_c.loc[ix]
        r_, d_ = fr.to_sky(g.X.to_numpy(), g.Y.to_numpy()); x_, y_ = _gn(r_, d_, ra_c, dec_c)
        pos = H_c.index.get_indexer(ix); xs[pos], ys[pos] = x_, y_
        sg[pos] = np.sqrt(0.5 * (g.sx ** 2 + g.sy ** 2) * fr.ps ** 2 + fr.var_frame(g.X.to_numpy(), g.Y.to_numpy()) * fr.ps ** 2 + HST_FLOOR_MAS ** 2)
    H_c['xi'], H_c['eta'], H_c['sig'] = xs, ys, sg
    H_c['tx'] = H_c.image.map(lambda n: tele_img[n][0]); H_c['ty'] = H_c.image.map(lambda n: tele_img[n][1]); H_c['tz'] = H_c.image.map(lambda n: tele_img[n][2])
    links, epsum = link_all(H_c, E_c, fill, tele_E, {n: frames[n] for n in hst_names if n in frames}, ra_c, dec_c, say,
                            maggate=(MG['tracklet_gate'] if MG is not None else None), HD=HD, ES=ES)
    S1.update(epsum)
    # ---------- 4. Euclid singles / doubles as an extra epoch of established stars
    S_rows = pd.DataFrame()
    if singles:
        S_rows, ssum = attach_singles(sa, C5, P, PE, links, HD, ES, ED, frames, tele_E, ra_c, dec_c, epoch_of)
        S1.update(ssum); say(f'singles: { {k: v for k, v in ssum.items() if k != "singles_sepnorm"} }')
    S1['images'] = IMG.reset_index().to_dict('records')
    if blind_gaia:
        return dict(links=links, summary=S1, truth_h=v1_gaia_h, ES=ES, H_c=H_c, truth_e=truth_e, P=P, PE=PE, sid=sid, HDk=HD[['det', 'image', 'hst_index']])
    # ---------- outputs
    out = _assemble(sa, sid, P, PE, RE, links, S_rows, HD, ES, ED, store, L2, epoch_of)
    if MG is not None:
        out['maggate_pairs'] = MG['pairs']
    S1.update(out['summary'])
    S1['v1_dir'] = str(v1_dir)
    if write:
        _write(field_dir, hst_root, out, L2, HD, ED, IMG, S1, store, sa, frames)
    say(f'done: {json.dumps(out["summary"])}')
    return dict(summary=S1, out=out, IMG=IMG, links=links, P=P, PE=PE, RE=RE)


def _hst_confirm(HD, frames, ra_c, dec_c):
    """Sky positions (field tangent plane, mas) of every HST detection through the FINAL frames; within-epoch merge (MERGE_AS) across the
    epoch's images; cr = seen in ONE image although >= 2 of the epoch's images cover the position."""
    from scipy.spatial import cKDTree, ConvexHull, Delaunay
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    xi = np.zeros(len(HD)); eta = np.zeros(len(HD))
    hulls = {}
    for nm, ix in HD.groupby('image').groups.items():
        ix = np.asarray(ix); g = HD.loc[ix]
        r_, d_ = frames[nm].to_sky(g.X.to_numpy(), g.Y.to_numpy()); x_, y_ = _gn(r_, d_, ra_c, dec_c)
        pos = HD.index.get_indexer(ix); xi[pos], eta[pos] = x_, y_
        P = np.c_[x_, y_]; hv = ConvexHull(P); hulls[nm] = Delaunay(P[hv.vertices])
    HD = HD.copy(); HD['xi'], HD['eta'] = xi, eta
    nimg = np.zeros(len(HD), int); ncov = np.zeros(len(HD), int)
    for e, ix in HD.groupby('epoch').groups.items():
        ix = np.asarray(ix); pos = HD.index.get_indexer(ix); g = HD.loc[ix]
        pr = cKDTree(np.c_[g.xi, g.eta]).query_pairs(MERGE_AS * 1000.0, output_type='ndarray')
        n = len(g); A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
        _, lab = connected_components(A, directed=False)
        ni = pd.Series(g.image.to_numpy()).groupby(lab).nunique().reindex(lab).to_numpy()
        nimg[pos] = ni
        cv = np.zeros(n, int)
        for nm in g.image.unique():
            cv += (hulls[nm].find_simplex(np.c_[g.xi, g.eta]) >= 0)
        ncov[pos] = cv
    HD['n_img_epoch'] = nimg; HD['n_cover_epoch'] = ncov
    HD['cr'] = (nimg == 1) & (ncov >= 2)
    return HD


def _open_gates(P, G, sa, step):
    """Per (class, magnitude) bin: open the gates in order of their chance probability p while sum(p) <= CHANCE_FRAC x accepts; drop the
    accepts of closed gates.  Returns (P, G with 'open', report rows)."""
    G = G.assign(cls=sa.cls.to_numpy()[G.star.to_numpy(int)], mbin=sa.mbin.to_numpy()[G.star.to_numpy(int)]).sort_values('p', kind='stable')
    G['open'] = False
    rows = []
    for (c_, b_), g in G.groupby(['cls', 'mbin']):
        cp = g.p.cumsum().to_numpy(); ca = g.acc.cumsum().to_numpy()
        okk = cp <= CHANCE_FRAC * np.maximum(ca, 1e-9)
        n_open = int(np.where(okk)[0].max() + 1) if okk.any() else 0
        if GATE_PMAX is not None:           # (ev8) per-gate cap: gates are sorted by p, so the cap shortens the open prefix
            n_open = min(n_open, int((g.p.to_numpy() < GATE_PMAX).sum()))
        G.loc[g.index[:n_open], 'open'] = True
        rows.append(dict(step=step, cls=c_, mag_bin=f'{MAG_BINS[int(b_)]}-{MAG_BINS[int(b_) + 1]}', n_gates=len(g), n_open=n_open,
                         accepts=int(g.acc.iloc[:n_open].sum()), accepts_all_gates=int(g.acc.sum()),
                         expected_chance=float(g.p.iloc[:n_open].sum()), expected_chance_all_gates=float(g.p.sum()),
                         p_max_open=float(g.p.iloc[n_open - 1]) if n_open else 0.0))
    P = P[P.si.isin(set(G.si[G.open]))]
    return P, G, rows


def _encode(store, ED):
    out = np.empty(len(ED), np.int64)
    for (u, q), ix in ED.groupby(['unit', 'qdet'], sort=False).groups.items():
        ix = np.asarray(ix); out[ix] = store.encode(u, q, ED.src_index.to_numpy()[ix])
    return out


# ── 3. tracklets ────────────────────────────────────────────────────────────────
def _merge_epoch(H_c, frames):
    """Epoch-sources: one epoch's candidate detections merged across its images (MERGE_AS); n_img, n_cover (images of the epoch whose
    detection hull contains it)."""
    from scipy.spatial import cKDTree, ConvexHull, Delaunay
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    out = []
    hulls = {}
    for nm, g in H_c.groupby('image'):
        P = np.c_[g.xi, g.eta]
        if len(P) >= 3:
            hv = ConvexHull(P); hulls[nm] = Delaunay(P[hv.vertices])
    for e, g in H_c.groupby('epoch'):
        g = g.copy()
        pr = cKDTree(np.c_[g.xi, g.eta]).query_pairs(MERGE_AS * 1000.0, output_type='ndarray')
        n = len(g); A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
        _, lab = connected_components(A, directed=False); g['es_id'] = [f'{e}:{v}' for v in lab]
        out.append(g)
    H = pd.concat(out)
    agg = H.groupby('es_id').agg(xi=('xi', 'mean'), eta=('eta', 'mean'), epoch=('epoch', 'first'), mjd=('mjd', 'mean'), n_img=('image', 'nunique'),
                                 n=('xi', 'size'), sig=('sig', 'median')).reset_index()
    cov = np.zeros(len(agg), int)
    for e, ix in agg.groupby('epoch').groups.items():
        for nm in H[H.epoch == e].image.unique():
            if nm in hulls:
                cov[np.asarray(ix)] += (hulls[nm].find_simplex(agg.loc[ix, ['xi', 'eta']].to_numpy()) >= 0)
    agg['n_cover'] = cov
    agg['confirmed'] = agg.n_img >= 2
    agg['cr'] = (agg.n_img == 1) & (agg.n_cover >= 2)
    return H, agg


def _v2_maggate(P, PE, HD, ES, sa, store, eu_names, say):
    """Photometric gate on the seeded pairs (see euclid_maggate).  Returns (P, PE, info) with the rejected pairs removed; info carries
    the pair table (audit), per-image counts, and a tracklet gate function for the Euclid-anchored tracklets."""
    from bp3m.pipeline import euclid_maggate as mg
    src_of = dict(zip(PE.star, PE.det))
    Pp = P[P.star.isin(src_of)].copy()
    Pp['src'] = Pp.star.map(src_of)
    H = HD.set_index('det')
    Pp['hmag'] = H.mag_ab.reindex(Pp.det).to_numpy(); Pp['filt'] = H.filt.reindex(Pp.det).to_numpy(); Pp['star_h'] = H.hstar.reindex(Pp.det).to_numpy()
    Pp['hpt'] = H.pt.reindex(Pp.det).to_numpy()
    E = ES.reindex(Pp.src)
    Pp['vis'] = E.mag.to_numpy(); Pp['col_n'] = E.cnisp.to_numpy(); ndet = E.n_det.to_numpy(); ecls = E.cls.to_numpy()
    if SEED_NDET2:      # (ev6) a seeded n = 2 source is gated in its morphological class (spread), as the n >= 3 sources
        from bp3m.pipeline import euclid_anchor as ea
        ecls = np.where((ecls == 'single') & (ndet == 2), np.where(E.spread.to_numpy() > ea.EXT_SPREAD, 'ext', 'pt'), ecls)
    sid = sa.Gaia_id.to_numpy(np.int64)
    Pp['cls'] = np.where(sid[Pp.star] > 0, 'gaia', np.where(ecls == 'ext', 'ext', 'pt'))
    Pp['n3'] = (ndet >= 3) | (Pp.cls == 'gaia')
    Pp['star'] = Pp.star.astype(int)
    Pp['ref'] = (Pp.cls == 'gaia') | ((Pp.cls == 'pt') & Pp.n3 & Pp.hpt.astype(bool))
    # HST colour: the star's own median AB in the image's partner filter (most common other filter among the image's stars)
    per = Pp.groupby(['star', 'filt']).hmag.median().rename('m').reset_index()
    X = Pp[['image', 'star', 'filt']].merge(per.rename(columns={'filt': 'f2'}), on='star'); X = X[X.f2 != X.filt]
    Pp['col_h'] = np.nan
    if len(X):
        part = X.groupby(['image', 'f2']).size().rename('n').reset_index().sort_values('n', ascending=False).drop_duplicates('image')
        X = X.merge(part[['image', 'f2']], on=['image', 'f2']).drop_duplicates(['image', 'star'])
        Pp = Pp.merge(X[['image', 'star', 'm']], on=['image', 'star'], how='left'); Pp['col_h'] = Pp.m - Pp.hmag; Pp = Pp.drop(columns='m')
    Pp['image'] = Pp.image.astype(str); Pp = Pp.rename(columns={'star_h': 'star_flag'})
    Pp['star_'] = Pp.star_flag.astype(bool)
    lim = mg.vis_limit(ES.mag[ES.n_det >= 1].to_numpy())
    D, F, S = mg.assess(Pp.rename(columns={'star': 'v1star', 'star_': 'star'}), lim)
    D = D.rename(columns={'star': 'hst_star_flag', 'v1star': 'star'})
    D.loc[D.cls == 'gaia', 'rejected_by_mag'] = False
    frac = D.groupby('star').rejected_by_mag.mean()
    drop_src_stars = set(frac.index[frac >= 0.5])
    drop_det = set(D.det[D.rejected_by_mag & ~D.star.isin(drop_src_stars)])
    P2 = P[~P.det.isin(drop_det)]; PE2 = PE[~PE.star.isin(drop_src_stars)]
    per_img = D.groupby('image').agg(n_pairs=('rejected_by_mag', 'size'), n_rejected=('rejected_by_mag', 'sum')).reset_index()
    summ = dict(vis_lim=lim, n_pairs=int(len(D)), n_pairs_rejected=int(D.rejected_by_mag.sum()), n_euclid_sources_dropped=len(drop_src_stars),
                n_hst_dets_dropped=len(drop_det), per_image=per_img.to_dict('records'),
                colour_gain=F[F.group != 'none'].groupby('group')[['rsd_before', 'rsd_after']].median().to_dict())
    say(f'magnitude gate: {summ["n_pairs_rejected"]} of {summ["n_pairs"]} seeded HST x Euclid pairs fail -> {len(drop_src_stars)} Euclid '
        f'sources and {len(drop_det)} HST detections dropped (VIS limit {lim:.2f})')
    # tracklet gate: per image ZP (no-colour group) + sigma / centre of (filter, class, mag bin) -> median residual of the tracklet's HST
    # detections vs the Euclid source's VIS
    zp = F[F.group == 'none'].set_index('image').zp.to_dict()
    S1t = S[S.level == 1].set_index(['filt', 'cls_g', 'mbin'])
    def tracklet_gate(c, Hg, ESo):
        if c.get('src', -1) < 0:
            return False
        vis = float(ES.mag.get(c['src'], np.nan)); cls_g = 'ext' if ES.cls.get(c['src'], 'pt') == 'ext' else 'pt'
        res, gates = [], []
        for es in c['es']:
            for r in Hg[es].itertuples():
                h = H.loc[r.det] if r.det in H.index else None
                if h is None or not np.isfinite(h.mag_ab) or r.image not in zp:
                    continue
                pv = h.mag_ab + zp[r.image]
                if pv > lim - mg.EDD_MARGIN:
                    continue
                b = int(pd.cut([h.mag_ab], mg.MBINS, labels=False)[0])
                k = (h.filt, cls_g, b)
                if k not in S1t.index:
                    continue
                res.append(vis - pv - S1t.loc[k, 'cen']); gates.append(max((mg.K_EXT if cls_g == 'ext' else mg.K_PT) * S1t.loc[k, 'sig'],
                                                                             mg.FLOOR_EXT if cls_g == 'ext' else mg.FLOOR_PT))
        return bool(len(res) and abs(np.median(res)) > np.median(gates))
    return P2, PE2, dict(summary=summ, pairs=D, fits=F, sigma=S, tracklet_gate=tracklet_gate)


def link_all(H_c, E_c, fill, tele_E, frames, ra_c, dec_c, say, maggate=None, HD=None, ES=None):
    """Euclid-anchored tracklets, HST-only >= 3-epoch tracklets, HST-only 2-epoch confirmed pairs.  Returns (links list, summary)."""
    from astropy.time import Time
    from scipy.spatial import cKDTree, ConvexHull
    from scipy.stats import chi2 as _chi2
    H, ESo = _merge_epoch(H_c, frames)
    ESo = ESo[~ESo.cr].reset_index(drop=True)
    H = H[H.es_id.isin(ESo.es_id)]
    summ = dict(n_hst_candidate_dets=int(len(H_c)), n_epoch_sources=int(len(ESo)), n_hst_cr_dropped=int(len(H_c) - len(H)),
                n_euclid_candidates=int(len(E_c)))
    Hg = {k: g for k, g in H.groupby('es_id')}
    ep_t = {e: Time(float(m), format='mjd').jyear for e, m in ESo.groupby('epoch').mjd.mean().items()}
    area = {}
    for e in ep_t:
        g = ESo[ESo.epoch == e]
        area[e] = ConvexHull(np.c_[g.xi, g.eta]).volume if len(g) >= 3 else 1e12
    rho = {e: (ESo.epoch == e).sum() / area[e] for e in ep_t}
    rho_conf = {e: ((ESo.epoch == e) & ESo.confirmed).sum() / area[e] for e in ep_t}
    trees = {e: (cKDTree(np.c_[g.xi, g.eta]), g.index.to_numpy()) for e, g in ESo.groupby('epoch')}
    X = ESo.xi.to_numpy(); Y = ESo.eta.to_numpy(); EP = ESo.epoch.to_numpy(); SG = np.hypot(ESo.sig.to_numpy(), HST_FLOOR_MAS)

    def fit_set(chosen, e_src=None):
        hd = pd.concat([Hg[ESo.es_id.iat[c]] for c in chosen])
        t = Time(hd.mjd.to_numpy(), format='mjd').jyear; x = hd.xi.to_numpy(); y = hd.eta.to_numpy(); s = hd.sig.to_numpy()
        ra_s, de_s = _ign([np.mean(x)], [np.mean(y)], ra_c, dec_c); ar, dr = np.radians(ra_s[0]), np.radians(de_s[0])
        Px = hd.tx * np.sin(ar) - hd.ty * np.cos(ar); Py = hd.tx * np.cos(ar) * np.sin(dr) + hd.ty * np.sin(ar) * np.sin(dr) - hd.tz * np.cos(dr)
        Px, Py = Px.to_numpy(), Py.to_numpy()
        t0 = float(np.mean(t))
        if e_src is not None:
            te, xe, ye, se = e_src
            Pe = _pf([ra_s[0]], [de_s[0]], tele_E)
            t = np.r_[t, te]; x = np.r_[x, xe]; y = np.r_[y, ye]; s = np.r_[s, se]; Px = np.r_[Px, Pe[0]]; Py = np.r_[Py, Pe[1]]; t0 = te
        return fit_motion(t, x, y, s, s, Px, Py, t0), t0

    links = []
    # (a) Euclid-anchored
    lam_k = {k: 0.0 for k in K_GRID}; cands = []
    n_single_ep = 0
    tEs = Time(E_c.mjd.to_numpy(), format='mjd').jyear
    # 11-18 (src_1118_ev3, approved): vectorised pre-filter -- a source with HST epoch-sources within R = PM_MAX |dt| + 3 sigma (around the
    # fill-propagated position) in fewer than 2 epochs is exactly what the loop below skips; counted the same way (n_single_ep).
    # BP3M_EV2_NO_PREFILTER=1 runs the full loop (for the equality check).
    _keep = np.ones(len(E_c), bool)
    if os.environ.get('BP3M_EV2_NO_PREFILTER', '') != '1' and len(E_c):
        _nhit = np.zeros(len(E_c), int)
        _ex, _ey, _es = E_c.x.to_numpy(), E_c.y.to_numpy(), E_c.sig.to_numpy()
        for e, (tr, ix) in trees.items():
            _dt = ep_t[e] - tEs
            _R = PM_MAX * np.abs(_dt) + 3 * np.hypot(_es, HST_FLOOR_MAS)
            _cnt = tr.query_ball_point(np.c_[_ex + fill['pmra'] * _dt, _ey + fill['pmdec'] * _dt], _R, return_length=True)
            _nhit += (np.asarray(_cnt) > 0)
        _keep = _nhit >= 2
        n_single_ep += int((_nhit == 1).sum())
        summ['euclid_candidates_prefiltered_out'] = int((~_keep).sum())
    for i in np.where(_keep)[0]:
        s = E_c.iloc[i]; tEi = tEs[i]
        cand = {}
        for e, (tr, ix) in trees.items():
            dt = ep_t[e] - tEi; cx, cy = s.x + fill['pmra'] * dt, s.y + fill['pmdec'] * dt
            R = PM_MAX * abs(dt) + 3 * np.hypot(s.sig, HST_FLOOR_MAS)
            h = tr.query_ball_point([cx, cy], R)
            if h:
                h = ix[np.asarray(h)]; o = np.argsort(np.hypot(X[h] - cx, Y[h] - cy))[:12]; cand[e] = h[o]
        if len(cand) < 2:
            n_single_ep += int(len(cand) == 1); continue
        best = None
        for e_d, cd in cand.items():
            dt_d = ep_t[e_d] - tEi
            for a in cd:
                mu = np.array([X[a] - s.x, Y[a] - s.y]) / dt_d; s_mu = np.hypot(s.sig, SG[a]) / abs(dt_d)
                chosen, kmax = [a], 0.0
                for e_j, cj in cand.items():
                    if e_j == e_d:
                        continue
                    dt_j = ep_t[e_j] - tEi
                    sp = np.sqrt(s.sig ** 2 + (s_mu * abs(dt_j)) ** 2 + SG[cj] ** 2 + (1.5 * PLX_PRIOR_MAS) ** 2)
                    dist = np.hypot(X[cj] - (s.x + mu[0] * dt_j), Y[cj] - (s.y + mu[1] * dt_j)) / sp
                    j = int(np.argmin(dist))
                    if dist[j] <= K_GRID[0]:
                        chosen.append(cj[j]); kmax = max(kmax, float(dist[j]))
                if len(set(EP[chosen])) < 2:
                    continue
                (f, t0) = fit_set(chosen, (tEi, s.x, s.y, s.sig))
                if f is None or f[3] <= 0 or f[2] > _chi2.ppf(0.999, f[3]):
                    continue
                c = dict(kind='euclid', src=int(E_c.index[i]), es=tuple(ESo.es_id.iat[c_] for c_ in chosen), n_ep=len(set(EP[chosen])) + 1,
                         chi2=f[2], dof=f[3], kmax=kmax, pmra=float(f[0][2]), pmdec=float(f[0][3]), plx=float(f[0][4]),
                         spmra=float(np.sqrt(f[1][2, 2])), spmdec=float(np.sqrt(f[1][3, 3])))
                if best is None or (c['n_ep'], -c['chi2'] / c['dof']) > (best['n_ep'], -best['chi2'] / best['dof']):
                    best = c
        for k in K_GRID:
            lam = 0.0
            for e_d, cd in cand.items():
                dt_d = ep_t[e_d] - tEi; q = 1.0
                for e_j in cand:
                    if e_j == e_d:
                        continue
                    sp = np.sqrt(s.sig ** 2 + (np.hypot(s.sig, HST_FLOOR_MAS) / abs(dt_d) * abs(ep_t[e_j] - tEi)) ** 2 + HST_FLOOR_MAS ** 2 + 2.25)
                    q *= 1 - min(1.0, rho[e_j] * np.pi * (k * sp) ** 2)
                lam += len(cd) * (1 - q)
            lam_k[k] += lam
            if best is not None:
                best.setdefault('lam', {})[k] = lam
        if best is not None:
            cands.append(best)
    k_eu = next((k for k in K_GRID if lam_k[k] <= BUDGET['euclid']), K_GRID[-1])
    summ.update(euclid_k=k_eu, euclid_expected_false=float(lam_k[k_eu]), euclid_single_hst_epoch=n_single_ep)
    acc = [c for c in cands if c['kmax'] <= k_eu]
    if maggate is not None:                     # BP3M_EUCLID_MAGGATE=1: the Euclid source vs the tracklet's HST detections (gate only)
        n0 = len(acc); acc = [c for c in acc if not maggate(c, Hg, ESo)]
        summ['euclid_tracklets_rejected_by_mag'] = n0 - len(acc)
    # (b) HST-only >= 3 epochs: defining pair (a in epoch A, b in epoch B), predict the others (pairs counted per epoch pair for lambda)
    lam3 = {k: 0.0 for k in K_GRID}; c3 = []
    eps = sorted(ep_t); npair = {}; pm_pairs = {}; q_ab = {}
    sg_med = float(np.median(SG)) if len(SG) else HST_FLOOR_MAS
    for A_ in eps:
        ia = np.where(EP == A_)[0]
        if not len(ia):
            continue
        for B_ in eps:
            if B_ <= A_:
                continue
            dt = ep_t[B_] - ep_t[A_]
            others = [e for e in eps if e not in (A_, B_)]
            if not others:
                continue
            cen = np.c_[X[ia] + fill['pmra'] * dt, Y[ia] + fill['pmdec'] * dt]
            hbs = trees[B_][0].query_ball_point(cen, PM_MAX * abs(dt) + 3 * sg_med)
            npair[(A_, B_)] = int(sum(len(h) for h in hbs)); pmo = []
            for a, hb in zip(ia, hbs):
                for bb in hb:
                    b = trees[B_][1][bb]
                    mu = np.array([X[b] - X[a], Y[b] - Y[a]]) / dt; s_mu = np.hypot(SG[a], SG[b]) / abs(dt)
                    pm_off = float(np.hypot(mu[0] - fill['pmra'], mu[1] - fill['pmdec'])); pmo.append(pm_off)
                    chosen, kmax = [a, b], 0.0
                    for e_j in others:
                        dtj = ep_t[e_j] - ep_t[A_]; px_, py_ = X[a] + mu[0] * dtj, Y[a] + mu[1] * dtj
                        sp = np.sqrt(SG[a] ** 2 + (s_mu * abs(dtj)) ** 2 + HST_FLOOR_MAS ** 2 + 2.25)
                        hj = trees[e_j][0].query_ball_point([px_, py_], K_GRID[0] * sp)
                        if hj:
                            hj = trees[e_j][1][np.asarray(hj, int)]
                            dd = np.hypot(X[hj] - px_, Y[hj] - py_) / sp; j = int(np.argmin(dd)); chosen.append(hj[j]); kmax = max(kmax, float(dd[j]))
                    if len(chosen) < 3:
                        continue
                    f, t0 = fit_set(chosen)
                    if f is None or f[3] <= 0 or f[2] > _chi2.ppf(0.999, f[3]):
                        continue
                    c3.append(dict(kind='hst3', src=-1, pair=(A_, B_), es=tuple(ESo.es_id.iat[c_] for c_ in chosen), n_ep=len(set(EP[chosen])), chi2=f[2], dof=f[3],
                                   kmax=kmax, pm_off=pm_off, pmra=float(f[0][2]), pmdec=float(f[0][3]), plx=float(f[0][4]), spmra=float(np.sqrt(f[1][2, 2])),
                                   spmdec=float(np.sqrt(f[1][3, 3])), lam={}))
            # expected chance >= 3-epoch links from this epoch pair: n_pairs x P(a chance epoch-source in some other epoch's k-ellipse)
            pm_pairs[(A_, B_)] = np.asarray(pmo)
            for k in K_GRID:
                q = 1.0
                for e_j in others:
                    s_mu = np.sqrt(2) * sg_med / abs(dt)
                    sp = np.sqrt(sg_med ** 2 + (s_mu * abs(ep_t[e_j] - ep_t[A_])) ** 2 + HST_FLOOR_MAS ** 2 + 2.25)
                    q *= 1 - min(1.0, rho[e_j] * np.pi * (k * sp) ** 2)
                q_ab[(A_, B_, k)] = 1 - q
                lam3[k] += npair[(A_, B_)] * (1 - q)
    # density-limited PM range for the HST-only >= 3-epoch family, per defining epoch pair (as for the 2-epoch family): the budget is
    # split equally over the epoch pairs; each pair gets the largest |PM - fill| limit (then the largest k) with lambda_AB <= its share;
    # a pair with no admissible (PM limit, k) contributes nothing.  sum lambda <= BUDGET['hst3'] by construction.
    PM_LIMS = (100.0, 70.0, 50.0, 30.0, 20.0, 15.0, 10.0, 7.0, 5.0, 3.0)
    share3 = BUDGET['hst3'] / max(len(pm_pairs), 1)
    reach3, sel_pair = [], {}
    for (A_, B_), v in pm_pairs.items():
        sel = None
        for pml in PM_LIMS:
            for k in K_GRID:
                lam = int((v <= pml).sum()) * q_ab[(A_, B_, k)]
                if lam <= share3:
                    sel = (pml, k, lam); break
            if sel:
                break
        if sel:
            sel_pair[(A_, B_)] = sel
        reach3.append(dict(epA=int(A_), epB=int(B_), dt_yr=float(ep_t[B_] - ep_t[A_]), n_pairs=int(len(v)),
                           pm_limit_masyr=float(sel[0]) if sel else 0.0, k=float(sel[1]) if sel else np.nan,
                           expected_false=float(sel[2]) if sel else 0.0))
    l3 = float(sum(v_[2] for v_ in sel_pair.values()))
    summ.update(hst3_reach=reach3, hst3_expected_false=l3, hst3_pairs_on=len(sel_pair), hst3_pairs=len(pm_pairs),
                hst3_pm_limit=float(max([v_[0] for v_ in sel_pair.values()], default=0.0)),
                hst3_k=float(min([v_[1] for v_ in sel_pair.values()], default=np.nan)))
    if not sel_pair:
        summ.update(hst3_note='no epoch pair meets its share of the false-link budget: family off')
    acc += [c for c in c3 if c['pair'] in sel_pair and c['kmax'] <= sel_pair[c['pair']][1] and c['pm_off'] <= sel_pair[c['pair']][0]]
    k3 = summ['hst3_k']
    # uniqueness across (a) + (b): more epochs first, then chi2/dof; each epoch-source / Euclid source once
    acc.sort(key=lambda c: (-c['n_ep'], c['chi2'] / max(c['dof'], 1)))
    used_es, used_src = set(), set()
    for c in acc:
        if (c['src'] >= 0 and c['src'] in used_src) or used_es & set(c['es']):
            continue
        used_es |= set(c['es'])
        if c['src'] >= 0:
            used_src.add(c['src'])
        links.append(c)
    # (c) HST-only 2-epoch pairs: confirmed epoch-sources, mutual-unique, density-limited radius (sum lambda <= budget)
    conf = ESo[ESo.confirmed & ~ESo.es_id.isin(used_es)]
    pairs_ep = [(A_, B_) for A_ in eps for B_ in eps if B_ > A_]
    nA = {e: int((conf.epoch == e).sum()) for e in eps}
    budget_pair = BUDGET['hst2'] / max(len(pairs_ep), 1)
    reach, n2, n2_fail = [], 0, 0
    for A_, B_ in pairs_ep:
        dt = ep_t[B_] - ep_t[A_]
        if nA[A_] == 0 or nA[B_] == 0:
            continue
        R = np.sqrt(budget_pair / (nA[A_] * rho_conf[B_] * np.pi))           # mas, around the fill-propagated position
        reach.append(dict(epA=int(A_), epB=int(B_), dt_yr=float(dt), radius_mas=float(R), pm_range_masyr=float(R / abs(dt)),
                          expected_false=float(nA[A_] * rho_conf[B_] * np.pi * R ** 2)))
        ga = conf[conf.epoch == A_]; gb = conf[conf.epoch == B_]
        tb = cKDTree(np.c_[gb.xi, gb.eta]); ta = cKDTree(np.c_[ga.xi - 0, ga.eta - 0])
        pa = np.c_[ga.xi + fill['pmra'] * dt, ga.eta + fill['pmdec'] * dt]
        hab = tb.query_ball_point(pa, R)
        pb = np.c_[gb.xi - fill['pmra'] * dt, gb.eta - fill['pmdec'] * dt]
        hba = ta.query_ball_point(pb, R)
        for ii, h in enumerate(hab):
            if len(h) != 1:
                n2_fail += int(len(h) > 1); continue
            j = h[0]
            if len(hba[j]) != 1 or hba[j][0] != ii:
                n2_fail += 1; continue
            ea_, eb_ = ga.es_id.iat[ii], gb.es_id.iat[j]
            if ea_ in used_es or eb_ in used_es:
                continue
            f, t0 = fit_set([ESo.index[ESo.es_id == ea_][0], ESo.index[ESo.es_id == eb_][0]])
            used_es |= {ea_, eb_}; n2 += 1
            links.append(dict(kind='hst2', src=-1, es=(ea_, eb_), n_ep=2, chi2=f[2] if f else np.nan, dof=f[3] if f else 0, kmax=np.nan,
                              pmra=float(f[0][2]) if f else np.nan, pmdec=float(f[0][3]) if f else np.nan, plx=float(f[0][4]) if f else np.nan,
                              spmra=float(np.sqrt(f[1][2, 2])) if f else np.nan, spmdec=float(np.sqrt(f[1][3, 3])) if f else np.nan, lam={}))
    single_epoch_conf = int((~conf.es_id.isin(used_es)).sum())
    summ.update(hst2_links=n2, hst2_failed_uniqueness=n2_fail, hst2_reach=reach, hst2_expected_false=float(sum(r['expected_false'] for r in reach)),
                hst_unlinked_confirmed_epoch_sources=single_epoch_conf,
                n_links_euclid=sum(1 for c in links if c['kind'] == 'euclid'), n_links_hst3=sum(1 for c in links if c['kind'] == 'hst3'),
                expected_false_total=float(lam_k[k_eu] + summ['hst3_expected_false'] + sum(r['expected_false'] for r in reach)))
    say(f'tracklets: {summ["n_links_euclid"]} Euclid-anchored (k {k_eu}, E[false] {lam_k[k_eu]:.2f}), {summ["n_links_hst3"]} HST-only >=3 epochs '
        f'({summ["hst3_pairs_on"]}/{summ["hst3_pairs"]} epoch pairs on, max |PM-fill| {summ["hst3_pm_limit"]}, E[false] {summ["hst3_expected_false"]:.2f}), {n2} HST-only 2-epoch (E[false] '
        f'{summ["hst2_expected_false"]:.2f}); {n_single_ep} Euclid candidates with one HST epoch')
    for c in links:
        c['dets'] = [(r.image, int(r.hst_index), int(r.det)) for es in c['es'] for r in Hg[es].itertuples()]
    return links, summ


# ── 4. Euclid singles / doubles ─────────────────────────────────────────────────
def attach_singles(sa, C5, P, PE, links, HD, ES, ED, frames, tele_E, ra_c, dec_c, epoch_of):
    """Euclid n = 1 / 2 sources as one more epoch of a star established by >= 2 independent epochs (v1 seeded stars with >= 2 HST epochs
    or HST + Euclid n>=3; tracklets).  Gate chi2 <= CHI2_GATE at the source level; chance p = rho_single x gate area; accepted in order of p
    while sum p <= SINGLE_BUDGET."""
    from astropy.time import Time
    from scipy.spatial import cKDTree, ConvexHull
    sing = ES[(ES.cls == 'single')]
    if SEED_NDET2:      # (ev6) an n = 2 source taken by the seeded step is not a single candidate of another star
        sing = sing[~sing.index.isin(set(PE.det))]
    if not len(sing):
        return pd.DataFrame(), dict(singles_candidates=0)
    ep_star = P.assign(ep=HD.epoch.to_numpy()[P.det]).groupby('star').ep.nunique()
    has_eu = set(PE.star)
    est = np.array([(ep_star.get(i, 0) + (1 if i in has_eu else 0)) >= 2 for i in range(len(sa))])
    idx = np.where(est)[0]
    tE = float(np.median(Time(sing.mjd.to_numpy(), format='mjd').jyear))
    pra, pde, Cp = predict(sa.iloc[idx], C5[idx], tE, tele_E)
    px, py = _gn(pra, pde, ra_c, dec_c)
    tr = cKDTree(np.c_[sing.x, sing.y])
    A_eu = ConvexHull(np.c_[ES.x, ES.y]).volume
    rho1 = len(sing) / A_eu
    hits = tr.query_ball_point(np.c_[px, py], r=np.minimum(np.sqrt(CHI2_GATE * np.maximum(Cp[:, 0, 0], Cp[:, 1, 1]) + 9 * EU_FLOOR_MAS ** 2), 500.0))
    rows = []
    for k, h in enumerate(hits):
        for j in h:
            s = sing.iloc[j]
            C = Cp[k] + (s.sig ** 2) * np.eye(2)
            d = np.array([s.x - px[k], s.y - py[k]]); c2 = float(d @ np.linalg.solve(C, d))
            if c2 <= CHI2_GATE:
                area = np.pi * CHI2_GATE * np.sqrt(np.linalg.det(C))
                rows.append(dict(star=int(idx[k]), src=int(sing.index[j]), chi2=c2, p=rho1 * area, sep_norm=np.sqrt(c2),
                                 sep_mas=float(np.hypot(*d))))
    R = pd.DataFrame(rows)
    if not len(R):
        return R, dict(singles_candidates=int(len(sing)), singles_accepted=0)
    R = R.sort_values('chi2').drop_duplicates('src').drop_duplicates('star').sort_values('p')
    R['cum_p'] = R.p.cumsum(); R = R[R.cum_p <= SINGLE_BUDGET]
    # separation-density test: accepted singles vs the n>=3 seeded sources, in normalised separation (sqrt chi2)
    ssum = dict(singles_candidates=int(len(sing)), singles_rho_per_mas2=float(rho1), singles_accepted=int(len(R)),
                singles_expected_chance=float(R.p.sum()) if len(R) else 0.0,
                singles_sepnorm_hist=np.histogram(R.sep_norm, bins=np.linspace(0, np.sqrt(CHI2_GATE), 8))[0].tolist() if len(R) else [],
                singles_sepnorm=R.sep_norm.tolist() if len(R) else [])
    return R, ssum


# ── outputs ─────────────────────────────────────────────────────────────────────
def _assemble(sa, sid, P, PE, RE, links, S_rows, HD, ES, ED, store, L2, epoch_of):
    """Star memberships -> HST x Euclid edges (v2_star), HST-only stars, Gaia-star HST detections."""
    # star keys: v1 Gaia stars keep their Gaia id; every other star gets a deterministic negative key
    hmem = P[['star', 'det']].rename(columns={'det': 'hdet'}).assign(step='seeded')
    emem = RE[['star', 'edet', 'alpha2']].rename(columns={'alpha2': 'gate_alpha2'}).assign(step='seeded')
    # singles: all detections of the accepted single / double source
    if len(S_rows):
        s_det = ED[ED.src.isin(S_rows.src)][['det', 'src']].merge(S_rows[['star', 'src']], on='src')
        emem = pd.concat([emem, s_det.rename(columns={'det': 'edet'})[['star', 'edet']].assign(step='single')], ignore_index=True)
    key = np.where(sid > 0, sid, 0).astype(np.int64)
    n_v1 = len(sa)
    tl_h, tl_e = [], []
    for i, c in enumerate(links):
        s = n_v1 + i
        tl_h += [(s, d[2]) for d in c['dets']]
        if c['src'] >= 0:
            tl_e += [(s, int(e)) for e in ED.det[ED.src == c['src']]]
    if tl_h:
        hmem = pd.concat([hmem, pd.DataFrame(tl_h, columns=['star', 'hdet']).assign(step='tracklet')], ignore_index=True)
    if tl_e:
        emem = pd.concat([emem, pd.DataFrame(tl_e, columns=['star', 'edet']).assign(step='tracklet')], ignore_index=True)
    hmem = hmem.drop_duplicates('hdet'); emem = emem.drop_duplicates('edet')
    nstar = n_v1 + len(links)
    allkey = np.zeros(nstar, np.int64); allkey[:n_v1] = key
    neg = np.where(allkey == 0)[0]; allkey[neg] = -(np.arange(len(neg)) + 1)
    kind = np.array(['v1'] * n_v1 + [c['kind'] for c in links], dtype=object)
    hmem['v2_star'] = allkey[hmem.star]; emem['v2_star'] = allkey[emem.star]
    has_e = set(emem.star); has_h = set(hmem.star)
    summ = dict(n_stars_v1=n_v1, n_stars_tracklet=len(links), n_hst_dets=int(len(hmem)), n_euclid_dets=int(len(emem)),
                n_hst_only_stars=int(len(has_h - has_e)), n_stars_with_hst_and_euclid=int(len(has_h & has_e)))
    return dict(hmem=hmem, emem=emem, key=allkey, kind=kind, summary=summ, links=links)


def _write(field_dir, hst_root, out, L2, HD, ED, IMG, S1, store, sa, frames):
    """Per HST image: matched_<L2>.csv (HST x Euclid edges of every star with both), hstonly_<L2>.csv (HST-only stars), gaiaplus_<L2>.csv
    (HST detections of Gaia stars without Euclid edges and not in matched_gaia.csv); field summary / image / star tables."""
    from astropy.io import fits
    from bp3m.pipeline.cross_match_direct import _hst_extra_columns
    hmem, emem, key, kind = out['hmem'], out['emem'], out['key'], out['kind']
    H = hmem.merge(HD[['det', 'image', 'hst_index', 'epoch', 'mjd', 'X', 'Y']], left_on='hdet', right_on='det').drop(columns='det')
    E = emem.merge(ED[['det', 'unit', 'qdet', 'src_index', 'source_id', 'ra', 'dec', 'mag', 'mjd']].rename(columns={'mjd': 'e_mjd'}), left_on='edet', right_on='det').drop(columns='det')
    if 'gate_alpha2' not in E:
        E['gate_alpha2'] = 1.0
    E['gate_alpha2'] = E.gate_alpha2.fillna(1.0)
    estars = set(E.star)
    MGP = None
    if out.get('maggate_pairs') is not None:
        _D = out['maggate_pairs']
        MGP = _D[['star', 'det', 'dm_res', 'gate_mag']].drop_duplicates(['star', 'det'])
        _D[_D.rejected_by_mag].merge(HD[['det', 'hst_index']], on='det', how='left').to_csv(field_dir / f'{L2}_v2_magrej.csv', index=False)
    n_rows = 0
    for nm, g in H.groupby('image'):
        base = nm[:-3] if nm.endswith(('_hi', '_lo')) else nm
        d = hst_root / base
        with fits.open(d / f'{base}_flc_catalog.fits') as h:
            c = h[1].data; xg = np.asarray(c['x_gdc'], float); yg = np.asarray(c['y_gdc'], float)
        ge = g[g.star.isin(estars)]
        M = ge[['star', 'hst_index', 'hdet', 'step', 'v2_star']].merge(E[['star', 'unit', 'qdet', 'src_index', 'source_id', 'ra', 'dec', 'mag', 'e_mjd', 'step', 'gate_alpha2']]
                                                            .rename(columns={'step': 'e_step'}), on='star')
        if len(M):
            R = pd.DataFrame({'hst_index': M.hst_index.to_numpy(int), 'hst_x_gdc': xg[M.hst_index], 'hst_y_gdc': yg[M.hst_index],
                              f'{L2}_source_id': M.source_id.to_numpy(np.int64), f'{L2}_ra_prop': M.ra.to_numpy(), f'{L2}_dec_prop': M.dec.to_numpy(),
                              f'{L2}_ra_hst_epoch': M.ra.to_numpy(), f'{L2}_dec_hst_epoch': M.dec.to_numpy(), f'{L2}_x_hst': np.nan, f'{L2}_y_hst': np.nan,
                              f'{L2}_rmag': M.mag.to_numpy(), 'residual_x': np.nan, 'residual_y': np.nan, 'residual_sigma': 0.0,
                              f'{L2}_expnum': M.unit.to_numpy(int), f'{L2}_ext': M.qdet.to_numpy(int), f'{L2}_src_index': M.src_index.to_numpy(int),
                              f'{L2}_mjd': M.e_mjd.to_numpy(), 'gaia_source_id': np.where(M.v2_star > 0, M.v2_star.astype(str), ''),
                              'match_method': 'v2_' + M.step + '+' + M.e_step, 'v2_star': M.v2_star.to_numpy(np.int64),
                              'v2_kind': kind[M.star.to_numpy()], 'gate_alpha2': M.gate_alpha2.to_numpy(),
                              'likelihood_cov': 'store_E1_uninflated'})
            if MGP is not None:              # BP3M_EUCLID_MAGGATE audit (gate only): the pair's residual and gate; kept rows are never rejected
                a_ = M[['star', 'hdet']].merge(MGP, left_on=['star', 'hdet'], right_on=['star', 'det'], how='left')
                R['dm_res'] = a_.dm_res.to_numpy(); R['gate_mag'] = a_.gate_mag.to_numpy(); R['rejected_by_mag'] = False
            for k_, v_ in _hst_extra_columns(d, R.hst_index.to_numpy(int)).items():
                R[k_] = v_
            R.to_csv(d / f'matched_{L2}.csv', index=False); n_rows += len(R)
            (d / f'xmatch_{L2}_status.json').write_text(json.dumps({'status': 'success', 'n_matched': len(R), 'reason': '',
                                                                   'keys': {'match_method': 'euclid_v2', 'v1_dir': S1.get('v1_dir')}}, indent=2))
        go = g[~g.star.isin(estars)]
        ho = go[go.v2_star < 0]
        if len(ho):
            r_, d_ = frames[nm].to_sky(ho.X.to_numpy(), ho.Y.to_numpy())
            ho[['hst_index', 'v2_star', 'step', 'mjd']].assign(v2_kind=kind[ho.star.to_numpy()], ra=r_, dec=d_).to_csv(d / f'hstonly_{L2}.csv', index=False)
        gp = go[go.v2_star > 0]
        if len(gp):
            gp[['hst_index', 'v2_star', 'step']].to_csv(d / f'gaiaplus_{L2}.csv', index=False)
    # field tables
    ST = pd.DataFrame({'v2_star': key, 'kind': kind, 'v1_id': np.r_[sa.Gaia_id.to_numpy(np.int64), np.zeros(len(key) - len(sa), np.int64)]})
    hs = H.groupby('star').agg(n_hst=('hst_index', 'size'), n_hst_epochs=('epoch', 'nunique'), mjd_mean=('mjd', 'mean'))
    es = E.groupby('star').agg(n_euclid=('edet', 'size'))
    ST = ST.join(hs).join(es)
    ST['n_hst'] = ST.n_hst.fillna(0).astype(int); ST['n_euclid'] = ST.n_euclid.fillna(0).astype(int)
    ST.to_csv(field_dir / f'{L2}_v2_stars.csv', index_label='star')
    S1['n_rows_written'] = n_rows
    (field_dir / f'{L2}_v2_summary.json').write_text(json.dumps(S1, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    IMG.to_csv(field_dir / f'{L2}_v2_images.csv')


__all__ = ['enabled', 'v2_match', 'fit_motion', 'predict', 'Frame']
