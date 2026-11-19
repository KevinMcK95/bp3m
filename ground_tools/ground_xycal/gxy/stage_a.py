#!/usr/bin/env python3
"""Stage A for any survey (DESIGN.md section 5): per (visit, detector) pixel polynomials against Gaia (5D-propagated), star-fold CV,
optional global per-band DCR -- the Rubin p2a_vd_cv.py model with its fit_field() and metrics() IMPORTED UNCHANGED.

The only survey-specific step is the pixel normalisation: p2a uses (x - xSize/2) / 2000; here the rows are handed to p2a with
x' = xSize/2 + (x - xSize/2) 2000 / norm and the errors scaled by the same factor, which is exactly the normalisation
(x - xSize/2) / norm with an unchanged pixel -> sky error propagation (the per-VD Jacobian scales inversely).  For Rubin
norm = 2000 and the result is p2a's bit for bit (test_regress_rubin.py).
Arms: srv (the survey's published ra / dec, no fit; p2a 'dp2'), srvaff (srv + per-VD affine; p2a 'dp2aff' = the GD-1-style
recalibration), xy1..xy5 (+D).  NB the srv arms are TRAINING residuals for surveys whose WCS was fitted to Gaia (Rubin DP2: DR3);
PS1 DR2 / SDSS DR17 were tied to older Gaia releases (DR1 / DR2-era), so their srv residuals here also contain the PM since then.
Output fields/<survey>/<F>/p2a/{cv_summary.csv, cv_rows.parquet, meta.json} (Rubin: full_xy/<F>/gxy_p2a/).  Usage: stage_a.py <survey> <field> ..."""
import sys, os, json, time, zlib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
import p2a_vd_cv as A                                           # Rubin stage A: fit_field, metrics, hats -- unchanged
MODES = {}                                                              # 11-07: (survey, field) -> per-star field-mode loadings (GXY_GAIA_MODES)
NF = A.NF; ARMS = ('dp2', 'dp2aff', 'xy1', 'xy2', 'xy3', 'xy4', 'xy5'); NAME = {'dp2': 'srv', 'dp2aff': 'srvaff'}


def load(sv, f):
    """p2a.load for any survey root (same selections: Gaia cal stars, point sources, linked, colour error < 0.1; 5D Gaia at the epoch)."""
    d = SPECS[sv]['root'] / f
    D = pd.read_parquet(d / 'det.parquet'); I = pd.read_parquet(d / 'img.parquet'); G = CM.survey_gaia(d, f)   # 11-07: GXY_GAIA_MODEL
    D = CM.err_scale(sv, D, I)                                            # 11-06: repeat-pair pixel-error model (env GXY_ERRSCALE; none = unchanged)
    O = pd.read_parquet(d / 'obj.parquet', columns=['obj', 'c', 'c_err', 'c_src'])
    if __import__('os').environ.get('GXY_COLOUR') == 'xs':                # 11-06: shared cross-survey colours (link_xs.py) for the DCR term
        X = pd.read_parquet(d / ('gxy_colours_xs.parquet' if sv == 'rubin' else 'colours_xs.parquet'))   # rubin (full_xy): legacy name; rubin_g / others: colours_xs
        X = X.rename(columns={'c_xs': 'c', 'c_xs_err': 'c_err', 'c_xs_src': 'c_src'})
        O = X[['obj', 'c', 'c_err', 'c_src']]
    m = (D.gaia_row >= 0).to_numpy().copy(); m[m] = G.cal.values[D.gaia_row.values[m]]
    D = D[m & D.point.values & (D.obj.values >= 0)].reset_index(drop=True)
    D = D.merge(O, on='obj', how='left'); D = D[np.isfinite(D.c) & (D.c_err < 0.1)].reset_index(drop=True)
    if len(D) == 0:                                                      # 11-10: e.g. single-band fields (Sculptor_test i only; OC_NGC_1980 g/z/y: no colour pair)
        raise SystemExit(f'{f}: no Gaia calibration rows with a colour (c_err < 0.1): own-survey colour pairs missing; needs GXY_COLOUR=xs')
    Ic = ['visit', 'detector', 'band', 'mjd', 'tanz', 'q', 'bore_ra', 'bore_dec', 'sky_rot', 'xSize', 'ySize', 'earth_x', 'earth_y', 'earth_z']
    D = D.drop(columns=[c for c in Ic[3:] if c in D.columns]).merge(I[Ic], on=['visit', 'detector', 'band'], how='left', validate='many_to_one')
    D['source_id'] = G.source_id.values[D.gaia_row.values]; D['gmag'] = G.gmag.values[D.gaia_row.values]
    D['fold'] = [zlib.crc32(str(s).encode()) % NF for s in D.source_id.values]
    xg = np.zeros((len(D), 2)); Cg = np.zeros((len(D), 2, 2)); xd = np.zeros((len(D), 2)); Cd = np.zeros((len(D), 2, 2))
    for vis, ix in D.groupby('visit').indices.items():
        r = D.iloc[ix[0]]; Gs = G.iloc[D.gaia_row.values[ix]]
        ra, de, C = CM.EX.propagate(Gs, r.mjd, (r.earth_x, r.earth_y, r.earth_z))
        xg[ix] = np.c_[CM.gnom(ra, de, r.bore_ra, r.bore_dec)]; Cg[ix] = C
        xd[ix] = np.c_[CM.gnom(D.ra.values[ix], D.dec.values[ix], r.bore_ra, r.bore_dec)]
    if CM.gaia_modes_on():                                               # 11-07: Gaia field modes (bp3m.gaia_model.FieldModes, same file
        # and convention as bp3m_run --gaia_field_modes): v_meas = v_true + M + W z + e, e ~ N(0, C_star + R), v = (pmra, pmdec, plx).
        # Position at the epoch: x = x0 + A v with A_i = [[dt, 0, Pa], [0, dt, Pd]] (EX.propagate's Jacobian) -> target xi_g - A M,
        # covariance + A R A^T; the per-star loadings W (n_star, 3, K) go to stage B through MODES[f] (z = K global N(0, 1) parameters).
        from bp3m.gaia_model import FieldModes
        A3 = np.zeros((len(D), 2, 3))
        for vis, ix in D.groupby('visit').indices.items():
            r = D.iloc[ix[0]]; Gs = G.iloc[D.gaia_row.values[ix]]; X, Y, Z = r.earth_x, r.earth_y, r.earth_z
            a_, d_ = np.radians(Gs.ra.values), np.radians(Gs.dec.values); dt = (r.mjd - CM.EX.T2016) / 365.25; five = Gs.sol.values == 5
            A3[ix, 0, 0] = np.where(five, dt, 0.0); A3[ix, 1, 1] = np.where(five, dt, 0.0)
            A3[ix, 0, 2] = np.where(five, X * np.sin(a_) - Y * np.cos(a_), 0.0)
            A3[ix, 1, 2] = np.where(five, X * np.cos(a_) * np.sin(d_) + Y * np.sin(a_) * np.sin(d_) - Z * np.cos(d_), 0.0)
        us, inv = np.unique(D.source_id.values.astype(np.int64), return_inverse=True)
        FM = FieldModes(CM.field_modes_path(f)); Ms, Ws, Rs = FM.align(us, np.ones(len(us), bool))
        if os.environ.get('GXY_FM_TEST_SCALE'):                         # TEST ONLY (test_fmodes.py): inflated loadings make z data-determined
            Ws = Ws * float(os.environ['GXY_FM_TEST_SCALE']); CM.log(f'{f}: TEST: field-mode loadings x {os.environ["GXY_FM_TEST_SCALE"]}')
        xg -= np.einsum('nij,nj->ni', A3, Ms[inv]); Cg += np.einsum('nij,njk,nlk->nil', A3, Rs[inv], A3)
        D['mstar'] = inv; D['A_dt'], D['A_pa'], D['A_pd'] = A3[:, 0, 0], A3[:, 0, 2], A3[:, 1, 2]
        MODES[(sv, f)] = dict(W=Ws, path=str(FM.path), K=FM.K)
    s2 = CM.MAS ** 2
    Cd[:, 0, 0] = D.raErr.values ** 2 * s2; Cd[:, 1, 1] = D.decErr.values ** 2 * s2; Cd[:, 0, 1] = Cd[:, 1, 0] = np.nan_to_num(D.ra_dec_Cov.values) * s2
    D[['xi_g', 'eta_g']] = xg; D[['xi_d', 'eta_d']] = xd
    return D, Cg, Cd


def to_p2a_pixels(D, norm, axes=None):
    """rows for p2a.fit_field: pixel coordinates / errors rescaled so that p2a's /2000 normalisation equals /norm (exact).
    axes='half' (SDSS drift-scan blocks, up to 10,888 rows tall): each axis by half the image size instead, so both lie in [-1, 1]."""
    if axes == 'half': sx, sy = 2000.0 / (D.xSize.values / 2), 2000.0 / (D.ySize.values / 2)
    else: sx = sy = 2000.0 / norm
    if axes != 'half' and sx == 1.0: return D
    E = D.copy()
    E['x'] = E.xSize / 2 + (E.x - E.xSize / 2) * sx; E['y'] = E.ySize / 2 + (E.y - E.ySize / 2) * sy
    E['xErr'] = E.xErr * sx; E['yErr'] = E.yErr * sy; return E


def run(sv, f):
    t0 = time.time(); sp = SPECS[sv]; od = sp['root'] / f / ('gxy_p2a' if sv == 'rubin' else 'p2a'); od.mkdir(parents=True, exist_ok=True)   # never overwrite Rubin p2a/
    D, Cg, Cd = load(sv, f)
    # 11-10 (Gran_2 PS1 OOM: 7.6M calibrator detections; bulge fields reach 34M input detections): stage A keeps at most
    # SPECS[sv]['stageA_max_det'] calibrator detections (env GXY_STAGEA_MAX_DET overrides), chosen by STAR with a hash independent of the
    # CV folds (crc32('cap' + id)), so every kept star keeps all its detections.  Stage A is per-VD CV + the census; a VD keeps
    # ~cap / n_VD rows (Gran_2: ~2000 per VD).  Stage B (which imports load()) is not affected.  Logged and recorded in meta.json.
    cap = int(os.environ.get('GXY_STAGEA_MAX_DET', sp.get('stageA_max_det', 0)) or 0); n_all = len(D); kept = 1.0
    if cap and n_all > cap:
        us = np.unique(D.source_id.values.astype(np.int64)); h = np.array([zlib.crc32(f'cap{s_}'.encode()) % 100000 for s_ in us]) / 1e5
        kept = cap / n_all; keep = np.isin(D.source_id.values.astype(np.int64), us[h < kept])
        D = D[keep].reset_index(drop=True); Cg = Cg[keep]; Cd = Cd[keep]
        CM.log(f'{sv} {f}: stage A cap {cap:,}: kept {len(D):,} of {n_all:,} calibrator detections ({kept:.3f} of {len(us):,} stars, by star)')
    if len(D) < 1000:
        CM.log(f'{sv} {f}: SKIPPED, {len(D)} calibrator detections (< 1000)'); json.dump(dict(survey=sv, field=f, skipped=f'{len(D)} calibrator detections'), open(od / 'meta.json', 'w')); return
    tr_c = D.drop_duplicates('source_id').c.values
    knots = np.unique(np.round(np.quantile(tr_c, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(tr_c))
    CM.log(f'{sv} {f}: {len(D):,} calibrator detections, {D.source_id.nunique():,} stars, {D.groupby(["visit", "detector"]).ngroups} VDs, '
           f'bands {D.band.value_counts().to_dict()}; colour {D.c_src.value_counts().to_dict()}; knots {knots.tolist()} c0 {c0:.3f}')
    Dp = to_p2a_pixels(D, sp['norm'], sp.get('norm_axes')); rows = []; keep = {}; keepv = {}
    for model in ARMS:
        for dcr in ((False,) if model == 'dp2' else (False, True)):
            t1 = time.time(); R, C, clip = A.fit_field(Dp, Cg, Cd, model, dcr, knots, c0); arm = NAME.get(model, model) + ('+D' if dcr else '')
            keep[arm] = R
            # 11-10 (census.py): the arm's held-out model variance along the zenith / parallactic directions (mas^2), float32
            _z = np.c_[np.sin(D.q.values), np.cos(D.q.values)]; _p = np.c_[np.cos(D.q.values), -np.sin(D.q.values)]
            keepv[arm] = (np.einsum('ni,nij,nj->n', _z, C, _z).astype(np.float32), np.einsum('ni,nij,nj->n', _p, C, _p).astype(np.float32), clip)
            for b in sorted(D.band.unique()):
                for lab, s in (('all', D.band.values == b), ('G<18', (D.band.values == b) & (D.gmag.values < 18))):
                    m = A.metrics(D, R, C, s); rows.append(dict(survey=sv, field=f, arm=arm, band=b, sel=lab, clip_frac=float(clip[D.band.values == b].mean()), **m))
            a = pd.DataFrame([r for r in rows if r['arm'] == arm and r['sel'] == 'all'])
            a = a[a.n > 0] if 'exml_z' in a else a.iloc[:0]
            CM.log(f'  {arm:9s} ML excess z/p (mas) ' + ' '.join(f'{r.band}:{r.exml_z:.1f}/{r.exml_p:.1f}' for r in a.itertuples()) + f'  ({time.time() - t1:.0f} s)')
    S = pd.DataFrame(rows); S.to_csv(od / 'cv_summary.csv', index=False)
    P = D[['visit', 'detector', 'band', 'source_id', 'gmag', 'c', 'tanz', 'q', 'x', 'y', 'mag', 'fold']].copy()
    for arm, R in keep.items(): P[f'{arm}_r0'] = R[:, 0].astype(np.float32); P[f'{arm}_r1'] = R[:, 1].astype(np.float32)
    # 11-10 (census.py, model-independent binned trends): per-arm model variance along zenith (vz) / parallactic (vp) [mas^2], the
    # arm's clip flag, and the Gaia-only (5D-propagated) variance along both directions (vgz, vgp) -- extra columns only, the residual
    # columns (and the Rubin regression) are unchanged
    _z = np.c_[np.sin(D.q.values), np.cos(D.q.values)]; _p = np.c_[np.cos(D.q.values), -np.sin(D.q.values)]
    P['vgz'] = np.einsum('ni,nij,nj->n', _z, Cg, _z).astype(np.float32); P['vgp'] = np.einsum('ni,nij,nj->n', _p, Cg, _p).astype(np.float32)
    for arm, (vz, vp, cl) in keepv.items(): P[f'{arm}_vz'] = vz; P[f'{arm}_vp'] = vp; P[f'{arm}_clip'] = cl
    P.to_parquet(od / 'cv_rows.parquet', index=False)
    json.dump(dict(survey=sv, field=f, norm=sp['norm'], knots=knots.tolist(), c0=c0, created=time.strftime('%F %T'), n=len(D), n_before_cap=n_all,
                   cap=cap, star_fraction_kept=kept), open(od / 'meta.json', 'w'))
    CM.log(f'{sv} {f}: done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    sv = sys.argv[1]
    for f in sys.argv[2:]: run(sv, f)
