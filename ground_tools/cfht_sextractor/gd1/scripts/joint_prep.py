"""GD-1 joint astrometric solve, stage A input (2026-10-30; design gd1/JOINT_SOLVE_DESIGN.md; user: solve frames and stars jointly as
BP3M does rather than calibrate each frame to Gaia and fit PMs afterwards).

Domain: every r/i MegaCam exposure (astrom_v2, the v2 per-frame calibration = the linearisation point) whose centre lies within
DOMAIN_HW deg of phi1 = P1C; whole CCDs.  Core (evaluation) = phi1 in [CORE_LO, CORE_HI): every frame covering a core star is in the
domain (frame half-diagonal < 0.7 deg).
 * detections: the build_full_v2 cuts (mag_psf < 90, magerr_psf > 0, cxx, cyy > 0); matching = the v2 rules (seed order CFIS ->
   2014-17.5 -> pre-2014, longest frame first; r(dt) = 0.35" + 0.03"/yr |dt|, cap 1"; a star with two detections in one exposure is
   dropped as ambiguous).
 * measurement covariance C_meas = astrom_v2 covariance minus (floor_qa^2 + fitvar_qa) on the diagonal (= J S^2 C_quoted J^T); the qa
   floor and fitvar are kept per detection for the two-step reproduction.
 * DCR: colour (LS observed g-z or its mapped substitutes) and its error from the v2p catalogue (match to the v2p seed / propagated
   position); correction at the frame's v2 DCR function (y includes it, as build_full_v2) and slope j = d corr / d c.
 * frame bases: per (exp, ccd) cubic in the CCD's normalised tangent coordinates (u, v in [-1, 1]); per exposure the Delta-DCR
   design (7 free knots along the parallactic direction + perpendicular slope).  Both with sign -1: y = A theta - (Delta map +
   Delta corr), so phi is the correction ADDED to the v2 calibrated positions.
 * parallax factors from the Earth's barycentric position at mid-exposure (bp3m.astro_utils convention).
 * Gaia DR3: the star's calibration match (mode of the per-detection gaia_id); 5p prior (positions at 2016.0 relative to the seed,
   mas; PM; parallax; catalogue covariance) stored for every matched star, flags fitstar (5p/6p, RUWE < 1.4, excess-noise sig < 2) and
   fit_half (the 70 % hash; the other 30 % = held out, never a prior).
Output gd1/joint/<TAG>/: dets.npz (sorted by star), stars.parquet, exposures.parquet, blocks.parquet, prep.json.
Usage: joint_prep.py [TAG] [P1C] [CORE_LO] [CORE_HI]   (default pilot_m18 -16.5 -18 -15)"""
import sys, os, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1
from calib_frame import fit_half
import calib_frame_v2 as C2
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))   # cfht_sextractor/scripts of this checkout
from val_common import tangent

from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG = sys.argv[1] if len(sys.argv) > 1 else 'pilot_m18'
P1C = float(sys.argv[2]) if len(sys.argv) > 2 else -16.5
CORE_LO, CORE_HI = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (-18.0, -15.0)
DOMAIN_HW = (CORE_HI - CORE_LO) / 2 + 0.7
OUT = G / 'joint' / TAG; OUT.mkdir(parents=True, exist_ok=True)
MAS = 3.6e6
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)

def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def cubic(u, v):
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], 1)

def load_and_match(F, t0):
    cats, exps = [], []; n_badfit = 0; empty = []
    for e, r in enumerate(F.itertuples()):
        T = Table.read(r.path); h = T.meta
        d = T.to_pandas()
        # 11-04: mag_psf > 0 and magerr_psf > 1e-6 drop failed PSF fits (tile_m40: mag -40.9, magerr 4.7e-27 -> inf weight, NaN star mag);
        # the 99 sentinel alone missed them.  Counted per run in the log line below.
        nbad = int(((d.mag_psf < 90) & ((d.mag_psf <= 0) | (d.magerr_psf <= 1e-6))).sum()); n_badfit += nbad
        d = d[(d.mag_psf < 90) & (d.mag_psf > 0) & (d.magerr_psf > 1e-6) & (d.cxx > 0) & (d.cyy > 0)].reset_index(drop=True)
        if len(d) == 0: empty.append(r.exp)
        qa = pd.read_csv(r.path.replace('.fits', '.qa.csv')).set_index('ccd')
        if not d.ccd.isin(qa.index).all():
            raise RuntimeError(f'{r.exp}: detections on CCDs without a qa row')
        # float cast (11-04): a header-only qa.csv (exposures with an empty catalogue, tile_m40: 1790138p-40p) reads as object dtype and
        # the concat then made fl2 / fv2 / cm OBJECT arrays in dets.npz (np.load(allow_pickle=False) refused them in joint_run).
        fl2 = qa.floor_mas.reindex(d.ccd).to_numpy(float) ** 2; fv2 = qa.fit_sigma_mas.reindex(d.ccd).to_numpy(float) ** 2
        cm_xx, cm_yy = d.cxx.to_numpy() - fl2 - fv2, d.cyy.to_numpy() - fl2 - fv2
        if (cm_xx <= 0).any() or (cm_yy <= 0).any() or (cm_xx * cm_yy - d.cxy.to_numpy() ** 2 <= 0).any():
            raise RuntimeError(f'{r.exp}: covariance minus qa floor/fitvar not positive definite')
        xi, eta = tangent(d.ra.to_numpy(), d.dec.to_numpy(), float(h['RA0']), float(h['DEC0']))
        mjd_mid = float(h['MJD'])                              # astrom_v2 MJD = MJD-OBS (start); exposures <= 300 s
        cats.append(pd.DataFrame(dict(e=e, ccd=d.ccd.to_numpy().astype(np.int16), ra=d.ra.to_numpy(), dec=d.dec.to_numpy(),
                                      cmxx=cm_xx, cmyy=cm_yy, cmxy=d.cxy.to_numpy(), fl2=fl2, fv2=fv2, xi=xi, eta=eta,
                                      mag=d.mag_psf.to_numpy(), magerr=d.magerr_psf.to_numpy(), spread=d.spread_model.to_numpy(),
                                      spreaderr=d.spreaderr_model.to_numpy(), snr=d.snr_win.to_numpy(), gaia_id=d.gaia_id.to_numpy())))
        exps.append(dict(e=e, exp=r.exp, year=r.year, mjd=mjd_mid, band=r.band, phi1=r.phi1, phi2=r.phi2, ra0=float(h['RA0']),
                         dec0=float(h['DEC0']), airmass=r.airmass, dcr_q=r.dcr_q, dcr_kp=r.dcr_kp,
                         dcr_tanz=float(h['DCR_TANZ']), **{f'dcr_b{i}': getattr(r, f'dcr_b{i}') for i in range(len(C2.KN))}))
    E = pd.DataFrame(exps)
    log(f'loaded {sum(map(len, cats))} detections ({time.time() - t0:.0f} s); dropped {n_badfit} failed PSF fits (mag <= 0 or magerr <= 1e-6); '
        f'{len(empty)} exposures without detections (kept: their DCR block stays at its prior) {empty[:10]}')
    # --- matching (build_full_v2 rules)
    era = lambda y: 0 if y >= 2017.5 else (1 if y >= 2014 else 2)
    order = sorted(range(len(cats)), key=lambda i: (era(E.year[i]), -len(cats[i])))
    mra, mdec, mt = np.zeros(0), np.zeros(0), np.zeros(0); tree = None; rows = []
    for i in order:
        c = cats[i]; t = E.year[i]; u = unit(c.ra.values, c.dec.values)
        if tree is not None:
            dist, j = tree.query(u, distance_upper_bound=chord(1.0)); ok = np.isfinite(dist)
            jj = np.clip(j, 0, len(mra) - 1); ok &= dist <= chord(np.minimum(0.35 + 0.03 * np.abs(t - mt[jj]), 1.0))
        else:
            ok = np.zeros(len(c), bool); jj = np.zeros(len(c), int)
        ids = np.where(ok, jj, -1); new = np.where(~ok)[0]; ids[new] = len(mra) + np.arange(len(new))
        mra = np.r_[mra, c.ra.values[new]]; mdec = np.r_[mdec, c.dec.values[new]]; mt = np.r_[mt, np.full(len(new), t)]
        rows.append(c.assign(mid=ids))
        if len(new): tree = cKDTree(unit(mra, mdec))
    A = pd.concat(rows, ignore_index=True); del rows, cats
    n0 = len(A); dup = A.duplicated(['mid', 'e'], keep=False); bad = np.unique(A.mid.values[dup]); A = A[~A.mid.isin(bad)]
    log(f'matched: {len(mra)} masters, {len(bad)} ambiguous dropped ({n0 - len(A)} detections)')
    return E, A, mra, mdec, mt, bad

def main():
    t0 = time.time()
    F = pd.read_csv(G / 'full/frames_v2.csv')
    F = F[F.band.isin(['r', 'i']) & (np.abs(F.phi1 - P1C) < DOMAIN_HW)].reset_index(drop=True)
    log(f'{TAG}: {len(F)} r/i exposures with centre |phi1 - {P1C}| < {DOMAIN_HW:.2f}')
    ck = OUT / 'ckpt'                                                  # matched detections (the slow step), reused when the frame list is unchanged
    if (ck / 'E.parquet').exists() and list(pd.read_parquet(ck / 'E.parquet').exp) == list(F.exp):
        E = pd.read_parquet(ck / 'E.parquet'); A = pd.read_parquet(ck / 'A.parquet'); z = np.load(ck / 'm.npz')
        mra, mdec, mt, bad = z['mra'], z['mdec'], z['mt'], z['bad']; log(f'matched detections from checkpoint {ck}')
    else:
        E, A, mra, mdec, mt, bad = load_and_match(F, t0)
        ck.mkdir(exist_ok=True); A.to_parquet(ck / 'A.parquet', index=False); np.savez(ck / 'm.npz', mra=mra, mdec=mdec, mt=mt, bad=bad)
        E.to_parquet(ck / 'E.parquet', index=False)
    # --- stars
    mids, inv = np.unique(A.mid.values, return_inverse=True); A['s'] = inv
    S = pd.DataFrame(dict(mid=mids, ra_seed=mra[mids], dec_seed=mdec[mids], t_seed=mt[mids]))
    S['phi1'], S['phi2'] = to_gd1(S.ra_seed.values, S.dec_seed.values)
    S['core'] = (S.phi1 >= CORE_LO) & (S.phi1 < CORE_HI)
    S['n_det'] = np.bincount(inv, minlength=len(S))
    w = np.where(A.spreaderr > 0, 1 / A.spreaderr.clip(1e-6) ** 2, 0.0)
    sw = np.bincount(inv, w, minlength=len(S))
    S['spread'] = np.where(sw > 0, np.bincount(inv, w * A.spread.values, minlength=len(S)) / np.where(sw > 0, sw, 1), np.nan)
    S['spreaderr'] = np.where(sw > 0, 1 / np.sqrt(np.where(sw > 0, sw, 1)), np.nan)
    wm = 1 / A.magerr.values ** 2; S['mag'] = np.bincount(inv, wm * A.mag.values, minlength=len(S)) / np.bincount(inv, wm, minlength=len(S))
    gid = A[A.gaia_id > 0].groupby('s').gaia_id.agg(lambda x: x.mode().iloc[0])
    S['gaia_id'] = np.int64(-1); S.loc[gid.index, 'gaia_id'] = gid.values.astype(np.int64)
    # --- v2p match: DCR colour + comparison PMs
    p_lo, p_hi = int(np.floor(S.phi1.min())), int(np.floor(S.phi1.max()))
    cols = ['ra_seed', 'dec_seed', 't_seed', 'ra', 'dec', 't_ref', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'dcr_colour', 'dcr_colour_err',
            'dcr_colour_src', 'n_det_ri', 'n_det_sdss', 'chi2', 'dof', 'span', 'n_season', 'r_new', 'r_old', 'i_new', 'i_old', 'g_new', 'g_old', 'gaia_id', 'strip']
    import pyarrow.parquet as pq                                      # magnitude columns exist only where a band/generation was observed
    fs = [f for p in range(p_lo, p_hi + 1) for f in [G / f'full/strips_v2p/strip_{p:+04d}.parquet'] if f.exists()]
    V = pd.concat([pd.read_parquet(f, columns=[c for c in cols if c in pq.read_schema(f).names]) for f in fs], ignore_index=True).reindex(columns=cols)
    d1, j1 = cKDTree(unit(V.ra_seed.values, V.dec_seed.values)).query(unit(S.ra_seed.values, S.dec_seed.values), distance_upper_bound=chord(0.02))
    ok1 = np.isfinite(d1)
    usepm = np.isfinite(V.pmra) & (np.sqrt(V.pm_cxx) < 5) & (np.sqrt(V.pm_cyy) < 5)
    cosv = np.cos(np.radians(V.dec.values))
    d2, j2 = cKDTree(unit(V.ra.values, V.dec.values)).query(unit(S.ra_seed.values, S.dec_seed.values), k=4, distance_upper_bound=chord(0.5))
    jm = np.full(len(S), -1); jm[ok1] = j1[ok1]
    for k in range(4):                                                                 # nearest v2p source at the seed epoch, < 0.3"
        jj = np.clip(j2[:, k], 0, len(V) - 1); okk = np.isfinite(d2[:, k]) & (jm < 0)
        tt = S.t_seed.values - V.t_ref.values[jj]; up = usepm.values[jj]
        ra_t = V.ra.values[jj] + np.where(up, V.pmra.values[jj], 0) * tt / MAS / cosv[jj]; de_t = V.dec.values[jj] + np.where(up, V.pmdec.values[jj], 0) * tt / MAS
        sep = np.hypot((ra_t - S.ra_seed.values) * np.cos(np.radians(S.dec_seed.values)), de_t - S.dec_seed.values) * 3600
        hit = okk & (sep < 0.3); jm[hit] = jj[hit]
    S['v2p_match'] = np.where(jm >= 0, np.where(ok1, 2, 1), 0)
    for c in ['dcr_colour', 'dcr_colour_err', 'dcr_colour_src', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 't_ref', 'n_det_ri', 'n_det_sdss',
              'chi2', 'dof', 'span', 'r_new', 'r_old', 'i_new', 'i_old', 'g_new', 'g_old', 'gaia_id', 'strip']:
        S[f'v2p_{c}'] = np.where(jm >= 0, V[c].to_numpy()[np.clip(jm, 0, None)], np.nan)
    pt = V.dcr_colour_src == 4; med = float(np.median(V.dcr_colour[pt])); spr = float(1.4826 * np.median(np.abs(V.dcr_colour[pt] - med)))
    S['dcr_colour'] = S.v2p_dcr_colour.fillna(med); S['dcr_colour_err'] = np.maximum(S.v2p_dcr_colour_err.fillna(spr), 1e-3)
    S['dcr_colour_src'] = S.v2p_dcr_colour_src.fillna(0).astype(int)
    log(f'v2p match: {np.bincount(S.v2p_match, minlength=3).tolist()} (none / propagated / same seed); core stars {int(S.core.sum())}, '
        f'unmatched in core {int((S.core & (S.v2p_match == 0)).sum())}')
    # --- Gaia
    ra_lo, ra_hi, de_lo, de_hi = S.ra_seed.min(), S.ra_seed.max(), S.dec_seed.min(), S.dec_seed.max()
    has = (S.gaia_id > 0).to_numpy()
    eps = 2.0 / 3600                                                  # tiles holding the matched Gaia sources (seed within 2" of the source)
    tl = {(int(np.floor(a)) % 360, int(np.floor(b))) for da in (-eps, 0, eps) for db in (-eps, 0, eps)
          for a, b in zip(S.ra_seed.values[has] + da / np.cos(np.radians(S.dec_seed.values[has])), S.dec_seed.values[has] + db)}
    parts = []
    for ra, de in sorted(tl):
        f = G / f'gaia_tiles/tile_{ra:03d}_{de:+03d}.parquet'
        if not f.exists(): raise FileNotFoundError(f)
        parts.append(pd.read_parquet(f))
    GA = pd.concat(parts, ignore_index=True).drop_duplicates('source_id').set_index('source_id')
    if not S.gaia_id[has].isin(GA.index).all(): raise RuntimeError('star gaia_id missing from gaia_tiles')
    g = GA.reindex(np.where(has, S.gaia_id.to_numpy(), -1))
    if not (g.ref_epoch.to_numpy()[has] == 2016.0).all(): raise RuntimeError('Gaia ref_epoch != 2016.0')
    cosd = np.cos(np.radians(S.dec_seed.values))
    S['g_x0'] = (g.ra.values - S.ra_seed.values) * cosd * MAS; S['g_y0'] = (g.dec.values - S.dec_seed.values) * MAS
    for c in ['pmra', 'pmdec', 'parallax', 'ra_error', 'dec_error', 'pmra_error', 'pmdec_error', 'parallax_error', 'ra_dec_corr', 'ra_pmra_corr',
              'ra_pmdec_corr', 'ra_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr', 'dec_parallax_corr', 'pmra_pmdec_corr', 'parallax_pmra_corr',
              'parallax_pmdec_corr', 'phot_g_mean_mag', 'bp_rp', 'ruwe', 'astrometric_params_solved', 'astrometric_excess_noise_sig']:
        S[f'g_{c}'] = g[c].to_numpy()
    S['g_fitstar'] = has & (S.g_astrometric_params_solved >= 31) & (S.g_ruwe < 1.4) & (S.g_astrometric_excess_noise_sig < 2)
    S['g_fit_half'] = has & fit_half(np.where(has, S.gaia_id, 0))
    log(f'Gaia: {int(has.sum())} matched ({len(tl)} tiles), fitstar {int(S.g_fitstar.sum())}, prior (fitstar & fit_half) {int((S.g_fitstar & S.g_fit_half).sum())}, '
        f'held out {int((S.g_fitstar & ~S.g_fit_half).sum())}')
    # --- per-detection arrays, sorted by star
    A = A.sort_values(['s', 'e'], kind='stable').reset_index(drop=True)
    e = A.e.values; s = A.s.values
    A['year'] = E.year.values[e]; tau = A.year.values - 2016.0
    xyz = get_body_barycentric('earth', Time(E.mjd.values, format='mjd', scale='utc')).xyz.to_value('AU')   # (3, n_exp)
    ra_r, de_r = np.radians(S.ra_seed.values[s]), np.radians(S.dec_seed.values[s]); X, Y, Z = xyz[:, e]
    plx_a = X * np.sin(ra_r) - Y * np.cos(ra_r); plx_d = X * np.cos(ra_r) * np.sin(de_r) + Y * np.sin(ra_r) * np.sin(de_r) - Z * np.cos(de_r)
    col = S.dcr_colour.values[s]; Bm = E[[f'dcr_b{i}' for i in range(len(C2.KN))]].to_numpy()[e]; q = E.dcr_q.values[e]; kp = E.dcr_kp.values[e]
    KN = C2.KN; cc = np.clip(col, KN[0], KN[-1]); H = C2.hat(cc); p_ = (H * Bm).sum(1); s_ = kp * (cc - C2.C0)
    sq, cq = np.sin(q), np.cos(q)
    cx0, cy0 = p_ * sq + s_ * cq, p_ * cq - s_ * sq
    jseg = np.clip(np.searchsorted(KN, col, side='right') - 1, 0, len(KN) - 2); ins = (col > KN[0]) & (col < KN[-1]); ii = np.arange(len(col))
    dp = np.where(ins, (Bm[ii, jseg + 1] - Bm[ii, jseg]) / (KN[jseg + 1] - KN[jseg]), 0.0); ds = np.where(ins, kp, 0.0)
    jx, jy = dp * sq + ds * cq, dp * cq - ds * sq
    cosd = np.cos(np.radians(S.dec_seed.values[s]))
    y = np.c_[(A.ra.values - S.ra_seed.values[s]) * cosd * MAS + cx0, (A.dec.values - S.dec_seed.values[s]) * MAS + cy0]
    # Delta-DCR design (sign -1): along parallactic the hat functions of the free knots, perpendicular the slope
    Hf = np.delete(H, C2.I0, axis=1)
    Dd = np.zeros((len(A), 2, Hf.shape[1] + 1), np.float32)
    Dd[:, 0, :-1] = -Hf * sq[:, None]; Dd[:, 1, :-1] = -Hf * cq[:, None]
    Dd[:, 0, -1] = -(cc - C2.C0) * cq; Dd[:, 1, -1] = (cc - C2.C0) * sq
    # CCD-exposure blocks and normalised coordinates
    key = A.e.values.astype(np.int64) * 100 + A.ccd.values
    bk, binv = np.unique(key, return_inverse=True)
    xmin = np.full(len(bk), np.inf); xmax = np.full(len(bk), -np.inf); ymin = xmin.copy(); ymax = xmax.copy()
    np.minimum.at(xmin, binv, A.xi.values); np.maximum.at(xmax, binv, A.xi.values); np.minimum.at(ymin, binv, A.eta.values); np.maximum.at(ymax, binv, A.eta.values)
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2; hs = np.maximum((xmax - xmin) / 2, (ymax - ymin) / 2) + 1e-6
    u = (A.xi.values - xc[binv]) / hs[binv]; v = (A.eta.values - yc[binv]) / hs[binv]
    Bl = pd.DataFrame(dict(blk=np.arange(len(bk)), e=bk // 100, ccd=bk % 100, xc=xc, yc=yc, hs=hs, n_det=np.bincount(binv),
                           floor_qa2=pd.Series(A.fl2.values).groupby(binv).first().values, fitvar_qa=pd.Series(A.fv2.values).groupby(binv).first().values))
    ptr = np.r_[0, np.cumsum(np.bincount(s, minlength=len(S)))]
    for _c in ('cmxx', 'cmyy', 'cmxy', 'fl2', 'fv2', 'mag', 'snr', 'spread'):
        if A[_c].dtype == object: raise TypeError(f'dets.npz: column {_c} has object dtype (would need pickle to load)')
    np.savez(OUT / 'dets.npz', ptr=ptr, star=s.astype(np.int32), e=e.astype(np.int32), blk=binv.astype(np.int32), y=y,
             cm=np.c_[A.cmxx.values, A.cmyy.values, A.cmxy.values], fl2=A.fl2.values, fv2=A.fv2.values, tau=tau, plx=np.c_[plx_a, plx_d],
             j=np.c_[jx, jy], u=u.astype(np.float32), v=v.astype(np.float32), D=Dd, mag=A.mag.values.astype(np.float32),
             snr=A.snr.values.astype(np.float32), spread=A.spread.values.astype(np.float32))
    S.to_parquet(OUT / 'stars.parquet', index=False); E.to_parquet(OUT / 'exposures.parquet', index=False); Bl.to_parquet(OUT / 'blocks.parquet', index=False)
    json.dump(dict(tag=TAG, p1c=P1C, core=[CORE_LO, CORE_HI], domain_hw=DOMAIN_HW, n_exp=len(E), n_det=len(A), n_star=len(S), n_blocks=len(bk),
                   n_ambiguous=int(len(bad)), dcr_fallback=dict(median=med, spread=spr), created=time.strftime('%F %T')),
              open(OUT / 'prep.json', 'w'), indent=1)
    log(f'wrote {OUT}: {len(A)} detections, {len(S)} stars, {len(bk)} CCD-exposure blocks, {len(E)} exposures ({time.time() - t0:.0f} s)')

if __name__ == '__main__':
    main()
