#!/usr/bin/env python3
"""P1 of XY_CALIB_DESIGN.md (11-04): x, y-based extraction of the complete-detector DP2 downloads (full_det/<F>/).

Per field -> full_xy/<F>/:
  det.parquet   one row per clean DP2 source (same cuts as rubin_resid.load_sources: no sky sources, no invalidPsfFlag /
                centroid_flag_badError, finite positive errors, calibFlux > 0): visit, detector, band, sourceId, pixel x / y / xErr / yErr
                (THE astrometric data), mag / magerr (AB from calibFlux in nJy), point (extendedness == 0), and -- for the comparison
                tests T1 / T2 only, never as data -- DP2 ra / dec / raErr / decErr / ra_dec_Cov and calib_astrometry_used;
                gaia_row (index into gaia.parquet, -1 = none) + sol (5 / 2 / 0); obj (linked object, -1 = blend / chain)
  img.parquet   one row per (visit, detector): band, mjd, zenith distance, tan z, parallactic angle q (zenith direction in E/N),
                hour angle, boresight ra / dec / skyRotation / airmass (dp2.Visit), detector centre (VisitDetector), xSize / ySize,
                DP2 astromOffsetMean / Std, seeing, magLim, Earth barycentric XYZ [AU] (for parallax factors)
  obj.parquet   per object: Rubin colour c = g - i (rubin_colour.py rule: g - i, else r-i / r-z / g-r mapped on Rubin photometry only)
                with error and source, mean magnitudes per band, n_det, n_vis
  gaia.parquet  Gaia DR3 sources in the box, v3real3 corrected 5D + 5x5 (as cal1102 make_variant 'r3'), quality flags, sol
  meta.json
Gaia: bp3m.gaia_corrected.ensure_field (kernel v3 real3, n10, k_pos 'hst', L21) on full_det/<F>/Gaia, QSO anchors by legacy_anchors,
field modes by bp3m.gaia_modes.build_modes (as cal1102/gaiamodel/build_modes_r3.py).  Matching uses DP2 ra / dec at the exposure epoch
(position bookkeeping only; nearest within 0.25", one-to-one), Gaia propagated in full 5D from J2016.0 (MJD 57388.5; the cal1102
gaia_at used 57388.0, a 0.5 d / ~0.01 mas slip, fixed here).  Linking: friends-of-friends 0.2" on DP2 ra / dec (as link.py).
Usage: extract_xy.py <field> ...   (env BP3M_HOME, PYTHONPATH = bp3m checkout)"""
import sys, re, glob, json, math, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))          # ground_tools/rubin_xy (rubin_resid, gt_paths)
from gt_paths import data_root, lib_dir, guard_output
R = data_root('Rubin', 'LSST'); FD = R / 'full_det'; OUT = R / 'full_xy'   # read-only inputs ($GROUND_DATA_ROOT); writes are guarded
CAL = R / 'calib_explore'; LIB = lib_dir()
import rubin_resid as RR
MAS = 3.6e6; T2016 = 57388.5; MATCH = 0.25
PAT = re.compile(r'_ra(?P<ra>-?[\d.]+)_dec(?P<dec>[+-]?[\d.]+)_w(?P<w>[\d.]+)_h(?P<h>[\d.]+)_G0\.0_gaia\.csv$')
NM = ['ra', 'dec', 'parallax', 'pmra', 'pmdec']
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)
MODES_ERR = {}


def gaia_model(f):
    """v3real3 corrected table + field modes for full_det/<f>/Gaia (built once, reused)."""
    from bp3m import gaia_corrected as GC, gaia_modes as GM
    from bp3m.qso_allsky import ensure_table
    from bp3m.pipeline.download_gaia import find_qso_catalogs
    from bp3m.gaia_model import _sidecar
    g0 = Path(sorted(glob.glob(str(FD / f / 'Gaia' / '*_G0.0_gaia.csv')))[0])
    m = PAT.search(g0.name); ra, dec, w, h = (float(m[x]) for x in ('ra', 'dec', 'w', 'h'))
    an = GC.legacy_anchors(FD, f, ra, dec, w, h, lib_dir=LIB)
    cp = Path(GC.ensure_field(g0, an, ra, dec, w, h, 'v3real3'))
    stem = g0.name[:-len('_G0.0_gaia.csv')]; npz = cp.parent / f'{stem}_gaia_field_modes_v3real3.npz'
    if not npz.exists():
        anc = [a for a in sorted(cp.parent.glob('*_qso_anchors_v3real3.csv')) if _sidecar(a).get('source_csv') == _sidecar(cp).get('source_csv')]
        if len(anc) != 1: raise SystemExit(f'{f}: expected one v3real3 anchors file, found {anc}')
        hw, hh = w / 2, h / 2                                          # 11-06: w = RA-COORDINATE width of the ADQL BOX (was w / 2 / cos(dec))
        poly = np.array([[ra - hw, dec - hh], [ra + hw, dec - hh], [ra + hw, dec + hh], [ra - hw, dec + hh]])
        half_diag = 0.5 * math.hypot(w * math.cos(math.radians(dec)), h); r_q = round(half_diag + GM.QSO_NEAR_DEG + 0.05, 1)
        qp = GM.download_qso_sample(g0.parent, stem, ra, dec, None, radius_deg=r_q, qso_table=ensure_table(LIB))
        # 11-04 19:15: bulge fields (NGC 6558 first) have NO Gaia / Quaia QSO within QSO_NEAR_DEG, and build_modes refuses (by
        # design).  Extraction does not need the modes (they enter only in P4), so the refusal is RECORDED (meta field_modes = None,
        # field_modes_error) and P4 must refuse such a field until its frame-tie treatment is decided.  Never a silent substitute.
        try:
            GM.build_modes([g0], anc, qp, find_qso_catalogs(LIB).get('milliquas'), np.array([ra, dec]), half_diag, npz,
                           model='v3real3', footprints=[poly], pad_arcsec=60.0)
        except SystemExit as e:
            if 'no conditioning QSO' not in str(e): raise
            log(f'{f}: FIELD MODES NOT BUILT: {e}'); npz = None; MODES_ERR[f] = str(e)
    meta = json.loads(Path(str(cp) + '.json').read_text())
    if meta.get('model') != 'v3real3': raise SystemExit(f'{cp.name}: sidecar model {meta.get("model")}')
    T = pd.read_csv(cp, dtype={'source_id': np.int64}, low_memory=False)
    T['sol'] = np.where(np.isfinite(T.pmra) & np.isfinite(T.parallax), 5, 2)
    T['cal'] = (T.ruwe < 1.4) & (T.astrometric_excess_noise_sig < 2) & (T.sol == 5)
    return T, cp, npz


def c5(T):
    s = np.c_[[T[f'{n}_error'].to_numpy(float) for n in NM]].T; Rm = np.tile(np.eye(5), (len(T), 1, 1))
    for i in range(5):
        for j in range(i + 1, 5): Rm[:, i, j] = Rm[:, j, i] = np.nan_to_num(T[f'{NM[i]}_{NM[j]}_corr'].to_numpy(float))
    return Rm * s[:, :, None] * s[:, None, :]


def propagate(T, mjd, xyz):
    """5p: positions (deg) at mjd and 2x2 cov (mas^2, ra*, dec) from the 5x5; 2p: the 2016 position and its 2x2 (no PM / parallax)."""
    dt = (mjd - T2016) / 365.25; X, Y, Z = xyz
    a, d = np.radians(T.ra.values), np.radians(T.dec.values)
    Pa = X * np.sin(a) - Y * np.cos(a); Pd = X * np.cos(a) * np.sin(d) + Y * np.sin(a) * np.sin(d) - Z * np.cos(d)
    five = (T.sol.values == 5)
    pmra, pmdec, plx = (np.where(five, T[c].values, 0.0) for c in ('pmra', 'pmdec', 'parallax'))
    ra = T.ra.values + (pmra * dt + plx * Pa) / MAS / np.cos(d); dec = T.dec.values + (pmdec * dt + plx * Pd) / MAS
    C = c5(T); J = np.zeros((len(T), 2, 5)); J[:, 0, 0] = 1; J[:, 1, 1] = 1
    J[five, 0, 2] = Pa[five]; J[five, 1, 2] = Pd[five]; J[five, 0, 3] = dt; J[five, 1, 4] = dt
    C = np.nan_to_num(C); return ra, dec, np.einsum('nij,njk,nlk->nil', J, C, J)


def link(D):
    a, d = np.radians(D.ra.values), np.radians(D.dec.values); X = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    P = cKDTree(X).query_pairs(2 * np.sin(np.radians(0.2 / 3600) / 2), output_type='ndarray')
    n = len(D); nc, lab = connected_components(coo_matrix((np.ones(len(P), bool), (P[:, 0], P[:, 1])), shape=(n, n)), directed=False)
    img = pd.factorize(D.visit.astype(str) + ':' + D.detector.astype(str))[0]
    dup = pd.DataFrame(dict(lab=lab, img=img)).duplicated(['lab', 'img'], keep=False).values
    bad = np.zeros(nc, bool); bad[np.unique(lab[dup])] = True
    return np.where(bad[lab], -1, lab)


def colours(D):
    E = D[(D.obj >= 0) & D.point].assign(w=lambda d: 1 / np.clip(d.magerr, 0.005, None) ** 2)
    E['wm'] = E.w * E.mag
    A = E.groupby(['obj', 'band']).agg(wm=('wm', 'sum'), w=('w', 'sum')).reset_index(); A['m'] = A.wm / A.w; A['e'] = 1 / np.sqrt(A.w)
    M = A.pivot(index='obj', columns='band', values='m'); S = A.pivot(index='obj', columns='band', values='e')
    get = lambda b, X: X[b] if b in X else pd.Series(np.nan, index=X.index)
    # primary colour = g - i where the field has g (>= 100 objects with both); otherwise r - i (11-04: DP2 Reticulum II has only r, i,
    # z, y -- no g / u visits at all), otherwise i - z.  The fallbacks below map other pairs onto the primary, on Rubin photometry only.
    prim = next(((a_, b_) for a_, b_ in (('g', 'i'), ('r', 'i'), ('i', 'z')) if (np.isfinite(get(a_, M) - get(b_, M))).sum() >= 100), ('g', 'i'))
    c = get(prim[0], M) - get(prim[1], M); ce = np.hypot(get(prim[0], S), get(prim[1], S))
    src = pd.Series(np.where(np.isfinite(c), f'{prim[0]}-{prim[1]}', ''), index=M.index)
    for a_, b_ in [p_ for p_ in (('r', 'i'), ('r', 'z'), ('g', 'r'), ('i', 'z'), ('i', 'y')) if p_ != prim]:
        x = get(a_, M) - get(b_, M); xe = np.hypot(get(a_, S), get(b_, S)); both = np.isfinite(x) & np.isfinite(c) & (np.abs(x) < 4) & (ce < 0.05)
        if both.sum() < 100: continue
        p = np.polyfit(x[both], c[both], 2); res = c[both] - np.polyval(p, x[both]); scat = 1.4826 * np.median(np.abs(res - np.median(res)))
        fill = np.isfinite(x) & ~np.isfinite(c)
        c[fill] = np.polyval(p, x[fill]); ce[fill] = np.hypot(np.abs(np.polyval(np.polyder(p), x[fill])) * xe[fill], scat); src[fill] = f'{a_}-{b_}'
    O = M.add_prefix('m_'); O['c'] = c; O['c_err'] = ce; O['c_src'] = src; O.attrs['primary_colour'] = f'{prim[0]}-{prim[1]}'
    O['n_det'] = E.groupby('obj').size(); O['n_vis'] = E.groupby('obj').visit.nunique()
    return O.reset_index()


def run(f):
    t0 = time.time(); od = guard_output(OUT / f); od.mkdir(parents=True, exist_ok=True)
    if not (FD / f / 'query.json').exists() or not (FD / f / 'Gaia' / '.done').exists():
        raise SystemExit(f'{f}: complete-detector sources or Gaia not finished')
    G, cp, npz = gaia_model(f)
    S = pd.read_parquet(FD / f / 'source.parquet')
    S['band'] = S.band.astype(str).str.strip()
    ok = (~S.sky_source.astype(bool)) & (~S.invalidPsfFlag.astype(bool)) & (~S.centroid_flag_badError.astype(bool)) \
         & np.isfinite(S.xErr) & np.isfinite(S.yErr) & (S.xErr > 0) & (S.yErr > 0) & np.isfinite(S.raErr) & (S.raErr > 0) & (S.calibFlux > 0)
    n0 = len(S); S = S[ok].reset_index(drop=True)
    S['mag'] = -2.5 * np.log10(S.calibFlux) + 31.4; S['magerr'] = 1.0857 * S.calibFluxErr / S.calibFlux; S['point'] = (S.extendedness == 0)
    V = pd.read_parquet(FD / f / 'visit_detector.parquet').rename(columns={'visitId': 'visit'}); V['band'] = V.band.astype(str).str.strip()
    VIS = pd.read_parquet(R / 'dp2_targets' / 'visits.parquet').set_index('visit')
    miss = set(S.visit.unique()) - set(VIS.index)
    if miss: raise SystemExit(f'{f}: {len(miss)} visits missing from dp2_targets/visits.parquet')
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    imgs, gr = [], np.full(len(S), -1); keyi = S.groupby(['visit', 'detector']).indices
    Vi = V.set_index(['visit', 'detector'])
    gxyz_cache = {}
    for (vis, det), ix in keyi.items():
        v = Vi.loc[(vis, det)]; mjd = float(v.expMidptMJD)
        if vis not in gxyz_cache: gxyz_cache[vis] = get_body_barycentric('earth', Time(mjd, format='mjd', scale='tai')).xyz.to_value('AU')
        xyz = gxyz_cache[vis]
        ra0, de0 = float(v.ra), float(v.dec)
        sel = np.where((np.abs(G.dec.values - de0) < 0.25) & (np.abs(((G.ra.values - ra0 + 180) % 360 - 180) * np.cos(np.radians(de0))) < 0.25))[0]
        if len(sel):
            gra, gde, _ = propagate(G.iloc[sel], mjd, xyz)
            px, py = RR.gnom(gra, gde, ra0, de0); sx, sy = RR.gnom(S.ra.values[ix], S.dec.values[ix], ra0, de0)
            dd, jj = cKDTree(np.c_[px, py]).query(np.c_[sx, sy], distance_upper_bound=MATCH * 1e3)
            seen = set()
            for i in np.argsort(dd):
                if not np.isfinite(dd[i]): break
                if jj[i] in seen: continue
                seen.add(jj[i]); gr[ix[i]] = sel[jj[i]]
        q, ha = RR.parallactic(ra0, de0, mjd); vb = VIS.loc[vis]
        imgs.append(dict(visit=vis, detector=det, band=v.band, mjd=mjd, zd=float(v.zenithDistance), tanz=math.tan(math.radians(float(v.zenithDistance))),
                         q=q, ha_h=ha, det_ra=ra0, det_dec=de0, xSize=int(v.xSize), ySize=int(v.ySize), bore_ra=float(vb.ra), bore_dec=float(vb.dec),
                         sky_rot=float(vb.skyRotation), airmass=float(vb.airmass), seeing=float(v.seeing), magLim=float(v.magLim),
                         astromOffsetMean=float(v.astromOffsetMean), astromOffsetStd=float(v.astromOffsetStd),
                         earth_x=xyz[0], earth_y=xyz[1], earth_z=xyz[2], n_src=len(ix)))
    I = pd.DataFrame(imgs)
    S['gaia_row'] = gr; S['sol'] = np.where(gr >= 0, G.sol.values[np.clip(gr, 0, None)], 0)
    S['obj'] = link(S); O = colours(S)
    keep = ['visit', 'detector', 'band', 'sourceId', 'x', 'y', 'xErr', 'yErr', 'mag', 'magerr', 'point', 'extendedness', 'blendedness_abs',
            'ra', 'dec', 'raErr', 'decErr', 'ra_dec_Cov', 'calib_astrometry_used', 'gaia_row', 'sol', 'obj']
    S[[c for c in keep if c in S.columns]].to_parquet(od / 'det.parquet', index=False)
    I.to_parquet(od / 'img.parquet', index=False); O.to_parquet(od / 'obj.parquet', index=False); G.to_parquet(od / 'gaia.parquet', index=False)
    m = S.gaia_row >= 0
    meta = dict(field=f, created=time.strftime('%F %T'), n_rows_in=int(n0), n_clean=int(len(S)), n_point=int(S.point.sum()), n_images=int(len(I)),
                n_gaia_matched=int(m.sum()), n_gaia5_matched=int((S.sol == 5).sum()), n_gaia_cal_matched=int(G.cal.values[S.gaia_row[m]].sum()),
                n_obj=int(len(O)), n_obj_colour=int(np.isfinite(O.c).sum()), primary_colour=O.attrs.get('primary_colour'), gaia_table=str(cp), field_modes=(str(npz) if npz else None), field_modes_error=MODES_ERR.get(f),
                note='x, y are the data; DP2 ra / dec only for matching / linking bookkeeping and tests T1 / T2')
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1)
    log(f'{f}: {meta["n_clean"]:,} clean ({meta["n_point"]:,} point) of {n0:,}; {len(I)} images; Gaia matched {meta["n_gaia_matched"]:,} '
        f'(5p {meta["n_gaia5_matched"]:,}, cal {meta["n_gaia_cal_matched"]:,}); {len(O):,} objects ({meta["n_obj_colour"]:,} with a colour) '
        f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]:
        run(f)
