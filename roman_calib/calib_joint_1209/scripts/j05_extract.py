"""j05 (calib_joint_1209): per detector-exposure extraction of clean Roman detections for the joint calibration.

Input: roman/cal/SPLIT_{L_1209b,M_1209,Q_1209,P_1209}.csv; roles CAL and TEST only (HOLDOUT_1208 is never read here).
Per _cat.parquet (provenance pin checked first; hard error otherwise):
  clean = finite x_psf, y_psf, x_psf_err, y_psf_err; psf_flux > 0, S/N > 10; psf_flags == 0; not is_extended;
          image_flags & IMG_BAD == 0 (s02 v2: JUMP_DET and WARM allowed); WFI07 central hole masked (union over filters of the
          low-density 16x16 bins of calib_dev/.../diag_wfi07_1209/summary.json);
  kept  = clean AND (sky cell of 2" kept by a deterministic hash at the set's fraction FRAC  OR  within 0.5" of any Gaia DR4 cone
          source (cone positions at 2017.5; reference candidates are never subsampled)).
Columns: pixel x, y (x_psf, y_psf, 0-based), errors, mag (AB = -2.5 log10 psf_flux[nJy] + 31.4), mag_err, S/N, nn_distance, flags,
  pixel phase, pipeline sky (wcs_l2), and the STATIC BASELINE focal-plane coordinates: one fixed detector -> v2v3 transform per SCA
  taken from a reference _wcs.asdf of the BAM-0012 group (distortion files as pinned for Q / M / P / M13 E2), used for EVERY
  exposure (incl. M13 E1, whose own distortion files differ: its offsets are fitted as reference-file delta terms), then gnomonic
  about the fixed WFI V-frame centre -> (fx, fy) in arcsec on the V sphere.
Exposure header (one row per detector-exposure): mid time (UTC mjd, TCB jyear), observer barycentric position (AU, s02 rule),
  tangent point = pipeline WCS image of the SCA centre (2043.5, 2043.5), V-frame of that centre, VA scale, pointing.
Writes extract/<set>/<dataset>.parquet + extract/<set>_hdr.parquet; never overwrites (per-file skip if present)."""
import os, sys, json, time, zlib, glob, traceback
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
SPLITS = {'L': 'SPLIT_L_1209b.csv', 'M': 'SPLIT_M_1209.csv', 'Q': 'SPLIT_Q_1209.csv', 'P': 'SPLIT_P_1209.csv'}
DIRS = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Q': 'LMC_Q_astrom', 'P': 'stdstars_P'}
FRAC = {'L': 1.0, 'M': 0.25, 'Q': 0.07, 'P': 1.0}
IMG_BAD = 0xFFFFFFFF & ~(4 | 4096)
AU_KM = 1.495978707e8
CEN = 2043.5
REF_DS = 'r0100601001001002001_0001_wfi{:02d}_f062'      # Q exposure 1 (BAM 0012): baseline detector -> v2v3 per SCA
WFI07 = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_dev/LMC_Q_dr4_xmatch_1208/diag_wfi07_1209/summary.json')
COLS = ['x_psf', 'y_psf', 'x_psf_err', 'y_psf_err', 'psf_flux', 'psf_flux_err', 'psf_flags', 'image_flags', 'is_extended', 'nn_distance',
        'sharpness', 'roundness1', 'psf_gof', 'fwhm', 'label']
GAIA = {}            # set -> (KD tree on unit vectors) of Gaia cone sources
_BASE = {}


def wfi07_bad():
    S = json.load(open(WFI07)); b = set()
    for r in S:
        if r['det'] == 7:
            b |= {tuple(x) for x in r['low_bins']}
    return b


BAD07 = None
E16 = np.linspace(-0.5, 4087.5, 17)


def baseline(det):
    """fixed detector -> v2v3 (arcsec) of SCA det from the reference file; cached per worker."""
    import asdf
    if det not in _BASE:
        ds = REF_DS.format(det)
        p = CAL / 'LMC_Q_astrom' / 'mastDownload' / 'Roman' / ds / f'{ds}_wcs.asdf'
        with asdf.open(str(p), lazy_load=False) as af:
            w = af['roman']['wcs_l2']; m = af['roman']['meta']
            if m['instrument']['detector'] != f'WFI{det:02d}':
                raise SystemExit(f'reference file detector mismatch {p}')
            _BASE[det] = (w.get_transform('detector', 'v2v3'), str(m.get('ref_file', {}).get('distortion', 'see_cat_metadata')))
    return _BASE[det]


V0 = (None, None)


def vframe_centre():
    v2s, v3s = [], []
    for d in range(1, 19):
        t, _ = baseline(d); a, b = t(CEN, CEN); v2s.append(a); v3s.append(b)
    return float(np.mean(v2s)), float(np.mean(v3s))


def gnom(lon, lat, lon0, lat0):
    lon, lat, a0, d0 = map(np.radians, (lon, lat, lon0, lat0))
    c = np.sin(d0) * np.sin(lat) + np.cos(d0) * np.cos(lat) * np.cos(lon - a0)
    x = np.cos(lat) * np.sin(lon - a0) / c
    y = (np.cos(d0) * np.sin(lat) - np.sin(d0) * np.cos(lat) * np.cos(lon - a0)) / c
    return np.degrees(x), np.degrees(y)


def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def gaia_tree(field_cone):
    from scipy.spatial import cKDTree
    G = pd.read_csv(field_cone, usecols=['ra', 'dec'])
    Q = sorted(Path(field_cone).parent.glob('*_q02pf.parquet'))
    if Q:
        G = pd.concat([G, pd.read_parquet(Q[0], columns=['ra', 'dec'])])
    return cKDTree(unit(G.ra.to_numpy(), G.dec.to_numpy()))


def cone_of(s, pfield):
    f = {'L': 'roman_M13', 'M': 'roman_LMC_QM', 'Q': 'roman_LMC_QM'}.get(s) or f'roman_{pfield.split("_")[0]}'
    c = sorted((RUN / 'gaia' / f / 'Gaia_dr4').glob('*_G0.0_gaia.csv'))
    if len(c) != 1:
        raise SystemExit(f'{f}: Gaia cone missing (no fallback): {c}')
    return str(c[0])


def process(a):
    s, row = a
    import asdf
    ds = row['dataset']; out = RUN / 'extract' / s / f'{ds}.parquet'
    if out.exists():
        return None, 'exists'
    d = CAL / DIRS[s] / 'mastDownload' / 'Roman' / ds
    check_catalog(d / f'{ds}_cat.parquet')
    det = int(row['detector'][3:])
    with asdf.open(str(d / f'{ds}_wcs.asdf'), lazy_load=False) as af:
        w = af['roman']['wcs_l2']; m = af['roman']['meta']
        t0, t1 = m['exposure']['start_time'], m['exposure']['end_time']; tm = t0 + (t1 - t0) / 2
        e = m['ephemeris']
        pos = np.array([e['spatial_x'], e['spatial_y'], e['spatial_z']]); vel = np.array([e['velocity_x'], e['velocity_y'], e['velocity_z']])
        obs = (pos + vel * (tm.mjd - e['time']) * 86400.0) / AU_KM
        cra, cdec = w(CEN, CEN)
        hdr = dict(set=s, dataset=ds, visit_id=row['visit_id'], exposure=int(row['exposure']), det=det, filt=row['filter'], role=row['role'],
                   pfield=row.get('pfield', '') or '', bam=row['bam'], distortion=row['distortion'], mjd_mid=float(tm.mjd),
                   t_tcb_jyear=float(tm.tcb.jyear), obs_x_au=obs[0], obs_y_au=obs[1], obs_z_au=obs[2], tan_ra=float(cra), tan_dec=float(cdec),
                   exptime=float(m['exposure']['exposure_time']), va_scale=float(m['velocity_aberration']['scale_factor']),
                   pa_v3=float(m['pointing']['pa_v3']), ra_v1=float(m['pointing']['ra_v1']), dec_v1=float(m['pointing']['dec_v1']),
                   ra_ref=float(m['wcsinfo']['ra_ref']), dec_ref=float(m['wcsinfo']['dec_ref']), roll_ref=float(m['wcsinfo']['roll_ref']),
                   v2_ref=float(m['wcsinfo']['v2_ref']), v3_ref=float(m['wcsinfo']['v3_ref']))
        C = pq.read_table(str(d / f'{ds}_cat.parquet'), columns=COLS).to_pandas()
        n_all = len(C)
        sn = C.psf_flux / C.psf_flux_err
        ok = (np.isfinite(C.x_psf) & np.isfinite(C.y_psf) & np.isfinite(C.x_psf_err) & np.isfinite(C.y_psf_err) & (C.psf_flux > 0) & (sn > 10)
              & (C.psf_flags == 0) & ~C.is_extended.astype(bool) & ((C.image_flags.astype(np.int64) & IMG_BAD) == 0)).to_numpy()
        if det == 7:
            ix = np.clip(np.digitize(C.x_psf.to_numpy(), E16) - 1, 0, 15); iy = np.clip(np.digitize(C.y_psf.to_numpy(), E16) - 1, 0, 15)
            hole = np.array([(a_, b_) in BAD07 for a_, b_ in zip(ix, iy)])
            hdr['n_wfi07_hole'] = int((ok & hole).sum()); ok = ok & ~hole
        C = C[ok].reset_index(drop=True)
        ra, de = w(C.x_psf.to_numpy(), C.y_psf.to_numpy())
    fin = np.isfinite(ra) & np.isfinite(de)
    C, ra, de = C[fin].reset_index(drop=True), ra[fin], de[fin]
    # keep: Gaia-near OR hashed 2" sky cell
    near = np.isfinite(GAIA[s].query(unit(ra, de), k=1, distance_upper_bound=np.radians(0.5 / 3600))[0])
    if FRAC[s] < 1:
        cx = np.floor(ra * np.cos(np.radians(de)) * 1800).astype(np.int64); cy = np.floor(de * 1800).astype(np.int64)
        h = (cx * 73856093 ^ cy * 19349663) % 1000003
        keep = near | (h < FRAC[s] * 1000003)
    else:
        keep = np.ones(len(C), bool)
    C, ra, de, near = C[keep].reset_index(drop=True), ra[keep], de[keep], near[keep]
    tb, _ = baseline(det)
    v2, v3 = tb(C.x_psf.to_numpy(), C.y_psf.to_numpy())
    fx, fy = gnom(v2 / 3600.0, v3 / 3600.0, V0[0] / 3600.0, V0[1] / 3600.0)
    O = pd.DataFrame(dict(src=C.label.to_numpy(), x=C.x_psf.to_numpy(), y=C.y_psf.to_numpy(), x_err=C.x_psf_err.to_numpy(), y_err=C.y_psf_err.to_numpy(),
                          mag=-2.5 * np.log10(C.psf_flux.to_numpy()) + 31.4, mag_err=1.0857 * (C.psf_flux_err / C.psf_flux).to_numpy(),
                          snr=(C.psf_flux / C.psf_flux_err).to_numpy(), nn=C.nn_distance.to_numpy(), sharp=C.sharpness.to_numpy(),
                          round1=C.roundness1.to_numpy(), gof=C.psf_gof.to_numpy(), fwhm=C.fwhm.to_numpy(),
                          jump=((C.image_flags.astype(np.int64) & 4) > 0).to_numpy(), ra_p=ra, dec_p=de,
                          fx=fx * 3600.0, fy=fy * 3600.0, gaia_near=near))
    O['phx'] = O.x - np.floor(O.x + 0.5); O['phy'] = O.y - np.floor(O.y + 0.5)
    for c in ('x', 'y', 'x_err', 'y_err', 'ra_p', 'dec_p', 'fx', 'fy'):
        O[c] = O[c].astype(np.float64)
    hdr.update(n_cat=n_all, n_clean=int(ok.sum()), n_kept=len(O), n_gaia_near=int(near.sum()))
    out.parent.mkdir(parents=True, exist_ok=True)
    O.to_parquet(out, index=False)
    return hdr, f'ok {len(O)}'


def _work(a):
    try:
        return process(a)
    except BaseException as ex:
        return None, 'ERROR ' + repr(ex)[:300] + ' ' + traceback.format_exc()[-500:]


def main():
    global BAD07, V0
    sets = sys.argv[1].split(',')
    nproc = int(os.environ.get('NPROC', 8))
    BAD07 = wfi07_bad()
    V0 = vframe_centre()
    print(f'{time.strftime("%F %T")} V-frame centre {V0}; WFI07 hole bins {len(BAD07)}; baseline distortion WFI01 {baseline(1)[1]}', flush=True)
    import multiprocessing as mp
    for s in sets:
        hp = RUN / 'extract' / f'{s}_hdr.parquet'
        if hp.exists():
            raise SystemExit(f'{hp} exists (never overwrite)')
        S = pd.read_csv(CAL / SPLITS[s], dtype={'visit_id': str}); S['pfield'] = S.pfield.astype(object).where(S.pfield.notna(), '')
        S = S[S.role.isin(['CAL', 'TEST'])]
        GAIA.clear()
        if s in ('L', 'M', 'Q'):
            GAIA[s] = gaia_tree(cone_of(s, ''))
            jobs = [(s, r) for r in S.to_dict('records')]
            hd = run(jobs, nproc, mp)
        else:
            hd = []
            for pf, g in S.groupby('pfield'):
                GAIA[s] = gaia_tree(cone_of(s, pf))
                hd += run([(s, r) for r in g.to_dict('records')], nproc, mp)
        H = pd.DataFrame(hd)
        H.to_parquet(hp, index=False)
        print(f'{time.strftime("%F %T")} {s}: {len(H)} detector-exposures, kept {H.n_kept.sum():,} of {H.n_clean.sum():,} clean', flush=True)


def run(jobs, nproc, mp):
    hd, nerr = [], 0; t0 = time.time()
    with mp.get_context('fork').Pool(nproc) as pool:
        for k, (h, msg) in enumerate(pool.imap_unordered(_work, jobs, chunksize=2), 1):
            if msg.startswith('ERROR'):
                nerr += 1; print(f'{time.strftime("%F %T")} {msg}', flush=True)
            if h:
                hd.append(h)
            if k % 100 == 0 or k == len(jobs):
                print(f'{time.strftime("%F %T")} [{k}/{len(jobs)}] errors {nerr} ({time.time() - t0:.0f} s)', flush=True)
    if nerr:
        raise SystemExit(f'{nerr} extraction errors (hard error)')
    if len(hd) != len(jobs):
        raise SystemExit(f'{len(jobs) - len(hd)} detector-exposures already extracted by an earlier run: header incomplete (start a new extract dir)')
    return hd


if __name__ == '__main__':
    main()
