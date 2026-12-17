"""store7 (12-17): store6 + fix of the store5 SyntaxError (stray ';' before SPRI).
store6 (12-17): the mirror fills only 6p ids never requested (the production request rule; non-6p unrequested ids stay unrequested).
store5 (12-16): no hard-coded path (vendored d4kin_common.py + corrupt_G_rule.json; the archive only from GAIA_DR4_ROOT).
store3 (12-16) copy of d4kin_1208/scripts/build_d4kin_v2d.py.  store1 changes: BASE path; spur index dir from env BP3M_STORE_SPUR_INDEX.
store3: spurious_signal = the TAP downloads (local index + --spur-extra files) for every target ever REQUESTED (exactly the values every
existing d4kin sidecar has), and the LOCAL DR4 SpuriousSignal mirror (Globus 12-12, GAIA_DR4_ROOT) for every target never requested --
no TAP call, no 'not requested' rows.  The mirror stores astro_scanangle_sig35 as float32 (TAP: float64, up to ~5e-8 relative apart),
so requested ids keep their TAP values; the mirror only fills new ids.
build_d4kin_v2c.py = build_d4kin_v2b.py + RA-wrap fix in crowd_job (12-09): the RA pre-cut window [min-m/cosd, max+m/cosd] was not
wrapped, so a job whose targets all lie on one side of RA = 0 dropped gaia_source points just across 0/360 (n10 too small, d_nn too large
or NaN).  Found by the dr4extra.n10 cross-check on tucana_4 (3 of 20,951 rows; count_n10_dr4.py reference correct).  Fix: if the window
crosses 0 or 360, no RA cut (dec band only), as for the existing ptp > 180 case.  Everything else identical to v2b.
--- v2b header ---
build_d4kin_v2b.py = build_d4kin_v2.py + BATCH mode (rollout 12-09): many tables in ONE process (imports, mirror region index,
spur index and --spur-extra downloads loaded once; one worker Pool).  Per-table logic, columns, definitions_version and hard errors are
UNCHANGED (a table's hard error is logged as FAIL and the batch goes on with the next table).
  build_d4kin_v2b.py batch LIST.tsv [--procs N] [--spur-extra DIR ...]   LIST lines: cache<TAB>X_gaia.csv  |  table<TAB>T.parquet<TAB>OUT.parquet
--- build_d4kin_v2.py header ---
build_d4kin_v2.py  (BP3M d4kin 12-08 v2 = build_d4kin.py + the coordinator's follow-up from the Gaia session's answers, 12-08 evening)
v2 changes: + astro_pipeline, quality_flag, tentative_parallax_bias (all_source_astrometry); d4k_eligible = astrometric_params 95 & astro_pipeline 3 &
quality_flag 0 & NOT corrupt_G; d4k derived columns (n10, d_nn, scan_sig35, scan_nots, pc_bs_*, C_flux) only on 6p rows (NaN on 2p rows: "2p rows get no
d4k columns"); corrupt_G kept on every row (a flag); scan columns REQUIRED on every 6p row (hard error if a 6p id was never requested from
spurious_signal); extra spurious_signal downloads via --spur-extra DIR (request_ids.npy + rows.parquet + done.json); n10_out_of_domain = n10 > 137,
n10_low_conf = 80 <= n10 <= 137 (6p rows; False elsewhere).  Output names: <stem>_gaia_d4kin_v2.parquet (cache mode).
--- v1 header ---
build_d4kin.py  (BP3M main session fork, 12-08; definitions "pre-manifest 12-08", before freeze_d4k_0.9_provisional)

Per-source Gaia DR4 inputs of the Gaia team's d4k systematics model, as a SIDECAR of a BP3M DR4 reference table.

  build_d4kin.py cache  <...>_gaia.csv  [--procs N]        -> <same stem>_gaia_d4kin.parquet + .json (next to the cache)
       rows = cone CSV source_ids  U  <stem>_gaia_q02pf.parquet source_ids (= the row set of <stem>_gaia_dr4extra.parquet; checked)
  build_d4kin.py table  T.parquet  OUT.parquet [--procs N]  -> OUT.parquet + OUT.json  (e.g. the Roman LMC_Q DR4 cone)
       rows = every source_id of T

Columns (all from the local DR4 mirror GAIA_DR4_ROOT by source_id, nothing taken from the cache files; the cache columns are only CROSS-CHECKED):
  A. all_source_astrometry: ra, dec, parallax, pmra, pmdec, *_error, 10 *_corr, astrometric_params, pseudocolour(_error),
     {parallax,pmra,pmdec}_pseudocolour_corr, nu_eff_used_in_astrometry, visibility_periods_used, ruwe, ipd_frac_multi_peak,
     ipd_gof_harmonic_amplitude, ipd_gof_harmonic_phase, raw_g_mean_mag        (a target without a row: HARD ERROR)
     all_source_photometry: phot_g_mean_mag, phot_{g,bp,rp}_mean_flux, bp_rp  (a target without a row: NaN + has_phot_row False, LISTED)
     spurious_signal: the local index of the pop_fit session's TAP downloads (build_spur_index.py) + --spur-extra downloads for
        requested sources; store3: the LOCAL mirror table for every other target (store6: every other 6p target only):
        astro_n_obs, astro_scanangle_sig35
  B. derived
     n10        OTHER gaia_source rows within 10" (any solution type, no mag limit), self removed by source_id; every mirror region the 10" discs
                touch is read (target pixel + its 8 level-12 neighbours; pixels ~52" > 10"), positions then cut to the job's target box + 10.5"
                (drops only points farther than 10" from every target).  Counting expression copied from systematics_dr4/count_n10_dr4.py one().
     d_nn       arcsec to the nearest OTHER gaia_source row within 10", NaN if none (expression copied from systematics_dr4/nn_dist_dr4.py one()).
                Loader / unit vectors / chord: imported from count_n10_dr4.py.  Verified identical to both reference scripts by verify_crowding.py.
     scan_sig35 = astro_scanangle_sig35 (NaN if not filled); scan_nots = 1 if no spurious_signal row, or astro_n_obs null or < 15, else 0.
                A source never REQUESTED from spurious_signal: scan_sig35 = NaN, scan_nots = NaN (UNAVAILABLE, listed; no default).
                HARD ERROR: sig35 filled on a scan_nots = 1 row.
     pc_bs_{plx,pmra,pmdec} = -rho(x, pseudocolour) * sigma_x * pseudocolour_error / 0.085^2 if astrometric_params == 95, else 0
                (a 6p row with a non-finite rho / sigma / pseudocolour_error: NaN, listed)
     corrupt_G  = |phot_g_mean_mag - raw_g_mean_mag| > cut_mag, or G non-finite or outside g_range  (systematics_dr4/run_d4h_v2/corrupt_G_rule.json)
                FLAG only; such sources are dropped downstream; raw G is never used as a magnitude.
     C_flux     = (phot_bp_mean_flux + phot_rp_mean_flux) / phot_g_mean_flux
  Availability flags / lists: no photometry row; not requested from spurious_signal; 6p with non-finite pseudocolour; non-finite ipd_gof_harmonic_phase;
  6p with non-finite pc_bs.  Written to <out>.unavailable.csv (source_id, reason) when non-empty, counted in the .json.
Hard errors: id integrity (int64, unique, all % 128 == 0), missing astrometry row, sig35 on nots, an existing output, mirror region missing,
cache cross-check mismatch (NaN pattern or |rel diff| > 2e-6 on the shared columns), q02pf / dr4extra row sets inconsistent."""
import os, sys, json, time, glob, hashlib, resource, argparse, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, healpy as hp
from multiprocessing import Pool
from contextlib import nullcontext
from scipy.spatial import cKDTree
sys.dont_write_bytecode = True
# store5: no hard-coded path; the local archive comes only from the caller's GAIA_DR4_ROOT (--gaia_data_path), checked in main()
import d4kin_common as C                                    # vendored: loader, uvec, CHORD, NS12, G4 (bp3m.gaia_dr4_local)
G4 = C.G4
HERE = os.path.dirname(os.path.abspath(__file__))
SPUR = os.environ.get('BP3M_STORE_SPUR_INDEX')   # store4: the PINNED TAP index subset (gaia_store_build.spur_subset) or None: every target from the mirror
RULE = os.path.join(HERE, 'corrupt_G_rule.json')   # vendored copy (run_d4h_v2/corrupt_G_rule.json)
SPRI = 0.085; DEFS = 'pre-manifest 12-08 v2 (coordinator follow-up: main-AGIS 6p only, eligibility + n10 domain flags)'
R10 = C.R10; MARGIN = R10 * 1.05
ASA = ['source_id', 'ra', 'dec', 'ra_error', 'dec_error', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error',
       'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr',
       'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr', 'astrometric_params', 'pseudocolour', 'pseudocolour_error',
       'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr', 'pmdec_pseudocolour_corr', 'nu_eff_used_in_astrometry',
       'visibility_periods_used', 'ruwe', 'ipd_frac_multi_peak', 'ipd_gof_harmonic_amplitude', 'ipd_gof_harmonic_phase', 'raw_g_mean_mag', 'astro_pipeline', 'quality_flag', 'tentative_parallax_bias']
PHO = ['source_id', 'phot_g_mean_mag', 'phot_bp_mean_flux', 'phot_rp_mean_flux', 'phot_g_mean_flux', 'bp_rp']
t0 = time.time()
def say(s): print(f'[{time.strftime("%H:%M:%S")} +{time.time() - t0:6.0f}s] {s}', flush=True)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def ids_ok(s, what):
    s = np.asarray(s)
    if s.dtype != np.int64 or len(s) == 0 or len(np.unique(s)) != len(s) or not (s % 128 == 0).all() or s.min() <= 0: raise SystemExit(f'{what}: id integrity')


# ---------------------------------------------------------------------------------------------------------------- mirror fetch by id
def fetch_region(job):
    """rows of `table` for the targets whose source_id falls in mirror region `reg` (one read of the region's files)."""
    table, cols, reg, ids = job
    parts = []
    vs = pa.array(ids)
    for f in G4.files_in_regions(table, [reg]):
        t = pq.read_table(f, columns=cols)
        parts.append(t.filter(pc.is_in(t['source_id'], value_set=vs)))
    t = pa.concat_tables(parts)
    return t.to_pandas()


def fetch(table, cols, sid, regs, P):
    G4.require_columns(table, cols)
    rid = G4.region_of_ids(sid, regs)
    jobs = [(table, cols, r, sid[rid == r]) for r in np.unique(rid)]
    R = pd.concat(list(P.imap_unordered(fetch_region, jobs)), ignore_index=True)
    if R.source_id.dtype != np.int64 or R.source_id.duplicated().any() or not R.source_id.isin(sid).all(): raise SystemExit(f'{table}: mirror reply id integrity')
    return R.set_index('source_id').reindex(sid), int(len(R)), len(jobs), np.isin(sid, R.source_id.to_numpy())


# ---------------------------------------------------------------------------------------------------------------- crowding (n10, d_nn)
def crowd_job(job):
    reg, tid, tra, tdec, touched = job
    m = MARGIN; cosd = max(np.cos(np.radians(min(89.0, np.max(np.abs(tdec)) + m))), 1e-3)
    wrap = (np.ptp(tra) > 180) or np.max(np.abs(tdec)) + m > 89.0
    wrap = wrap or (tra.min() - m / cosd < 0.0) or (tra.max() + m / cosd > 360.0)   # v2c: RA window crossing 0/360 -> no RA cut (dec band only)
    lo_ra, hi_ra, lo_de, hi_de = tra.min() - m / cosd, tra.max() + m / cosd, tdec.min() - m, tdec.max() + m
    ids, ra, dec = [], [], []
    for r in touched:
        a, b, c = C.load('gaia_source', r)
        k = (c >= lo_de) & (c <= hi_de)
        if not wrap: k &= (b >= lo_ra) & (b <= hi_ra)
        ids.append(a[k]); ra.append(b[k]); dec.append(c[k])
    ids = np.concatenate(ids); X = C.uvec(np.concatenate(ra), np.concatenate(dec)); nload = len(ids)
    if nload == 0:                      # v2d (12-13): no gaia_source row within the window -> no neighbour: n10 = 0, d_nn = NaN
        return tid, np.zeros(len(tid), np.int64), np.full(len(tid), np.nan), 0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if len(np.unique(ids)) != len(ids): raise RuntimeError(f'gaia_source region {reg}+: duplicate source_id among touched regions')
    T = cKDTree(X); Y = C.uvec(tra, tdec)
    # n10: count_n10_dr4.py one() verbatim
    n = T.query_ball_point(Y, C.CHORD, return_length=True).astype(np.int64)
    n -= np.isin(tid, ids).astype(np.int64)
    # d_nn: nn_dist_dr4.py one() verbatim
    d, j = T.query(Y, k=3, distance_upper_bound=C.CHORD)
    j = np.where(np.isfinite(d), j, 0); other = np.isfinite(d) & (ids[j] != tid[:, None])
    dd = np.where(other, d, np.inf).min(1); dnn = np.where(np.isfinite(dd), 2 * np.degrees(np.arcsin(np.minimum(dd / 2, 1.0))) * 3600, np.nan)
    return tid, n, dnn, nload, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def crowding(sid, ra, dec, regs, P, chunk=400000):
    pos_reg = G4.region_of_ids(hp.ang2pix(C.NS12, ra, dec, nest=True, lonlat=True).astype(np.int64) << 35, regs)
    jobs = []
    for reg in sorted(set(pos_reg)):
        jj = np.flatnonzero(pos_reg == reg)
        pix = np.unique(hp.ang2pix(C.NS12, ra[jj], dec[jj], nest=True, lonlat=True).astype(np.int64))
        nb = hp.get_all_neighbours(C.NS12, pix, nest=True).ravel()
        allp = np.unique(np.concatenate([pix, nb[nb >= 0]])).astype(np.int64)
        touched = sorted(set(G4.region_of_ids(allp << 35, regs)))
        for k in range(0, len(jj), chunk):                    # big regions (LMC): split targets; each piece still sees every point within 10"
            j = jj[k:k + chunk]; jobs.append((reg, sid[j], ra[j], dec[j], touched))
    I, Nn, Dd, nl, rss = [], [], [], 0, 0
    for tid, n, dnn, nload, mx in P.imap_unordered(crowd_job, jobs):
        I.append(tid); Nn.append(n); Dd.append(dnn); nl += nload; rss = max(rss, mx)
    I = np.concatenate(I); o = np.argsort(I)
    if len(I) != len(sid) or not np.array_equal(I[o], sid): raise SystemExit('crowding output does not cover the targets exactly')
    n10 = np.concatenate(Nn)[o]; dnn = np.concatenate(Dd)[o]          # sid is sorted
    return n10, dnn, dict(n_jobs=len(jobs), n_regions_pos=int(len(set(pos_reg))), n_gaia_source_loaded=int(nl), worker_maxrss_mb=round(rss / 1024, 1))


# ---------------------------------------------------------------------------------------------------------------- main
_SPUR, _SX = {}, {}
def _spur():
    if not _SPUR:
        for f in ('requested_ids', 'rows_source_id', 'rows_astro_n_obs', 'rows_sig35'):
            _SPUR[f] = np.load(os.path.join(SPUR, f + '.npy')) if SPUR else np.zeros(0, np.float64 if f in ('rows_astro_n_obs', 'rows_sig35') else np.int64)
    return _SPUR


def _extra(d, req):
    if d not in _SX:
        dj = json.load(open(os.path.join(d, 'done.json'))); rq = np.load(os.path.join(d, 'request_ids.npy')); Rx = pd.read_parquet(os.path.join(d, 'rows.parquet'), columns=['source_id', 'astro_n_obs', 'astro_scanangle_sig35'])
        if dj['n_ids'] != len(rq) or dj['n_rows'] != len(Rx) or Rx.source_id.duplicated().any() or not np.isin(Rx.source_id.to_numpy(), rq).all(): raise SystemExit(f'{d}: extra download integrity')
        ov = np.isin(rq, req)
        if ov.any(): raise SystemExit(f'{d}: {int(ov.sum())} ids already in the base index (overlapping requests)')
        rj = os.path.join(d, 'request.json'); _SX[d] = (dj, rq, Rx.set_index('source_id'), sha(rj) if os.path.exists(rj) else None)
    return _SX[d]


def main(argv=None, P0=None):
    global t0; t0 = time.time()
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['cache', 'table']); ap.add_argument('inp'); ap.add_argument('out', nargs='?')
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--spur-extra', nargs='*', default=[]); A = ap.parse_args(argv)
    INP = os.path.abspath(A.inp)
    if not os.environ.get('GAIA_DR4_ROOT'):
        raise SystemExit('d4kin builder: needs the local Gaia DR4 archive (GAIA_DR4_ROOT = --gaia_data_path); server mode for the d4k '
                         'inputs is not implemented yet -- refused, never a silent local default')
    if A.mode == 'cache':
        if not INP.endswith('_gaia.csv'): raise SystemExit('cache mode needs the <stem>_gaia.csv cone')
        stem = INP[:-len('.csv')]; OUT = stem + '_d4kin_v2.parquet'
    else:
        if not A.out: raise SystemExit('table mode needs OUT.parquet')
        OUT = os.path.abspath(A.out)
    OJ, OU = OUT[:-len('.parquet')] + '.json', OUT[:-len('.parquet')] + '.unavailable.csv'
    for f in (OUT, OJ, OU, OUT + '.part'):
        if os.path.exists(f): raise SystemExit(f'{f} exists (never overwrite)')
    rule = json.load(open(RULE)); CUT = float(rule['cut_mag']); GR = [float(v) for v in rule['g_range']]
    meta = dict(definitions_version=DEFS, mode=A.mode, input=INP, output=OUT, script=os.path.abspath(__file__), script_sha256=sha(os.path.abspath(__file__)),
                imported_reference=os.path.join(HERE, 'd4kin_common.py'), imported_reference_sha256=sha(os.path.join(HERE, 'd4kin_common.py')),
                vendored_from='pop_fit_review/dr4_online/systematics_dr4/count_n10_dr4.py (n10) + nn_dist_dr4.py (d_nn, verbatim in crowd_job)',
                gaia_dr4_local=os.path.abspath(G4.__file__), mirror_root=os.environ['GAIA_DR4_ROOT'],
                corrupt_G_rule=RULE, corrupt_G_rule_sha256=sha(RULE), spur_index=SPUR,
                spur_index_sha256=({f: sha(os.path.join(SPUR, f)) for f in ('index.json',)} if SPUR else None), spur_index_files=['requested_ids.npy', 'rows_source_id.npy', 'rows_astro_n_obs.npy', 'rows_sig35.npy'], procs=A.procs, started=time.strftime('%F %T'))
    # ---- targets
    xc = {}
    if A.mode == 'cache':
        Cc = pd.read_csv(INP, dtype={'source_id': np.int64}, usecols=lambda c: c in {'source_id', 'ra', 'dec', 'parallax', 'pmra', 'pmdec', 'parallax_error', 'pmra_error', 'pseudocolour',
                         'pseudocolour_error', 'astrometric_params', 'ruwe', 'raw_g_mean_mag', 'gmag', 'phot_g_mean_flux', 'phot_bp_mean_flux', 'bp_rp', 'visibility_periods_used', 'ipd_frac_multi_peak'})
        ids_ok(Cc.source_id.to_numpy(), 'cone CSV')
        fq = stem + '_q02pf.parquet'; Qp = pd.read_parquet(fq, columns=['source_id', 'parallax', 'pseudocolour', 'raw_g_mean_mag', 'gmag']) if os.path.exists(fq) else None
        if Qp is not None:
            ids_ok(Qp.source_id.to_numpy(), 'q02pf')
            if np.isin(Qp.source_id, Cc.source_id).any(): raise SystemExit('q02pf rows overlap the cone CSV')
        sid = np.sort(np.concatenate([Cc.source_id.to_numpy(), Qp.source_id.to_numpy() if Qp is not None else np.zeros(0, np.int64)]))
        fx = stem + '_dr4extra.parquet'
        if os.path.exists(fx):
            Xe = pd.read_parquet(fx, columns=['source_id', 'n10', 'ipd_gof_harmonic_phase']); ids_ok(Xe.source_id.to_numpy(), 'dr4extra')
            if set(Xe.source_id.tolist()) != set(sid.tolist()): raise SystemExit('dr4extra row set != cone CSV U q02pf')
        else: Xe = None
        meta.update(n_cone_csv=int(len(Cc)), n_q02pf=int(len(Qp)) if Qp is not None else 0, dr4extra=fx if Xe is not None else None)
    else:
        sid = np.sort(pq.read_table(INP, columns=['source_id']).column(0).to_numpy()); ids_ok(sid, 'table')
        Cc = Qp = Xe = None
    N = len(sid); ids_ok(sid, 'targets'); say(f'{N:,} targets')
    regs = G4.same_regions(['gaia_source', 'all_source_astrometry', 'all_source_photometry'])
    with (nullcontext(P0) if P0 is not None else Pool(A.procs)) as P:
        Ma, nrows_a, nreg, _ = fetch('all_source_astrometry', ASA, sid, regs, P)
        if nrows_a != N: raise SystemExit(f'all_source_astrometry: {N - nrows_a} targets without a row (hard error)')
        say(f'all_source_astrometry: {nrows_a:,} rows from {nreg} regions')
        Mp, nrows_p, _, hasp = fetch('all_source_photometry', PHO, sid, regs, P)
        say(f'all_source_photometry: {nrows_p:,} rows ({N - nrows_p} targets without a row)')
        ra, dec = Ma.ra.to_numpy(float), Ma.dec.to_numpy(float)
        if not (np.isfinite(ra) & np.isfinite(dec)).all(): raise SystemExit('target without a mirror position')
        tc = time.time(); n10, dnn, clog = crowding(sid, ra, dec, regs, P); clog['seconds'] = round(time.time() - tc, 1)
        say(f'crowding: {clog}')
    T = pd.DataFrame({'source_id': sid})
    if A.mode == 'cache':
        T['in_cone_csv'] = np.isin(sid, Cc.source_id.to_numpy()); T['in_q02pf'] = ~T.in_cone_csv.to_numpy()
    for c in ASA[1:]: T[c] = Ma[c].to_numpy()
    for c in PHO[1:]: T[c] = Mp[c].to_numpy()
    T['has_phot_row'] = hasp
    # ---- spurious_signal
    SP = _spur(); req = SP['requested_ids']; rid_ = SP['rows_source_id']   # sorted unique (checked at build)
    if len(req):
        k = np.minimum(np.searchsorted(req, sid), len(req) - 1); asked = np.asarray(req[k]) == sid
    else:
        asked = np.zeros(N, bool)
    if len(rid_):
        k = np.minimum(np.searchsorted(rid_, sid), len(rid_) - 1); has = np.asarray(rid_[k]) == sid
        nobs = np.where(has, SP['rows_astro_n_obs'][k], np.nan); sig = np.where(has, SP['rows_sig35'][k], np.nan)
    else:
        has = np.zeros(N, bool); nobs = np.full(N, np.nan); sig = np.full(N, np.nan)
    sx = []
    for d in A.spur_extra:
        dj, rq, Rx, rjs = _extra(os.path.abspath(d), req)
        a2 = np.isin(sid, rq); h2 = np.isin(sid, Rx.index.to_numpy()); r2 = Rx.reindex(sid[h2])
        asked = asked | a2; nobs[h2] = r2.astro_n_obs.to_numpy(float); sig[h2] = r2.astro_scanangle_sig35.to_numpy(float); has = has | h2
        sx.append(dict(dir=os.path.abspath(d), done=dj, n_targets_requested=int(a2.sum()), n_targets_rows=int(h2.sum()), request_json_sha256=rjs))
    meta['spur_extra'] = sx
    if (has & ~asked).any(): raise SystemExit('spurious_signal row for a source outside the request index')
    # store3: targets never requested -> the LOCAL mirror (all 1788 regions verified by MD5 at the Globus transfer, 12-12)
    # store6 (12-17): the production REQUEST RULE (d4kin_1208 census_1209 / fetch_spur_*: every 6p id = astrometric_params 95, the rows whose
    # scan columns the model REQUIRES; other ids only if a pinned pop_fit download asked for them).  The mirror therefore fills ONLY 6p ids
    # never requested; non-6p ids keep spur_requested = False / has_spur_row = False exactly as production (their scan columns are NaN anyway).
    miss = ~asked & (T.astrometric_params.to_numpy() == 95)
    n_mirror_rows = 0
    if miss.any():
        SPC = ['source_id', 'astro_n_obs', 'astro_scanangle_sig35']
        sregs = G4.regions('spurious_signal')
        if sregs != regs: raise SystemExit('spurious_signal region partition differs from gaia_source / all_source_*')
        with (nullcontext(P0) if P0 is not None else Pool(A.procs)) as P:
            Ms, n_mirror_rows, nreg_s, hm = fetch('spurious_signal', SPC, sid[miss], sregs, P)
        nobs[miss] = np.where(hm, Ms['astro_n_obs'].to_numpy(float), np.nan)
        sig[miss] = np.where(hm, Ms['astro_scanangle_sig35'].to_numpy(float), np.nan)
        has[miss] = hm; asked = asked | miss
        say(f'spurious_signal: {int(miss.sum()):,} targets never requested -> local mirror: {n_mirror_rows:,} rows from {nreg_s} regions')
    meta['spur_local'] = dict(table_dir=str(G4.table_dir('spurious_signal')) if miss.any() else None, n_targets=int(miss.sum()),
                              n_rows=int(n_mirror_rows), sig35_dtype='float32 (mirror), as float64')
    nots = ~has | ~np.isfinite(nobs) | (nobs < 15)
    if (np.isfinite(sig) & nots).any(): raise SystemExit('sig35 filled on a source without a usable time series (scan_nots = 1)')
    T['spur_requested'] = asked; T['has_spur_row'] = has; T['astro_n_obs'] = nobs
    T['scan_sig35'] = np.where(asked, sig, np.nan); T['scan_nots'] = np.where(asked, nots.astype(float), np.nan)
    six0 = T.astrometric_params.to_numpy() == 95
    # ---- crowding
    T['n10'] = n10; T['d_nn'] = dnn
    # ---- pseudocolour basis
    apar = T.astrometric_params.to_numpy(); six = apar == 95
    rho = T[['parallax_pseudocolour_corr', 'pmra_pseudocolour_corr', 'pmdec_pseudocolour_corr']].to_numpy(float)
    e = T[['parallax_error', 'pmra_error', 'pmdec_error']].to_numpy(float); spc = T.pseudocolour_error.to_numpy(float)
    bs = np.where(six[:, None], -rho * e * (spc / SPRI ** 2)[:, None], 0.0)
    for i, c in enumerate(('pc_bs_plx', 'pc_bs_pmra', 'pc_bs_pmdec')): T[c] = bs[:, i]
    pc_err_out = six & np.isfinite(spc) & ((spc > SPRI * 1.001) | (spc <= 0))
    rho_gt1 = int((np.abs(rho[six & np.isfinite(rho).all(1)]) > 1).sum())
    # ---- G
    G = T.phot_g_mean_mag.to_numpy(float); raw = T.raw_g_mean_mag.to_numpy(float)
    with np.errstate(invalid='ignore'):
        T['corrupt_G'] = ~np.isfinite(G) | (G < GR[0]) | (G > GR[1]) | (np.abs(G - raw) > CUT)
        T['C_flux'] = (T.phot_bp_mean_flux.to_numpy(float) + T.phot_rp_mean_flux.to_numpy(float)) / T.phot_g_mean_flux.to_numpy(float)
    # ---- v2: eligibility, n10 domain flags, d4k columns on 6p rows only
    T['d4k_eligible'] = six & (T.astro_pipeline.to_numpy() == 3) & (T.quality_flag.to_numpy() == 0) & ~T.corrupt_G.to_numpy()
    T['n10'] = T.n10.astype(float)
    for c in ('n10', 'd_nn', 'scan_sig35', 'scan_nots', 'pc_bs_plx', 'pc_bs_pmra', 'pc_bs_pmdec', 'C_flux'): T.loc[~six, c] = np.nan
    T['n10_out_of_domain'] = six & (T.n10.to_numpy() > 137); T['n10_low_conf'] = six & (T.n10.to_numpy() >= 80) & (T.n10.to_numpy() <= 137)
    # ---- unavailable list
    U = []
    for reason, m in (('no_photometry_row', ~hasp), ('spurious_signal_not_requested_6p', six & ~asked), ('6p_nonfinite_pseudocolour', six & ~np.isfinite(T.pseudocolour.to_numpy(float))),
                      ('nonfinite_ipd_gof_harmonic_phase', ~np.isfinite(T.ipd_gof_harmonic_phase.to_numpy(float))), ('6p_nonfinite_pc_bs', six & ~np.isfinite(bs).all(1)),
                      ('6p_pseudocolour_error_outside_prior', pc_err_out)):
        if m.any(): U.append(pd.DataFrame({'source_id': sid[m], 'reason': reason}))
    U = pd.concat(U, ignore_index=True) if U else pd.DataFrame({'source_id': np.zeros(0, np.int64), 'reason': []})
    # ---- cross-checks against the cache files (never the source of a value)
    if A.mode == 'cache':
        Ci = Cc.set_index('source_id'); cs = Ci.index.to_numpy(); Tm = T.set_index('source_id')
        pairs = [(c, c) for c in Ci.columns if c in Tm.columns] + ([('gmag', 'phot_g_mean_mag')] if 'gmag' in Ci else [])
        for a, b in pairs:
            x = Ci[a].to_numpy(float); y = Tm[b].reindex(cs).to_numpy(float); same = np.isnan(x) == np.isnan(y)
            f = np.isfinite(x) & np.isfinite(y); d = float(np.max(np.abs(x[f] - y[f]) / np.maximum(np.abs(y[f]), 1e-30))) if f.any() else 0.0
            xc[f'csv.{a}'] = dict(nan_pattern_same=bool(same.all()), n_nan_mismatch=int((~same).sum()), max_rel_diff=d)
        if Qp is not None:
            Qi = Qp.set_index('source_id'); qs = Qi.index.to_numpy()
            for a, b in (('parallax', 'parallax'), ('pseudocolour', 'pseudocolour'), ('raw_g_mean_mag', 'raw_g_mean_mag'), ('gmag', 'phot_g_mean_mag')):
                x = Qi[a].to_numpy(float); y = Tm[b].reindex(qs).to_numpy(float); same = np.isnan(x) == np.isnan(y); f = np.isfinite(x) & np.isfinite(y)
                xc[f'q02pf.{a}'] = dict(nan_pattern_same=bool(same.all()), n_nan_mismatch=int((~same).sum()), max_rel_diff=float(np.max(np.abs(x[f] - y[f]) / np.maximum(np.abs(y[f]), 1e-30))) if f.any() else 0.0)
        if Xe is not None:
            Xi = Xe.set_index('source_id').reindex(sid)
            xc['dr4extra.n10'] = dict(n_differ=int((Xi.n10.to_numpy() != n10).sum()), n=int(N))
            a, b = Xi.ipd_gof_harmonic_phase.to_numpy(np.float32), T.ipd_gof_harmonic_phase.to_numpy(np.float32)
            xc['dr4extra.ipd_gof_harmonic_phase'] = dict(n_differ=int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()), n=int(N))
        bad = [k for k, v in xc.items() if ('nan_pattern_same' in v and (not v['nan_pattern_same'] or v['max_rel_diff'] > 2e-6)) or v.get('n_differ', 0) > 0]
        if bad: json.dump(xc, sys.stderr, indent=1); raise SystemExit(f'cross-check mismatch vs the cache files: {bad}')
    # ---- write
    T.to_parquet(OUT + '.part', index=False); os.replace(OUT + '.part', OUT)
    if len(U): U.to_csv(OU, index=False)
    q = lambda v: None if not np.isfinite(v) else float(v)
    n10f = n10[six].astype(float) if six.any() else n10.astype(float)
    meta.update(n_rows=int(N), n_astrometry_rows=nrows_a, n_photometry_rows=nrows_p, astrometric_params_counts={str(k): int(v) for k, v in zip(*np.unique(apar, return_counts=True))},
                n_nan={c: int(T[c].isna().sum()) for c in T.columns if T[c].dtype.kind == 'f'},
                n_spur_requested=int(asked.sum()), n_spur_row=int(has.sum()), n_scan_nots=int(np.nansum(T.scan_nots.to_numpy())), n_scan_nots_0=int((T.scan_nots == 0).sum()),
                n_scan_unavailable=int((~asked).sum()), n_sig35=int(np.isfinite(T.scan_sig35).sum()),
                n_corrupt_G=int(T.corrupt_G.sum()), n_corrupt_G_no_phot_row=int((T.corrupt_G & ~hasp).sum()), n_corrupt_G_finite_G=int((T.corrupt_G & np.isfinite(G)).sum()),
                n_6p=int(six.sum()), n_6p_nonfinite_pseudocolour=int((six & ~np.isfinite(T.pseudocolour.to_numpy(float))).sum()), n_6p_nonfinite_pc_bs=int((six & ~np.isfinite(bs).all(1)).sum()),
                n_6p_pseudocolour_error_outside_prior=int(pc_err_out.sum()), n_6p_abs_rho_gt1=rho_gt1,
                n_nonfinite_ipd_phase=int((~np.isfinite(T.ipd_gof_harmonic_phase.to_numpy(float))).sum()), n_no_phot_row=int((~hasp).sum()),
                unavailable_reasons={k: int(v) for k, v in U.reason.value_counts().items()}, unavailable_file=OU if len(U) else None,
                n10_stats=dict(median=q(np.median(n10f)), p90=q(np.percentile(n10f, 90)), max=int(n10f.max()), rows='6p', mean=q(n10f.mean())),
                d_nn_stats=dict(n_finite=int(np.isfinite(dnn).sum()), median=q(np.nanmedian(dnn)) if np.isfinite(dnn).any() else None),
                crowding=clog, crosscheck=xc, seconds=round(time.time() - t0, 1), parent_maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                finished=time.strftime('%F %T'))
    el = T.d4k_eligible.to_numpy()
    meta.update(n_d4k_eligible=int(el.sum()), f_d4k_eligible=float(el.mean()), f_d4k_eligible_of_6p=float(el[six].mean()) if six.any() else None,
                n_6p_pipeline3_qf0=int((six & (T.astro_pipeline.to_numpy() == 3) & (T.quality_flag.to_numpy() == 0)).sum()),
                n_6p_corrupt_G=int((six & T.corrupt_G.to_numpy()).sum()), astro_pipeline_counts_6p={str(k): int(v) for k, v in zip(*np.unique(T.astro_pipeline[six], return_counts=True))},
                quality_flag_counts_6p={str(k): int(v) for k, v in zip(*np.unique(T.quality_flag[six], return_counts=True))},
                n_n10_out_of_domain=int(T.n10_out_of_domain.sum()), n_n10_low_conf=int(T.n10_low_conf.sum()),
                n_eligible_n10_out_of_domain=int((el & T.n10_out_of_domain.to_numpy()).sum()), n_eligible_n10_low_conf=int((el & T.n10_low_conf.to_numpy()).sum()),
                n_scan_nots_6p=int(np.nansum(T.scan_nots[six])), n_spur_row_6p=int((has & six).sum()))
    json.dump(meta, open(OJ + '.part', 'w'), indent=1); os.replace(OJ + '.part', OJ)
    say(f'wrote {OUT} ({N:,} rows; unavailable {meta["unavailable_reasons"]}; n10 median {meta["n10_stats"]["median"]} p90 {meta["n10_stats"]["p90"]} max {meta["n10_stats"]["max"]}; '
        f'scan_nots {meta["n_scan_nots"]}, corrupt_G {meta["n_corrupt_G"]}) in {meta["seconds"]:.0f}s, parent maxrss {meta["parent_maxrss_mb"]} MB, worker {clog["worker_maxrss_mb"]} MB')


def batch():
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('list'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--spur-extra', nargs='*', default=[])
    ap.add_argument('--min-avail-gb', type=float, default=40.0); B = ap.parse_args()
    if not os.environ.get('GAIA_DR4_ROOT'):
        raise SystemExit('d4kin builder (batch): needs the local Gaia DR4 archive (GAIA_DR4_ROOT = --gaia_data_path); server mode for '
                         'the d4k inputs is not implemented yet')
    L = [l.rstrip('\n').split('\t') for l in open(B.list) if l.strip()]; n = len(L); ok = fail = skip = 0; T0 = time.time()
    ts = lambda: time.strftime('%m-%d %H:%M:%S'); ex = [os.path.abspath(d) for d in B.spur_extra]
    print(f'[{ts()}] BATCH start: {n} tables, procs {B.procs}, spur-extra {ex}', flush=True)
    with Pool(B.procs) as P:
        for i, r in enumerate(L, 1):
            o = r[1][:-len('.csv')] + '_d4kin_v2.parquet' if r[0] == 'cache' else r[2]
            if os.path.exists(o): skip += 1; print(f'[{ts()}] {i}/{n} SKIP (exists) {o}', flush=True); continue
            while True:
                av = int([x for x in open('/proc/meminfo') if x.startswith('MemAvailable')][0].split()[1]) / 1048576
                if av >= B.min_avail_gb: break
                print(f'[{ts()}] RAM gate: MemAvailable {av:.0f} GB < {B.min_avail_gb:.0f}; waiting', flush=True); time.sleep(60)
            if r[0] == 'table': os.makedirs(os.path.dirname(o), exist_ok=True)
            argv = ([r[0], r[1]] if r[0] == 'cache' else [r[0], r[1], r[2]]) + ['--procs', str(B.procs)] + (['--spur-extra'] + ex if ex else [])
            t1 = time.time()
            try:
                main(argv, P); ok += 1; print(f'[{ts()}] {i}/{n} OK {time.time() - t1:.0f}s {os.path.basename(o)}', flush=True)
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt): raise
                fail += 1; print(f'[{ts()}] {i}/{n} FAIL {time.time() - t1:.0f}s {r[1]} :: {type(e).__name__}: {str(e)[:400]}', flush=True)
            if i % 25 == 0 or i == n:
                el = time.time() - T0
                print(f'[{ts()}] progress {i}/{n}: ok {ok}, fail {fail}, skip {skip}; success {100 * ok / max(ok + fail, 1):.1f}%; elapsed {el / 60:.0f} min; ETA {el / i * (n - i) / 60:.0f} min', flush=True)
    print(f'[{ts()}] BATCH DONE: {n} tables, ok {ok}, fail {fail}, skip {skip}', flush=True)
    return 0 if fail == 0 else 3


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'batch': sys.exit(batch())
    main()
