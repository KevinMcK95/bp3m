"""BP3M-native corrected Gaia tables + QSO anchor files (handoff hst_dist_corr/GAIA_SYSTEMATICS_BP3M_HANDOFF.md 3.1 / 3.2a /
3.2b / 3.4; user 2026-10-29: "bp3m itself [must be] able to entirely run everything it needs ... especially for a new target
downloaded from scratch").  Port of the pop_fit reference builder hst_dist_corr/gaia_sys/build_corrected_copy.py (v2, 10-29),
whose 10-29 outputs in GaiaHub_results/{Leo_I,Draco_dSph,Sculptor_dSph,Fornax_dSph}/Gaia/corrected/ are frozen regression
fixtures.  Model inputs (kernel-v3 real2p JSON, qso_sys npz) and code are vendored in bp3m/gaia_sys + bp3m/data/gaia_sys with
their sha256 checked; pop_fit owns them and announces changes in the handoff.

Inputs per field: the active field Gaia CSV (Gaia/<F>_gaia_files.json), its vetted anchors file (<anchor stem>_qso_anchors.csv;
catalog_match marks the QSO rows), and a CONDITIONING SAMPLE: BP3M's own Gaia cone download (download_conditioning_sample: 5p/6p,
all G, every column the preparation needs) covering the field with a margin.  The 6p conditioning is sample dependent (5p-
calibrated colour reference, per-bin centring / mean preservation) and n10 (Gaia 5p/6p sources within 10", the calibration's
convention: pop_fit's downloads hold 5p/6p only) is counted on it.
Values (rows, order, NaN pattern of every column kept): star rows = pop_fit production preparation (RUWE < 1.4 / 5p-6p / G cuts,
L21, 6p conditioning of ALL FIVE parameters, quality cuts with C* = missing colour, qso_sys) + the kernel's stars' parallax offset;
rows of the sample passing the cuts take that preparation (value_source calib_sample), other star rows the same steps without the
cuts (extended); catalog-matched QSO rows L21 + qso_sys only (qso); 2p rows untouched (none).
Covariance (v3real2p*): PM / parallax block = kernel-v3 noise_cov of the conditioned block (n10 = 0 for QSO rows; no extra PM
floor: the Gaia PM systematics are the v3 terms, user 10-29); positions scaled by f: 'hst' (default, user 10-29 evening) = k_pos
(G, 5p/6p) measured from HST multi-epoch residuals with the PM block fixed to v3 (data/gaia_sys/kpos_hst.json), plus a position
floor c_pos (mas, per solution type) added in quadrature to the RA* and Dec variances; 'gm' (the 10-29 interim, model
v3real2p_gm) = per-star geometric mean of the v3 inflation of (pmra, pmdec, parallax), f = (k_pmra k_pmdec k_plx)^(1/3),
k = sigma_v3 / sigma_conditioned; 'fab' = Fabricius 1.05 (5p) / 1.22 (6p) as the reference build.  Full 5x5 = B C5c B^T
(+ floor), B = blockdiag(f I2, L_new L_c^-1): PD by construction, PM / parallax block exactly the v3 model.
corrvals: the same values with the published errors / correlations (arm A', inflated by bp3m as usual).
Outputs go to Gaia/corrected_bp3m/ (never over the reference fixtures in Gaia/corrected/):
  <stem>_gaiacorr_<model>.csv + .json, <anchor stem>_qso_anchors_<model>.csv + .json, models v3real2p (positions 'hst'),
  v3real2p_gm (interim positions), v3real2p_fab, v3real2p_mc (median-centred conditioning, positions 'hst'), corrvals.
Missing inputs are hard errors (no fallback)."""
from __future__ import annotations
import datetime, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd

from .gaia_sys import prep as P
from .gaia_sys import gaia_v3 as GV3
from .gaia_sys import bright_frame as BF

DATA = Path(__file__).resolve().parent / 'data' / 'gaia_sys'
QSOSYS = DATA / 'qso_sys_model_dr3.npz'
# Kernel-v3 calibrations (pop_fit owns them; handoff 3.2a / 7).  The n10 convention is a property of the calibration: the JSON's
# "n10_sources" must equal it (guard against feeding 5p/6p counts to an all-source calibration: handoff 7, "the trap").
# kpos = the measured Gaia position scaling + floor fitted with THAT kernel's PM block (handoff 7 item 6).
KERNELS = {'real2p': dict(file='gaia_dr3_kernel_v3_real2p.json', n10='5p6p', kpos='kpos_hst.json',
                          sha256='30a5aa238a52c8f8e9e30716bc4229dd9c21c1013042b85b13fe233c0dd8b302'),
           'real3': dict(file='gaia_dr3_kernel_v3_real3.json', n10='all', kpos='kpos_hst_real3.json',
                         sha256='ed7faf38cb8f3c912025cc695535e035dd98370137ba1f68cdb3c286b2dfaf33'),
           # 11-07: the FINAL DR3 model (pop_fit kernel_v3/joint_real4c, production r5): 6-term noise model (+ RUWE for stars,
           # + bright G < 13), zp node at G = 11, Cantat-Gaudin & Brandt 2021 bright-frame correction of G < 13 PMs ('bright_frame')
           'real4c': dict(file='gaia_dr3_kernel_v3_real4c.json', n10='all', kpos='kpos_hst_real4c.json',
                          sha256='88a9e596cdf8c60758b6f0043f4694ad648755b1593de9d7b061b60fb126f522')}
SHA256 = {**{k['file']: k['sha256'] for k in KERNELS.values()},
          QSOSYS.name: '5a6477c1e45c63e180feb1a896b0b3dcb6c09fab1e206475a437ed34f644c5ca'}
MULT5, MULT6, FLOOR_PM, FLOOR_PLX, SIGMA_CUT = 1.05, 1.22, 0.026, 0.011, 3.0      # bp3m GAIA_SYS_DICT, qso_vetting
QSO_CORR = ['l21_zp', 'qso_sys']
STAR_CORR = ['l21_zp', '6p_pseudocolour', 'qso_sys', 'v3_star_zp']
# model -> (6p centring mode, position inflation, covariance, kernel).  Names are never reused across kernels (handoff 7 item 4).
MODELS = {'v3real2p': ('mp', 'hst', 'v3_noise_cov', 'real2p'), 'v3real2p_gm': ('mp', 'gm', 'v3_noise_cov', 'real2p'),
          'v3real2p_fab': ('mp', 'fab', 'v3_noise_cov', 'real2p'), 'v3real2p_mc': ('mc', 'hst', 'v3_noise_cov', 'real2p'),
          'corrvals': ('mp', None, 'published', 'real2p'),
          'v3real3': ('mp', 'hst', 'v3_noise_cov', 'real3'), 'v3real3_fab': ('mp', 'fab', 'v3_noise_cov', 'real3'),
          'v3real3_mc': ('mc', 'hst', 'v3_noise_cov', 'real3'),
          'v3real4c': ('mp', 'hst', 'v3_noise_cov', 'real4c'), 'v3real4c_fab': ('mp', 'fab', 'v3_noise_cov', 'real4c'),
          'v3real4c_mc': ('mc', 'hst', 'v3_noise_cov', 'real4c'),
          # 11-20 (handoff 15): the FROZEN DR3 model J2_CAND, consumed ONLY through its model package (bp3m.gaia_package: strict load,
          # self-test, vendored reference module).  Positions 'pkg' = the package position table (--gaia_kpos; refit on HST with the
          # J2_CAND PM block) or 'unit' (kpos none, TEST ONLY).  No kernel JSON, gaia_v3.py, bright_frame.py or real4c k_pos / k_pm here.
          'v3j2cand': ('mp', 'pkg', 'v3_noise_cov', 'j2cand')}
PACKAGE_KERNELS = {'j2cand': 'v3j2cand'}     # kernel -> package model_id (their paths through this module assert, never branch silently)


def _pkg_guard(kernel: str, what: str):
    if kernel in PACKAGE_KERNELS:
        raise AssertionError(f'{what}: kernel {kernel} is a model package ({PACKAGE_KERNELS[kernel]}); the real4c-era code path is '
                             f'unreachable for it (bp3m.gaia_package)')


def _package(kernel: str):
    from . import gaia_package as GP
    pkg = GP.load()
    if pkg.model_id != PACKAGE_KERNELS[kernel]:
        raise SystemExit(f'Gaia model package {pkg.path} is {pkg.model_id}, the table model needs {PACKAGE_KERNELS[kernel]}')
    return pkg


def table_tag(model: str) -> str:
    """File / sidecar model tag: the model name, + the position-table choice for package models (each choice is its own table)."""
    if kernel_name(model) not in PACKAGE_KERNELS:
        return model
    from . import gaia_package as GP
    c = GP.current_kpos(_package(kernel_name(model)))
    pkg = _package(kernel_name(model))       # the release is in every name (v3j2cand_1.1.0_...): products of another release never match
    return f'{model}_{pkg.version}_kposnone' if c['choice'] == 'none' else f"{model}_{pkg.version}_kpos{c['sha256'][:8]}"


# real4 kernels (6-term noise): the calibration range of the new covariates (handoff 8: all calibration stars have RUWE in [0.5, 1.40]
# and G >= 9; "do not extrapolate the RUWE term beyond the RUWE < 1.4 production cut, and treat G < 9 as G = 9").  Rows outside it
# (RUWE > 1.4 = never trusted as references: solver.gaia_trustworthy, pop_fit_v2, gxy cal) get the noise at the clipped value; counted.
RUWE_RANGE, G_NOISE_MIN = (0.5, 1.4), 9.0
OUT_DIR = 'corrected_bp3m'
N10_DIR = 'n10all'      # all-source n10 counts: Gaia/corrected_bp3m/n10all/<stem>_n10all.parquet (outside every Gaia-CSV pattern)
BUILD_VERSION = 5       # 5: n10 floor classes + 2p block (11-08); 2: C*-masked 6p rows restore the position block with the PM block; 3: positions 'hst' (measured k_pos +
                        # floor); 4: kernel per model (real3, all-source n10)
P5, ASTRO = P.P5, P.ASTRO
POS_COLS = ['ra_error', 'dec_error', 'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr',
            'dec_pmra_corr', 'dec_pmdec_corr']
# the 5x5 (values, errors, correlations in either name order): all the covariance assembly reads from a pass
COV_COLS = set(P5) | {f'{p}_error' for p in P5} | {f'{a}_{b}_corr' for a in P5 for b in P5 if a != b}
# every column L21 (compute_zp) and cond5 read: the sample-dependent steps run on the sample narrowed to these
COND_COLS = (COV_COLS | set(P._COND_6P_COLS) | set(P._COND_POS_COLS) | {f'{p}_pseudocolour_corr' for p in P5}
             | {'source_id', 'astrometric_params_solved', 'gmag', 'bp_rp', 'bp_rp_error', 'nu_eff_used_in_astrometry',
                'pseudocolour', 'pseudocolour_error', 'ecl_lat'})
# every column the preparation reads (pop_fit's download + positions and their pseudocolour correlations)
SAMPLE_QUERY_COLS = (
    'source_id, ra, dec, ra_error, dec_error, ra_dec_corr, ra_parallax_corr, ra_pmra_corr, ra_pmdec_corr, dec_parallax_corr, '
    'dec_pmra_corr, dec_pmdec_corr, pmra, pmra_error, pmdec, pmdec_error, pmra_pmdec_corr, parallax, parallax_error, '
    'parallax_pmra_corr, parallax_pmdec_corr, phot_g_mean_mag, phot_g_mean_flux, phot_g_mean_flux_error, phot_bp_mean_mag, '
    'phot_bp_mean_flux, phot_bp_mean_flux_error, phot_rp_mean_mag, phot_rp_mean_flux, phot_rp_mean_flux_error, bp_rp, ruwe, '
    'phot_bp_rp_excess_factor, astrometric_excess_noise_sig, ipd_frac_multi_peak, classprob_dsc_combmod_galaxy, '
    'ipd_gof_harmonic_amplitude, visibility_periods_used, phot_bp_n_blended_transits, phot_rp_n_blended_transits, '
    'phot_bp_n_obs, phot_rp_n_obs, nu_eff_used_in_astrometry, pseudocolour, ecl_lat, astrometric_params_solved, '
    'pseudocolour_error, ra_pseudocolour_corr, dec_pseudocolour_corr, parallax_pseudocolour_corr, pmra_pseudocolour_corr, '
    'pmdec_pseudocolour_corr')
G_SLICES = [(None, 17.0), (17.0, 18.5), (18.5, 19.5), (19.5, 20.0), (20.0, 20.5), (20.5, 21.0), (21.0, None), ('null', None)]


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


READ_CHUNK = 1_000_000      # rows per read_csv chunk (one whole-file low_memory=False read of Sagittarius_dSph's 8.2 GB sample + 4.1 GB
                            # field CSV peaks near 3x the file size; chunked: the frame + one chunk + the concat)


def _read_big_csv(p) -> pd.DataFrame:
    """read_csv(p, dtype={'source_id': 'int64'}) in READ_CHUNK-row chunks: same parser and values; a column whose dtype differs
    between chunks is unified by the concat exactly as a whole-column inference would (int + float -> float, any str -> object)."""
    parts = list(pd.read_csv(p, dtype={'source_id': 'int64'}, chunksize=READ_CHUNK, low_memory=False))
    D = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    del parts
    return D


def check_inputs():
    """The vendored model inputs must be the announced versions (hard error otherwise)."""
    for p in [DATA / k['file'] for k in KERNELS.values()] + [QSOSYS]:
        if _sha(p) != SHA256[p.name]:
            raise SystemExit(f'{p}: sha256 differs from the announced {SHA256[p.name]} (re-vendor from pop_fit)')


def kernel_name(model: str) -> str:
    if model not in MODELS:
        raise SystemExit(f'Gaia model {model!r}: one of {sorted(MODELS)}')
    return MODELS[model][3]


def kernel_path(kernel: str) -> Path:
    _pkg_guard(kernel, 'kernel_path')
    return DATA / KERNELS[kernel]['file']


def load_kernel(kernel: str) -> dict:
    """The calibration of one kernel, its sha256 and its n10 convention checked (hard errors)."""
    _pkg_guard(kernel, 'load_kernel')
    p = kernel_path(kernel)
    if _sha(p) != KERNELS[kernel]['sha256']:
        raise SystemExit(f'{p}: sha256 differs from the announced {KERNELS[kernel]["sha256"]} (re-vendor from pop_fit)')
    cal = GV3.load(str(p))
    if cal.get('n10_sources', '5p6p') != KERNELS[kernel]['n10']:
        raise SystemExit(f'{p.name}: n10_sources {cal.get("n10_sources", "5p6p")!r} but KERNELS says {KERNELS[kernel]["n10"]!r}')
    return cal


def n10_convention(kernel: str) -> str:
    from . import gaia_n10
    if kernel in PACKAGE_KERNELS:
        return _package(kernel).manifest['n10']['definition'] + ' [package template n10_count]'
    return (gaia_n10.DEFINITION if KERNELS[kernel]['n10'] == 'all'
            else '5p/6p sources of the conditioning sample within 10 arcsec')


# -- conditioning sample -------------------------------------------------------------------------------------------------
def sample_radius_deg(width_deg: float, height_deg: float) -> float:
    """Cone covering the field box with a 10 % margin, at least 30' (the r3b minimum)."""
    return max(0.5, 1.1 * 0.5 * math.hypot(width_deg, height_deg))


def standardise_sample(df: pd.DataFrame) -> pd.DataFrame:
    """pop_fit's column layout (_standardise_gaia_df): lower-case names, magnitude errors from fluxes with 2.5/ln 10,
    bp_rp_error = quadrature sum, gmag / bpmag / rpmag names, booleans untouched (none queried)."""
    df = df.copy(); df.columns = [c.lower() for c in df.columns]
    c = 2.5 / math.log(10)
    for f, fe, e in (('phot_g_mean_flux', 'phot_g_mean_flux_error', 'gmag_error'),
                     ('phot_bp_mean_flux', 'phot_bp_mean_flux_error', 'bpmag_error'),
                     ('phot_rp_mean_flux', 'phot_rp_mean_flux_error', 'rpmag_error')):
        fl = df[f].to_numpy(float); fe_ = df[fe].to_numpy(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            df[e] = np.where(fl > 0, c * fe_ / fl, np.nan)
    df['bp_rp_error'] = np.sqrt(df['bpmag_error']**2 + df['rpmag_error']**2)
    df = df.rename(columns={'phot_g_mean_mag': 'gmag', 'phot_bp_mean_mag': 'bpmag', 'phot_rp_mean_mag': 'rpmag'})
    df['source_id'] = df['source_id'].astype(np.int64)
    return df


def sample_path(gaia_dir: Path, stem: str, radius_deg: float, tag: str | None = None) -> Path:
    return Path(gaia_dir) / (f'{stem}_condsample_r{radius_deg:.4f}.csv' if tag is None else f'{stem}_condsample_r{radius_deg:.4f}_{tag}.csv')


# BP3M renames of archive columns in the conditioning sample (standardise_sample)
SAMPLE_RENAMES = {'phot_g_mean_mag': 'gmag', 'phot_bp_mean_mag': 'bpmag', 'phot_rp_mean_mag': 'rpmag'}


def package_sample_cols(pkg) -> str:
    """11-20: the conditioning-sample query columns of a package model = SAMPLE_QUERY_COLS + every manifest gaia_inputs column
    (model + upstream; driven by V.required_gaia_columns, never hard-coded) it lacks."""
    have = [c.strip() for c in SAMPLE_QUERY_COLS.split(',')]
    return ', '.join(have + [c for c in pkg.required_columns(upstream=True) if c not in have])


SYNC_TAP = 'https://gaia.ari.uni-heidelberg.de/tap'
SYNC_TIMEOUT_S, SYNC_MIN_DG = 600, 0.05


def _sync_query(q: str) -> pd.DataFrame:
    """One synchronous TAP query on Heidelberg (row limit explicit; a result the server flags as truncated is refused).  10-31: Heidelberg's
    async queue stopped completing even 1k-row jobs while synchronous queries answered; the rows are the same either way."""
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('DR3 corrected-model TAP sync query')
    import pyvo
    from .pipeline.download_gaia import GAIA_MAXREC
    res = pyvo.dal.TAPService(SYNC_TAP).run_sync(q, maxrec=GAIA_MAXREC, timeout=SYNC_TIMEOUT_S)
    if res.query_status != 'OK':          # the server's own overflow flag (exact; the magic-number guard refused a true 2,000-row
        raise RuntimeError(f'sync TAP result status {res.query_status} (truncated) for: {q[:160]}')    # slice in 47 Tuc, 10-31)
    t = res.to_table()
    for c in t.colnames:                                   # masked -> NaN (as the async CSV path gives)
        if hasattr(t[c], 'filled') and t[c].dtype.kind == 'f':
            t[c] = t[c].filled(np.nan)
    return t.to_pandas()


def _sync_slices(where: str, lo, hi, depth=0, cols: str = SAMPLE_QUERY_COLS) -> pd.DataFrame:
    """G slice [lo, hi) synchronously; a slice that fails (server timeout) is split in two G halves, down to SYNC_MIN_DG mag."""
    lo_ = 3.0 if lo is None else float(lo); hi_ = 23.5 if hi is None else float(hi)      # open ends: DR3 G range
    gw = ' AND '.join(([f'phot_g_mean_mag >= {lo}'] if lo is not None else []) + ([f'phot_g_mean_mag < {hi}'] if hi is not None else []))
    try:
        return _sync_query(f'SELECT {cols} FROM gaiadr3.gaia_source WHERE {where} AND {gw}')
    except Exception as exc:                               # noqa: BLE001 - split, then hard error
        if hi_ - lo_ < 2 * SYNC_MIN_DG or depth > 8:
            raise RuntimeError(f'conditioning sample: G slice [{lo}, {hi}) failed and cannot be split further: {str(exc)[:200]}')
        mid = round(0.5 * (lo_ + hi_), 3)
        return pd.concat([_sync_slices(where, lo, mid, depth + 1, cols), _sync_slices(where, mid, hi, depth + 1, cols)], ignore_index=True)


def download_conditioning_sample(gaia_dir, stem: str, ra: float, dec: float, radius_deg: float,
                                 gaia_tap_server: str | None = None, pkg=None) -> Path:
    """Gaia DR3 5p/6p sources (all G) in a cone, every column the preparation needs, in G slices (each checked against the TAP
    output limits) with the total verified by COUNT(*).  Cached with a sidecar (query, counts, sha256); a cache whose sidecar
    does not verify is re-queried, never used."""
    from .pipeline.download_gaia import _submit_gaia_async
    # 11-20: a package model downloads its own sample (every manifest gaia_inputs column; file tagged with the model_id)
    cols = SAMPLE_QUERY_COLS if pkg is None else package_sample_cols(pkg)
    out = sample_path(gaia_dir, stem, radius_deg, None if pkg is None else pkg.tag); side = Path(str(out) + '.json')
    if out.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get('sha256') == _sha(out) and meta.get('row_count_verified') and meta.get('columns') == cols:
            return out
    where = (f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) = 1 "
             f"AND astrometric_params_solved >= 31")
    sync = gaia_tap_server in (None, 'sync', SYNC_TAP)        # default: synchronous Heidelberg queries (10-31, see _sync_slices)
    run = (lambda q: _sync_query(q)) if sync else (lambda q: _submit_gaia_async(q, gaia_tap_server))
    parts, counts = [], []
    for lo, hi in G_SLICES:
        if lo == 'null':
            d = run(f"SELECT {cols} FROM gaiadr3.gaia_source WHERE {where} AND phot_g_mean_mag IS NULL")
        elif sync:
            d = _sync_slices(where, lo, hi, cols=cols)
        else:
            gw = ' AND '.join(([f'phot_g_mean_mag >= {lo}'] if lo is not None else []) + ([f'phot_g_mean_mag < {hi}'] if hi is not None else []))
            d = run(f'SELECT {cols} FROM gaiadr3.gaia_source WHERE {where} AND {gw}')
        parts.append(d); counts.append(len(d))
    n_tot = int(run(f'SELECT COUNT(*) AS n FROM gaiadr3.gaia_source WHERE {where}').iloc[0, 0])
    df = pd.concat(parts, ignore_index=True)
    if len(df) != n_tot or df.source_id.duplicated().any():
        raise SystemExit(f'conditioning sample: {len(df)} rows from the G slices vs COUNT(*) {n_tot} (or duplicates)')
    df = standardise_sample(df)
    if pkg is not None:                    # every manifest column present (renamed ones under BP3M's name)
        miss = [c for c in pkg.required_columns(upstream=True) if SAMPLE_RENAMES.get(c, c) not in df.columns]
        if miss:
            raise SystemExit(f'conditioning sample: manifest columns {miss} missing from the download')
    tmp = Path(str(out) + '.tmp'); df.to_csv(tmp, index=False); tmp.replace(out)
    side.write_text(json.dumps({'ra': ra, 'dec': dec, 'radius_deg': radius_deg, 'where': where, 'columns': cols,
                                'g_slices': [list(map(str, s)) for s in G_SLICES], 'slice_counts': counts, 'n_rows': len(df),
                                'row_count_verified': True, 'sha256': _sha(out),
                                'created': datetime.datetime.now().isoformat(timespec='seconds')}
                               | ({} if pkg is None else {'gaia_package': pkg.provenance()}), indent=1))
    return out


def _code_hashes(package: bool = False) -> dict:
    # 11-07: + the vendored kernel JSONs and k_pos tables (data that changes the values: a new kpos table must rebuild the cached tables)
    if package:     # 11-20: package models: this module, prep, qso_sys, n10, scan, the package wrapper and the vendored package module
        from . import gaia_package as GP
        return {p.name: _sha(p) for p in [Path(__file__), Path(P.__file__), Path(P.__file__).parent / 'qso_sys.py',
                                          Path(__file__).parent / 'gaia_n10.py', Path(__file__).parent / 'gaia_scan.py',
                                          Path(GP.__file__), *sorted((Path(__file__).parent / 'gaia_sys').glob('v3j2cand*.py'))]}
    return {p.name: _sha(p) for p in [Path(__file__), Path(P.__file__), Path(GV3.__file__), Path(P.__file__).parent / 'qso_sys.py',
                                      Path(__file__).parent / 'gaia_n10.py', Path(BF.__file__)]
            + sorted(DATA.glob('gaia_dr3_kernel_v3_*.json')) + sorted(q for q in DATA.glob('kpos_hst*.json') if q.name not in _pkg_kpos_files())
            + [Path(__file__).parent / 'gaia_scan.py']}


# 11-23: package position tables (gaia_package.KPOS_INSTALLED) are not inputs of the real4c-era kernels: kept out of their code hashes so
# installing one does not invalidate every cached v3real* table (package tables carry their own sha256 in the package key)
def _pkg_kpos_files() -> set:
    from .gaia_package import KPOS_INSTALLED
    return {r['file'] for r in KPOS_INSTALLED.values()}


def ensure_n10_counts(field_csv, sample_csv, verbose=True, pkg=None):
    """All-source n10 for every 5p/6p row with a PM of one field Gaia CSV (bp3m.gaia_n10; cached in Gaia/corrected_bp3m/n10all/).
    Lower-bound report against the conditioning sample's own 5p/6p neighbours (every such row is in the sample)."""
    from . import gaia_n10
    field_csv = Path(field_csv)
    G = pd.read_csv(field_csv, usecols=['source_id', 'ra', 'dec', 'pmra', 'astrometric_params_solved'], dtype={'source_id': 'int64'})
    G = G[(G.astrometric_params_solved.isin([31, 95]) & G.pmra.notna()) | (G.astrometric_params_solved == 3)]   # 11-08: + 2p rows (block_2p floors)
    S = pd.read_csv(sample_csv, usecols=['source_id', 'ra', 'dec', 'astrometric_params_solved'], dtype={'source_id': 'int64'})
    S = S[S.astrometric_params_solved.isin([31, 95])]
    self_in = G.source_id.isin(S.source_id).to_numpy()
    if pkg is not None:                    # 11-20: the package's n10_count template; own cache file (<stem>_<package tag>_n10all.parquet)
        from .gaia_package import n10_query_for
        if float(pkg.manifest['n10']['radius_arcsec']) != gaia_n10.RADIUS_ARCSEC:     # the boundary cross-check radius
            raise SystemExit(f'{pkg.model_id}: n10 radius {pkg.manifest["n10"]["radius_arcsec"]} != bp3m.gaia_n10 {gaia_n10.RADIUS_ARCSEC}')
        return gaia_n10.ensure(field_csv.parent / OUT_DIR / N10_DIR, f'{field_csv.name[:-4]}_{pkg.tag}', G.source_id.to_numpy(np.int64),
                               G.ra.to_numpy(float), G.dec.to_numpy(float), ref=(S.ra.to_numpy(float), S.dec.to_numpy(float), self_in),
                               verbose=verbose, query_for=n10_query_for(pkg))
    return gaia_n10.ensure(field_csv.parent / OUT_DIR / N10_DIR, field_csv.name[:-4], G.source_id.to_numpy(np.int64),
                           G.ra.to_numpy(float), G.dec.to_numpy(float), ref=(S.ra.to_numpy(float), S.dec.to_numpy(float), self_in),
                           verbose=verbose)


SCAN_DIR = 'scandir'    # 11-09: DR3 scan-direction moments: Gaia/corrected_bp3m/scandir/<stem>_scandir.parquet (outside every Gaia-CSV pattern)


def scan_needed(kernel: str) -> bool:
    """11-09: True when the kernel's k_pos table has a scan-law floor component (c_scan_mas) for 5p/6p or the 2p block."""
    if kernel in PACKAGE_KERNELS:
        from . import gaia_package as GP
        if GP.current_kpos(_package(kernel))['file'] is None:
            return False                   # --gaia_kpos none (TEST ONLY): no position table
    t = kpos_table(kernel)
    return 'c_scan_mas' in (t.get('floor_classes') or {}) or 'c_scan_mas' in ((t.get('block_2p') or {}).get('floor_classes') or {})


def ensure_scan_moments(field_csv, verbose=True):
    """DR3 scan-direction moments (bp3m.gaia_scan) for every row the floor applies to: 5p/6p with a PM and 2p (cached in
    Gaia/corrected_bp3m/scandir/).  Returns (DataFrame by source_id, path)."""
    from . import gaia_scan
    field_csv = Path(field_csv)
    G = pd.read_csv(field_csv, usecols=['source_id', 'pmra', 'astrometric_params_solved'], dtype={'source_id': 'int64'})
    G = G[(G.astrometric_params_solved.isin([31, 95]) & G.pmra.notna()) | (G.astrometric_params_solved == 3)]
    return gaia_scan.ensure(field_csv.parent / OUT_DIR / SCAN_DIR, field_csv.name[:-4], G.source_id.to_numpy(np.int64), verbose=verbose)


# -- builder -------------------------------------------------------------------------------------------------------------
def kpos_path(kernel: str = 'real2p') -> Path:
    if kernel in PACKAGE_KERNELS:          # the package position table (--gaia_kpos), fitted with this package; never a real4c table
        from . import gaia_package as GP
        c = GP.current_kpos(_package(kernel))
        if c['file'] is None:
            raise AssertionError('kpos_path: --gaia_kpos none (TEST ONLY) has no position table')
        return Path(c['file'])
    return DATA / KERNELS[kernel]['kpos']


def kpos_table(kernel: str = 'real2p') -> dict:
    """The measured position scaling of one kernel (sha256 recorded in each sidecar).  Missing file = hard error: the k_pos fit
    is kernel specific (PM block fixed to that kernel; handoff 7 item 6), never borrowed from another kernel."""
    p = kpos_path(kernel)
    if not p.exists():
        raise SystemExit(f'{p.name}: the k_pos table for kernel {kernel} has not been measured yet (handoff 7 item 6)')
    t = json.loads(p.read_text())
    if set(t['k_pos']) != {'31', '95'} or any(len(v) != len(t['g_edges']) + 1 for v in t['k_pos'].values()):
        raise SystemExit(f'{p.name}: malformed k_pos table')
    if kernel in PACKAGE_KERNELS:          # checked through V.assert_compatible + the manifest sha256 by gaia_package.kpos_choice
        if t.get('model_id') != PACKAGE_KERNELS[kernel]:
            raise SystemExit(f'{p.name}: model_id {t.get("model_id")!r}, not {PACKAGE_KERNELS[kernel]}')
    elif t.get('kernel', 'real2p') != kernel:
        raise SystemExit(f'{p.name}: fitted with kernel {t.get("kernel", "real2p")}, not {kernel}')
    fc = t.get('floor_classes')
    if fc is not None:      # 11-08 (user): crowding classes keyed on GAIA's all-source n10 (never on HST neighbours); c_pos_mas = class 0
        for k in ('31', '95'):
            if len(fc['c_pos_mas'][k]) != len(fc['n10_edges']) + 1 or abs(fc['c_pos_mas'][k][0] - t['c_pos_mas'][k]) > 1e-9:
                raise SystemExit(f'{p.name}: floor_classes[{k}] must have one floor per n10 class and start with c_pos_mas[{k}]')
            _check_full_floor(p, fc, k, len(fc['n10_edges']) + 1)
    if 'k_pos_dec' in t and (set(t['k_pos_dec']) != {'31', '95'} or any(len(v) != len(t['g_edges']) + 1 for v in t['k_pos_dec'].values())):
        raise SystemExit(f'{p.name}: malformed k_pos_dec')
    b2 = t.get('block_2p')
    if b2 is not None:      # 11-08: 2p rows: k(G) at g_nodes (log-k interpolated) x the published position block + floor per n10 class
        if len(b2['log_k']) != len(b2['g_nodes']) or len(b2['floor_classes']['c_pos_mas']) != len(b2['floor_classes']['n10_edges']) + 1:
            raise SystemExit(f'{p.name}: malformed block_2p')
        if 'log_k_dec' in b2 and len(b2['log_k_dec']) != len(b2['g_nodes']):
            raise SystemExit(f'{p.name}: malformed block_2p log_k_dec')
        _check_full_floor(p, b2['floor_classes'], None, len(b2['floor_classes']['n10_edges']) + 1)
    pb = t.get('pm_block')
    if pb is not None:      # 11-11 (user: BP3M-side k_pm): HST-calibrated Gaia PM error factor, see _pm_factors
        _check_pm_block(p, pb)
    return t


def _check_pm_block(p, pb):
    nG = len(pb['g_edges']) + 1
    if pb.get('law') == 'classes':
        nc = len(pb['mp_edges']) + 1
        for key in ('k_pm',) + (('k_pm_dec',) if 'k_pm_dec' in pb else ()):
            if set(pb[key]) != {'31', '95'} or any(np.shape(v) != (nG, nc) or not (np.asarray(v, float) > 0).all() for v in pb[key].values()):
                raise SystemExit(f'{p.name}: malformed pm_block {key}')
    elif pb.get('law') == 'log1p':
        if any(set(pb[c]) != {'31', '95'} or any(len(v) != nG for v in pb[c].values()) for c in ('a', 'b')):
            raise SystemExit(f'{p.name}: malformed pm_block log1p law')
    else:
        raise SystemExit(f'{p.name}: pm_block law must be classes or log1p')
    if not (isinstance(pb.get('mp_max'), (int, float)) and pb['mp_max'] > 0):
        raise SystemExit(f'{p.name}: pm_block needs mp_max (the calibrated ipd_frac_multi_peak range; no extrapolation)')
    sp = pb.get('scale_parallax')
    sp_ok = isinstance(sp, bool) or (isinstance(sp, dict) and set(sp) == {'31', '95'} and all(isinstance(v, bool) for v in sp.values()))
    if not sp_ok or pb.get('qso_rows') != 'unscaled':
        raise SystemExit(f'{p.name}: pm_block needs scale_parallax (bool, or {{"31": bool, "95": bool}}) and qso_rows = unscaled')


def _pm_factors(pb, gmag, sol, mp):
    """11-11: (n, 3) factors on the (pmra, pmdec, parallax) rows / columns of the kernel noise covariance (pop order) for STAR rows,
    from the HST multi-epoch fit (kpos_corr_1110/kpm_prod_1111): k_pm(G bin, ipd_frac_multi_peak, 5p / 6p) multiplies the star's
    real4c PM errors (PM-position and PM-parallax covariances scale with them); the parallax only when scale_parallax (a bool, or
    per solution type {'31': bool, '95': bool}: 11-11 wave 1 found the 6p parallax error needs the factor, the 5p one not).
    mp = Gaia ipd_frac_multi_peak (per cent; a Gaia quantity, never an HST one); non-finite = hard error."""
    mp = np.asarray(mp, float)
    if not np.isfinite(mp).all():
        raise SystemExit(f'pm_block: {int((~np.isfinite(mp)).sum())} star rows without ipd_frac_multi_peak')
    if (mp > pb['mp_max']).any():           # calibrated on in-domain stars only (ipd_frac_multi_peak <= QUALITY_IPD_MULTI_MAX)
        raise SystemExit(f'pm_block: {int((mp > pb["mp_max"]).sum())} rows above the calibrated ipd_frac_multi_peak {pb["mp_max"]} (no extrapolation)')
    b = np.digitize(gmag, pb['g_edges']); s = np.where(sol == 95, '95', '31')
    F = np.ones((len(mp), 3))
    for key in ('31', '95'):
        m = s == key
        if pb['law'] == 'classes':
            c = np.digitize(mp[m], pb['mp_edges'])
            F[m, 0] = np.asarray(pb['k_pm'][key], float)[b[m], c]
            F[m, 1] = np.asarray(pb.get('k_pm_dec', pb['k_pm'])[key], float)[b[m], c]
        else:
            F[m, 0] = F[m, 1] = np.exp(np.asarray(pb['a'][key], float)[b[m]] + np.asarray(pb['b'][key], float)[b[m]] * np.log1p(mp[m]))
    sp = pb['scale_parallax']
    on = np.full(len(mp), sp) if isinstance(sp, bool) else np.where(s == '95', sp['95'], sp['31'])
    F[on, 2] = np.sqrt(F[on, 0] * F[on, 1])
    return F


def _check_full_floor(p, fc, key, n):
    """11-09 (user: measure the RA-Dec correlation of the floor directly): optional FULL 2x2 floor per n10 class --
    c_ra_mas, c_dec_mas, rho (per solution type key, or flat lists for block_2p); |rho| < 1, one value per class.
    Optional SCAN-LAW component c_scan_mas (per class) with scan_gamma (scalar): + c_scan^2 B^-gamma per row (bp3m.gaia_scan)."""
    g = (lambda c: fc[c][key]) if key is not None else (lambda c: fc[c])
    if 'c_ra_mas' in fc:
        v = [np.asarray(g(c), float) for c in ('c_ra_mas', 'c_dec_mas', 'rho')]
        if any(len(x) != n for x in v) or not (np.abs(v[2]) < 1).all() or (v[0] < 0).any() or (v[1] < 0).any():
            raise SystemExit(f'{p.name}: malformed full floor ({key})')
    if 'c_scan_mas' in fc:
        c = np.asarray(g('c_scan_mas'), float); gm = float(g('scan_gamma'))
        if len(c) != n or (c < 0).any() or not (-3 <= gm <= 3):
            raise SystemExit(f'{p.name}: malformed scan-law floor ({key})')


def _full_floor(fc, key, cls, s2=None, m2=None):
    """(m, 2, 2) floor covariance in (RA*, Dec) for rows of class cls: the frame part (full when the table carries c_ra_mas /
    c_dec_mas / rho, else the isotropic c_pos_mas) + the optional scan-law part c_scan[cls]^2 B^-gamma (needs the rows' DR3
    scan moments s2 = strength_k2, m2 = mean_k2 in deg; NULL moments -> B = I)."""
    g = (lambda c: np.asarray(fc[c][key] if key is not None else fc[c], float)[cls])
    F = np.zeros((len(cls), 2, 2))
    if 'c_ra_mas' in fc:
        cr, cd, rh = g('c_ra_mas'), g('c_dec_mas'), g('rho')
        F[:, 0, 0] = cr ** 2; F[:, 1, 1] = cd ** 2; F[:, 0, 1] = F[:, 1, 0] = rh * cr * cd
    else:
        c = g('c_pos_mas'); F[:, 0, 0] = F[:, 1, 1] = c ** 2
    if 'c_scan_mas' in fc:
        if s2 is None or m2 is None:
            raise SystemExit('scan-law floor in the k_pos table: the rows\' DR3 scan moments are required (bp3m.gaia_scan)')
        from .gaia_scan import inv_info_power
        gm = float(fc['scan_gamma'][key] if key is not None else fc['scan_gamma'])
        F = F + g('c_scan_mas')[:, None, None] ** 2 * inv_info_power(s2, m2, gm, float(fc.get('scan_s2_max', 0.95)))
    return F


def n10_class(n10, edges):
    """Crowding class of a row from its all-source n10: the number of edges its n10 is >= (np.digitize; NaN -> class 0)."""
    n = np.asarray(n10, float)
    return np.where(np.isfinite(n), np.digitize(np.nan_to_num(n), np.asarray(edges, float)), 0)


def _position_floor(kind: str, sol, kernel: str = 'real2p', n10=None):
    """Additive position floor (mas) per row: 'hst' only.  11-08 (user): with floor_classes in the table, one floor per class of the
    row's all-source n10 (Gaia's own neighbours; the HST neighbour distance is never used: extractions may be redone, the Gaia
    catalogue is fixed); else the single per-solution-type floor."""
    if kind != 'hst':
        return None
    t = kpos_table(kernel); fc = t.get('floor_classes')
    if fc is None:
        return np.where(sol == 95, t['c_pos_mas']['95'], t['c_pos_mas']['31'])
    if n10 is None:
        raise SystemExit(f'{kpos_path(kernel).name} has n10 floor classes: the rows\' all-source n10 is required')
    cls = n10_class(n10, fc['n10_edges'])
    return np.where(sol == 95, np.asarray(fc['c_pos_mas']['95'], float)[cls], np.asarray(fc['c_pos_mas']['31'], float)[cls])


def _position_floor_cov(kind: str, sol, kernel: str = 'real2p', n10=None, s2=None, m2=None):
    """11-09: the floor as a (m, 2, 2) covariance in (RA*, Dec): full 2x2 per n10 class when the table carries c_ra_mas / c_dec_mas /
    rho (measured RA-Dec correlation), + the scan-law part when it carries c_scan_mas (rows' DR3 scan moments s2, m2), else
    diag(c^2, c^2) from _position_floor.  None for kinds without a floor."""
    c = _position_floor(kind, sol, kernel, n10=n10)
    if c is None:
        return None
    fc = kpos_table(kernel).get('floor_classes')
    if fc is None or ('c_ra_mas' not in fc and 'c_scan_mas' not in fc):
        F = np.zeros((len(c), 2, 2)); F[:, 0, 0] = F[:, 1, 1] = c ** 2; return F
    cls = n10_class(n10, fc['n10_edges']); F = np.zeros((len(cls), 2, 2))
    for key, sv in (('31', 31), ('95', 95)):
        m = sol == sv
        if m.any(): F[m] = _full_floor(fc, key, cls[m], None if s2 is None else s2[m], None if m2 is None else m2[m])
    return F


def _position_factor_axes(kind: str, C5c, S_new, sol, gmag=None, kernel: str = 'real2p', ruwe=None):
    """11-09: (k_RA, k_Dec).  k_Dec from the table's optional k_pos_dec (same G bins, same RUWE term), else = k_RA."""
    k = _position_factor(kind, C5c, S_new, sol, gmag, kernel, ruwe)
    if kind != 'hst' or 'k_pos_dec' not in kpos_table(kernel):
        return k, k
    t = kpos_table(kernel); b = np.digitize(gmag, t['g_edges'])
    k0 = np.where(sol == 95, np.asarray(t['k_pos']['95'])[b], np.asarray(t['k_pos']['31'])[b])
    kd0 = np.where(sol == 95, np.asarray(t['k_pos_dec']['95'])[b], np.asarray(t['k_pos_dec']['31'])[b])
    return k, k * kd0 / k0                        # the RUWE factor multiplies both axes


def _position_factor(kind: str, C5c, S_new, sol, gmag=None, kernel: str = 'real2p', ruwe=None):
    if kind == 'hst':
        t = kpos_table(kernel); b = np.digitize(gmag, t['g_edges'])          # G bins: < e0, [e0, e1), ..., >= e_last
        k = np.where(sol == 95, np.asarray(t['k_pos']['95'])[b], np.asarray(t['k_pos']['31'])[b])
        if 'ruwe_nodes' in t:                                                # 11-07 (user): RUWE term of the position errors, measured on the
            if ruwe is None or not np.isfinite(ruwe).all():                  # HST multi-epoch residuals: log k += piecewise-linear in RUWE
                raise SystemExit(f'k_pos table {kpos_path(kernel).name} has a RUWE term: finite RUWE needed for every row')
            r = np.clip(np.asarray(ruwe, float), *t['ruwe_range'])           # through the table's nodes (0 at RUWE <= first node), constant
            lk = np.where(sol == 95, np.interp(r, t['ruwe_nodes'], t['log_k_ruwe']['95']),   # beyond the last node; RUWE clipped to
                          np.interp(r, t['ruwe_nodes'], t['log_k_ruwe']['31']))              # the measured range
            k = k * np.exp(lk)
        return k
    if kind == 'fab':
        return np.where(sol == 95, MULT6, MULT5)
    if kind == 'unit':                     # 11-20: package model with --gaia_kpos none (TEST ONLY): positions as conditioned
        return np.ones(len(sol))
    if kind == 'gm':
        k = np.sqrt(np.einsum('nii->ni', S_new) / np.einsum('nii->ni', C5c[:, 2:, 2:]))
        return np.cbrt(np.prod(k, axis=1))
    raise ValueError(kind)


def build(field_csv, anchors_csv, sample_csv, out_dir=None, models=None, sample_meta: dict | None = None,
          verbose: bool = True, n10_all: pd.Series | None = None, n10_file=None, scan: pd.DataFrame | None = None, scan_file=None,
          crf3: pd.Series | None = None, crf3_file=None) -> dict:
    """Build the corrected tables for one field Gaia CSV.  Returns {model: (copy path, anchors path)}.
    models default: the real2p family (the models that need no all-source counts).  A model whose kernel counts all sources
    (real3) needs n10_all = the all-source counts by source_id for every non-QSO 5p/6p row (bp3m.gaia_n10; missing = hard error)
    and n10_file = the counts file (provenance).  11-09: a k_pos table with a scan-law floor (scan_needed) needs scan = the DR3
    scan moments by source_id (bp3m.gaia_scan; every 5p/6p/2p floor row, missing = hard error) and scan_file (provenance).
    11-20: a PACKAGE model (v3j2cand) evaluates offsets, zp and the 3x3 noise covariance ONLY through bp3m.gaia_package (the vendored
    package module); n10_all must be the package-template counts and crf3 = Gaia-CRF3 membership by source_id (template quasar_ids)
    for every 5p/6p row with a PM.  1.1 manifest quasar_flag (gaia_crf3): the QSO rows (QSO preparation, quasar rule, anchors) are the
    catalog-matched rows that are Gaia-CRF3 members; catalog-matched rows outside CRF3 are STARS (star preparation, stellar noise terms;
    listed in the sidecar).  A build holds either only package models or none (the QSO row set differs)."""
    from bp3m.gaia_release import table_release as _trel     # keyed on the TABLE (DR3 model builds run with any env)
    if _trel(pd.read_csv(field_csv, nrows=5), default='dr3') == 'dr4':
        raise SystemExit(f'gaia_corrected.build: the v3 / package model copies are DR3 models (Fabricius / k_pos / VB21 / L21); '
                         f'never built on Gaia DR4 (user 12-02) -- {field_csv}')
    check_inputs()
    field_csv, anchors_csv, sample_csv = Path(field_csv), Path(anchors_csv), Path(sample_csv)
    out_dir = Path(out_dir) if out_dir else field_csv.parent / OUT_DIR
    models = models or [m for m in MODELS if MODELS[m][3] == 'real2p']
    kernels = sorted({kernel_name(m) for m in models})
    cals = {k: load_kernel(k) for k in kernels if k not in PACKAGE_KERNELS}
    pkgs = {k: _package(k) for k in kernels if k in PACKAGE_KERNELS}
    if pkgs and len(kernels) != 1:
        raise SystemExit(f'build: package models {sorted(m for m in models if kernel_name(m) in PACKAGE_KERNELS)} cannot share a build with '
                         f'other models (their QSO row sets differ)')
    G0 = _read_big_csv(field_csv)
    if not (G0.source_id.is_unique and (G0.source_id % 128 == 0).all()):
        raise SystemExit(f'{field_csv.name}: source_id integrity')
    S0 = _read_big_csv(sample_csv)
    A = pd.read_csv(anchors_csv, dtype={'source_id': 'int64'}, low_memory=False)
    out_csv = ~A.source_id.isin(G0.source_id)
    if (out_csv & (A.catalog_match.astype(bool) | A.is_qso_anchor.astype(bool))).any():
        raise SystemExit(f'{anchors_csv.name}: catalog-matched QSOs / anchors not in the Gaia CSV')
    dropped_ids = A.source_id[out_csv].astype(np.int64).tolist()
    A = A[~out_csv].reset_index(drop=True)
    qso_ids = set(A.loc[A.catalog_match.astype(bool), 'source_id'])
    qso_not_crf3 = []
    if pkgs:                               # 11-20 (1.1 quasar_flag): quasars = Gaia-CRF3 members only; other catalog-matched rows are stars
        if crf3 is None or crf3_file is None:
            raise SystemExit(f'{field_csv.name}: package models need the CRF3 flags (template quasar_ids)')
        _c = {int(i): bool(v) for i, v in crf3.items()}
        qso_not_crf3 = sorted(int(i) for i in qso_ids if not _c.get(int(i), False))
        qso_ids = {i for i in qso_ids if _c.get(int(i), False)}
        if verbose and qso_not_crf3:
            print(f'  quasar_flag gaia_crf3: {len(qso_not_crf3)} catalog-matched QSO rows are not Gaia-CRF3 -> evaluated as STARS: '
                  f'{qso_not_crf3[:10]}', flush=True)
    # every 5p/6p field row must be in the conditioning sample (its preparation columns come from there); published values
    # must agree (same DR3 rows)
    f56 = G0.astrometric_params_solved.isin([31, 95])
    miss = ~G0.source_id[f56].isin(S0.source_id)
    if miss.any():
        raise SystemExit(f'{field_csv.name}: {int(miss.sum())} 5p/6p field rows are not in the conditioning sample (enlarge it)')
    chk = G0[f56][['source_id', 'pmra', 'parallax', 'ra']].merge(S0[['source_id', 'pmra', 'parallax', 'ra']], on='source_id', suffixes=('', '_s'))
    for c in ('pmra', 'parallax', 'ra'):
        if not np.allclose(chk[c], chk[c + '_s'], rtol=0, atol=1e-6 if c != 'ra' else 1e-9, equal_nan=True):
            raise SystemExit(f'{field_csv.name}: {c} differs between the field CSV and the conditioning sample (different release?)')
    six_u = S0.astrometric_params_solved == 95
    for c in ['pseudocolour_error'] + [f'{p}_pseudocolour_corr' for p in P5] + POS_COLS:
        bad = six_u & S0[c].isna() & S0.pseudocolour.notna()
        if bad.any():
            raise SystemExit(f'conditioning sample: {int(bad.sum())} 6p rows lack {c}')
    del six_u
    # 11-02 memory (Sagittarius_dSph: 13.1 M sample rows, 7.1 M field rows; 56 GB, then 34.5 and 31.5 GB with the full-width
    # sample frames alive together).  The only sample-dependent steps are L21 + cond5 (per-bin centring); they read the
    # COND_COLS columns only and run on the full sample narrowed to those columns.  Every later step (quality cuts,
    # restore_positions, qso_sys) and the v3 domain are row-wise, so they run on the field's rows only (the only rows ever read
    # from the passes), widened back with the untouched columns.  L21 (mode independent) runs once per pass; the passes keep
    # only the columns the covariance assembly reads; the field frame is freed during the passes and read again after them
    # (same file, same parser: identical frame).  Outputs unchanged.
    fsid = G0.source_id.to_numpy(np.int64)
    vals, stats = {}, {}
    modes = sorted({MODELS[m][0] for m in models})
    del G0, f56, miss, chk
    B0 = S0[S0.astrometric_params_solved.isin([31, 95])].reset_index(drop=True); del S0
    Q = B0[B0.source_id.isin(qso_ids)].reset_index(drop=True)
    Q = P.qsosys(P.l21(Q, 'QSOs'), str(QSOSYS)).set_index('source_id')
    base_ra, base_dec = B0.ra.to_numpy(float), B0.dec.to_numpy(float)   # for the 5p/6p-neighbour n10 convention only
    Bx = B0[B0.source_id.isin(fsid)].reset_index(drop=True)               # field rows, every column
    cut = (B0.ruwe < P.RUWE_MAX).to_numpy()
    Bn = B0[[c for c in B0.columns if c in COND_COLS]]; del B0

    def widen(D, X):
        """Field rows of a narrow full-sample pass D + the columns of X (the same rows, same order) it does not have."""
        D = D[D.source_id.isin(fsid)].reset_index(drop=True)
        if not np.array_equal(D.source_id.to_numpy(), X.source_id.to_numpy()):
            raise SystemExit(f'{field_csv.name}: pass rows out of order')
        return pd.concat([D, X[X.columns.difference(D.columns, sort=False)]], axis=1)

    slim = lambda T: T[[c for c in T.columns if c in COV_COLS]]
    T = P.l21(Bn, 'sample')
    for mode in modes:
        b, stats[mode] = P.cond5(T, mode, 'sample (no cuts)')
        vals[mode] = slim(P.qsosys(widen(b, Bx), str(QSOSYS)).set_index('source_id'))
        del b
    del T
    cut0 = P._drop_no_g(Bn[cut].reset_index(drop=True)); del Bn
    MPx = Bx.set_index('source_id').ipd_frac_multi_peak if 'ipd_frac_multi_peak' in Bx.columns else None   # 11-11: k_pm input
    PKx = None
    if pkgs:                                # 11-20: package model inputs, from the package's own download (manifest columns)
        _pc = ['ra', 'dec', 'gmag', 'astrometric_params_solved', 'ruwe', 'ipd_frac_multi_peak']
        _miss = [c for c in _pc if c not in Bx.columns]
        if _miss:
            raise SystemExit(f'{field_csv.name}: package model inputs {_miss} missing from the conditioning sample (download it with the package)')
        PKx = Bx.set_index('source_id')[_pc]
    Cx = P._drop_no_g(Bx[Bx.ruwe < P.RUWE_MAX].reset_index(drop=True)); del Bx
    dom_ids = set(P.apply_quality_cuts(Cx).source_id)          # calibration cuts -> v3_domain (field rows; row-wise)
    T = P.l21(cut0, 'sample'); del cut0
    for k, mode in enumerate(modes):
        a, sa = P.cond5(T, mode, 'sample (cuts)')
        if k == len(modes) - 1:
            del T
        a = P.restore_positions(P.apply_quality_cuts(widen(a, Cx)))
        a = slim(P.qsosys(a, str(QSOSYS)).set_index('source_id'))
        vals[mode], stats[mode] = (a, vals[mode]), dict(calib_sample=sa, extended=stats[mode])
        del a
    del Cx
    G0 = _read_big_csv(field_csv)
    if not (G0.source_id.to_numpy(np.int64) == fsid).all():
        raise SystemExit(f'{field_csv.name}: changed while the table was built')
    # -- per field row
    sid = G0.source_id.to_numpy(np.int64); sol = G0.astrometric_params_solved.to_numpy()
    has = np.isin(sol, [31, 95]) & G0.pmra.notna().to_numpy()
    is_q = np.isin(sid, list(qso_ids)) & has
    in_a = np.isin(sid, vals[modes[0]][0].index.to_numpy()) & has & ~is_q
    in_b = has & ~is_q & ~in_a
    if not np.isin(sid[in_b], vals[modes[0]][1].index.to_numpy()).all():
        raise SystemExit(f'{field_csv.name}: rows missing from the uncut pass')
    src = np.where(is_q, 'qso', np.where(in_a, 'calib_sample', np.where(in_b, 'extended', 'none')))
    Gm = G0.gmag.to_numpy(float)
    star = has & ~is_q
    X0, C5c = {}, None
    for mode in modes:
        Xm = np.full((len(G0), 5), np.nan); Cm = np.full((len(G0), 5, 5), np.nan)
        for m, T in ((in_a, vals[mode][0]), (in_b, vals[mode][1]), (is_q, Q)):
            t = T.loc[sid[m]]
            Xm[m] = t[P5].to_numpy(float); Cm[m] = P.cov(t, P5)
        X0[mode] = Xm
        if C5c is None:
            C5c = Cm
        elif not np.allclose(Cm[has], C5c[has], rtol=1e-10, atol=1e-15):
            raise SystemExit(f'{field_csv.name}: conditioned covariance depends on the centring mode')
    # per kernel: stars' parallax offset, n10 in the kernel's convention, noise covariance
    X, n10, S_new, L, n_bf, clip_info, pkg_info = {}, {}, {}, {}, {}, {}, {}
    for k in kernels:
        if k in PACKAGE_KERNELS:
            pkg = pkgs[k]
            if n10_all is None or n10_file is None or crf3 is None or crf3_file is None:
                raise SystemExit(f'{field_csv.name}: package model {pkg.model_id} needs the package-template n10 counts and the CRF3 flags')
            for what, ser in (('n10 count', n10_all), ('CRF3 flag', crf3)):
                miss = ~np.isin(sid[has], ser.index.to_numpy(np.int64))
                if miss.any():
                    raise SystemExit(f'{field_csv.name}: {int(miss.sum())} 5p/6p rows with a PM have no {what} (rebuild the cache)')
            is_crf3 = np.zeros(len(G0), bool); is_crf3[has] = crf3.loc[sid[has]].to_numpy(bool)
            if (is_q & ~is_crf3).any():
                raise AssertionError('package QSO rows must be Gaia-CRF3 members')
            q_mod = is_q                                 # the model's quasar rows (CRF3 members that are catalog-matched; quasar_flag)
            n = np.zeros(len(G0)); n[has] = n10_all.loc[sid[has]].to_numpy(float)
            is2 = sol == 3
            if is2.any() and np.isin(sid[is2], n10_all.index.to_numpy(np.int64)).all():
                n[is2] = n10_all.loc[sid[is2]].to_numpy(float)
            elif is2.any():
                n[is2] = np.nan
            xin = PKx.loc[sid[has]]
            # 11-23 (ev15): gmag and ruwe are single-precision (REAL) columns in gaiadr3.gaia_source; a field CSV fetched from another
            # mirror / format (Fornax: ESA async, 09-11) carries the same float32 values with a different float64 expansion (<= 1e-6 mag).
            # Compare them at float32 (exact equality there, NaN = NaN); astrometric_params_solved stays exact.  A different release
            # still differs at float32 and stops here.
            for c_s, c_f, f32 in (('gmag', 'gmag', True), ('ruwe', 'ruwe', True),
                                  ('astrometric_params_solved', 'astrometric_params_solved', False)):
                if c_f not in G0.columns:
                    continue
                a_, b_ = xin[c_s].to_numpy(float), G0[c_f].to_numpy(float)[has]
                same = (np.array_equal(a_.astype(np.float32), b_.astype(np.float32), equal_nan=True) if f32
                        else np.array_equal(a_, b_, equal_nan=True))
                if not same:
                    raise SystemExit(f'{field_csv.name}: {c_s} differs between the field CSV and the package download (different release?)')
            # The noise law is evaluated where the package is calibrated (manifest 'domain'): star rows inside the v3 quality domain
            # and the model's quasar rows.  Out-of-domain star rows carry no Gaia astrometry downstream (gaia_model.apply_reference_domain)
            # and keep their conditioned published block (the package is never evaluated outside its domain; nothing clipped / filled).
            ev = has & (np.isin(sid, list(dom_ids)) | q_mod)
            o = pkg.evaluate(PKx.loc[sid[ev]].reset_index(), is_qso=q_mod[ev], n10=n[ev], cov_pop=C5c[ev, 2:, 2:])
            # value offsets (frame cgb21j2, zp) for EVERY star row, from the package's own functions (ra, dec, G only); identical to
            # evaluate() on the evaluated rows (asserted)
            st_ = has & ~is_q                            # stars (incl. catalog-matched non-CRF3 rows: stars under quasar_flag)
            Gp = PKx.gmag.reindex(sid).to_numpy(float)
            zp = np.zeros(len(G0)); bf = np.zeros((len(G0), 2))
            zp[st_] = pkg.V.zp_star(pkg.m, Gp[st_], np.zeros(st_.sum(), bool))
            bf[st_, 0], bf[st_, 1] = pkg.V.frame_delta(pkg.m, PKx.ra.reindex(sid).to_numpy(float)[st_], PKx.dec.reindex(sid).to_numpy(float)[st_],
                                                       Gp[st_], np.zeros(st_.sum(), bool))
            e_st = st_[ev]
            if not (np.array_equal(o['zp'][e_st], zp[ev][e_st]) and np.array_equal(o['dpmra'][e_st], bf[ev, 0][e_st])
                    and np.array_equal(o['dpmdec'][e_st], bf[ev, 1][e_st]) and not o['dpmra'][~e_st].any() and not o['zp'][~e_st].any()):
                raise SystemExit(f'{field_csv.name}: package offsets differ between evaluate() and frame_delta / zp_star')
            n_bf[k] = int((bf != 0).any(axis=1).sum())
            for mode in modes:
                X[mode, k] = X0[mode].copy(); X[mode, k][:, 4] -= zp; X[mode, k][:, 2:4] -= bf
            n[q_mod] = 0.0                               # the model's quasar rule (n10 not used); recorded as 0 like real4c tables
            n10[k] = n
            S = np.full((len(G0), 3, 3), np.nan); S[has] = C5c[has, 2:, 2:]; S[ev] = o['cov']; S_new[k] = S
            L[k] = np.linalg.cholesky(S[has]) @ np.linalg.inv(np.linalg.cholesky(C5c[has, 2:, 2:]))
            pkg_info[k] = dict(is_crf3=is_crf3, mp=np.where(has, PKx.reindex(sid).ipd_frac_multi_peak.to_numpy(float), np.nan),
                               n_quasar_rows_model=int(q_mod.sum()), n_catalog_qso_not_crf3_as_stars=len(qso_not_crf3),
                               quasar_flag=pkg.manifest['quasar_flag']['source'], quality_terms=pkg.V.quality_rule(pkg.m), edges=dict(pkg.m['edges']),
                               n_noise_evaluated=int(ev.sum()), n_out_of_domain_not_evaluated=int((has & ~ev).sum()),
                               covariance_out_of_domain='conditioned published block (package not evaluated outside its calibrated domain; '
                                                        'these rows carry no Gaia astrometry downstream: v3_domain False)',
                               catalog_qso_not_crf3_ids_as_stars=qso_not_crf3, n_crf3_rows=int(is_crf3.sum()),
                               offsets_max_abs=dict(dpmra=float(np.abs(bf[:, 0]).max()), dpmdec=float(np.abs(bf[:, 1]).max()),
                                                    zp=float(np.abs(zp).max())))
            continue
        cal = cals[k]
        zp = np.zeros(len(G0)); zp[star] = GV3.zp_star(cal, Gm[star])
        bf = np.zeros((len(G0), 2))                                # 11-07: CG&B 2021 bright frame (kernels that carry it: real4c)
        if cal.get('bright_frame'):
            dra, dde = BF.bright_frame_delta(G0.ra.to_numpy(float)[star], G0.dec.to_numpy(float)[star], Gm[star])
            bf[star, 0], bf[star, 1] = dra, dde                    # zero for G >= 13; pop_fit: pm_ICRF = pm_DR3 - delta
        n_bf[k] = int((bf != 0).any(axis=1).sum())
        for mode in modes:
            X[mode, k] = X0[mode].copy(); X[mode, k][:, 4] -= zp; X[mode, k][:, 2:4] -= bf
        n = np.zeros(len(G0))
        if KERNELS[k]['n10'] == 'all':
            if n10_all is None or n10_file is None:
                raise SystemExit(f'{field_csv.name}: kernel {k} needs the all-source n10 counts (bp3m.gaia_n10)')
            miss = ~np.isin(sid[star], n10_all.index.to_numpy(np.int64))
            if miss.any():
                raise SystemExit(f'{field_csv.name}: {int(miss.sum())} 5p/6p star rows have no all-source n10 count')
            n[star] = n10_all.loc[sid[star]].to_numpy(float)
            is2 = sol == 3                                    # 11-08: 2p rows carry their all-source n10 too (block_2p floor classes)
            if is2.any():
                m2 = ~np.isin(sid[is2], n10_all.index.to_numpy(np.int64))
                if m2.any():
                    raise SystemExit(f'{field_csv.name}: {int(m2.sum())} 2p rows have no all-source n10 count (rebuild the n10 cache)')
                n[is2] = n10_all.loc[sid[is2]].to_numpy(float)
        else:
            n[has] = GV3.count_n10(G0.ra.to_numpy(float)[has], G0.dec.to_numpy(float)[has], base_ra,
                                   base_dec, cal['n10_radius_arcsec'])
        n[is_q] = 0.0
        n10[k] = n
        S = np.full((len(G0), 3, 3), np.nan)
        ruwe = None                                                # 11-07: 6-term (real4) noise models need RUWE; QSOs := 1 when
        if len(cal['k_pm']) == 6 or len(cal['k_plx']) == 6:        # the calibration's RUWE term is for stars only (as pop_fit)
            ruwe = G0.ruwe.to_numpy(float).copy()
            if cal.get('ruwe_term') == 'stars':
                ruwe[is_q] = 1.0
            if not np.isfinite(ruwe[has]).all():
                raise SystemExit(f'{field_csv.name}: kernel {k}: {int((~np.isfinite(ruwe[has])).sum())} 5p/6p rows without RUWE')
            ruwe = ruwe[has]; clip_info[k] = dict(n_ruwe_clipped=int(((ruwe < RUWE_RANGE[0]) | (ruwe > RUWE_RANGE[1])).sum()),
                                                  n_g_clamped=int((Gm[has] < G_NOISE_MIN).sum()), ruwe_range=list(RUWE_RANGE), g_noise_min=G_NOISE_MIN)
            ruwe = np.clip(ruwe, *RUWE_RANGE)
            Gn = np.where(Gm[has] < G_NOISE_MIN, G_NOISE_MIN, Gm[has])
        else:
            Gn = Gm[has]
        S[has] = GV3.noise_cov(cal, C5c[has, 2:, 2:], Gn, n[has], sol[has], ruwe); S_new[k] = S
        L[k] = np.linalg.cholesky(S[has]) @ np.linalg.inv(np.linalg.cholesky(C5c[has, 2:, 2:]))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = field_csv.name[:-4]
    code = _code_hashes(package=bool(pkgs)) if pkgs and len(kernels) == 1 else _code_hashes()
    created = datetime.datetime.now().isoformat(timespec='seconds')
    written = {}
    for model in models:
        mode, pos, covname, kern = MODELS[model]
        tag = table_tag(model)
        if kern in PACKAGE_KERNELS:
            from . import gaia_package as GP
            pkg = pkgs[kern]; kchoice = GP.current_kpos(pkg)
            pos = 'unit' if kchoice['choice'] == 'none' else 'hst'          # 'hst' = the package position table (kpos_path)
            Xk, Sk, Lk = X[mode, kern], S_new[kern], L[kern]
            cal_name = pkg.manifest['params_file']; cal_sha = pkg.manifest['files'][cal_name]
        else:
            Xk, Sk, Lk, kfile = X[mode, kern], S_new[kern], L[kern], kernel_path(kern)
            cal_name, cal_sha = kfile.name, SHA256[kfile.name]
        out = G0.copy()
        for j, c in enumerate(P5):
            out[f'{c}_orig'] = G0[c]
            out[c] = out[c].astype('float64'); out.loc[has, c] = Xk[has, j]
        out['v3_domain'] = np.isin(sid, list(dom_ids)) & has
        out['value_source'] = src; out['n10'] = n10[kern]; out['gaia_model'] = tag
        if kern in PACKAGE_KERNELS:            # 11-20: package inputs kept for audit (the loader's whitelist ignores them)
            pi = pkg_info[kern]
            out['ipd_frac_multi_peak'] = pi['mp']; out['is_crf3'] = pi['is_crf3']
        fpos = None
        pb = kpos_table(kern).get('pm_block') if (pos == 'hst' and covname == 'v3_noise_cov') else None
        if pb is not None:                                     # 11-11 (user): BP3M-side k_pm on star rows; QSO rows unscaled
            if MPx is None:
                raise SystemExit(f'{field_csv.name}: the position table has a pm_block: ipd_frac_multi_peak missing from the conditioning sample')
            Fk = np.ones((len(G0), 3)); st_ = has & ~is_q & np.isin(sid, list(dom_ids))    # in-domain star rows only: out-of-domain
                                                                                           # rows carry no Gaia astrometry downstream
            Fk[st_] = _pm_factors(pb, Gm[st_], sol[st_], MPx.reindex(sid[st_]).to_numpy(float))
            Sk = Fk[:, :, None] * Sk * Fk[:, None, :]
            Lk = np.linalg.cholesky(Sk[has]) @ np.linalg.inv(np.linalg.cholesky(C5c[has, 2:, 2:]))
            out['k_pm_ra'] = np.where(st_, Fk[:, 0], np.nan); out['k_pm_dec'] = np.where(st_, Fk[:, 1], np.nan)   # NaN = unscaled (QSO / out of domain)
        if covname == 'v3_noise_cov':
            ruwe_pos = np.where(is_q, 1.0, G0.ruwe.to_numpy(float))[has] if 'ruwe_nodes' in (kpos_table(kern) if pos == 'hst' else {}) else None
            fpos, fpos_d = _position_factor_axes(pos, C5c[has], Sk[has], sol[has], Gm[has], kern, ruwe_pos)   # 11-07: + RUWE term (QSOs RUWE := 1); 11-09: per axis
            B = np.zeros((has.sum(), 5, 5)); B[:, 0, 0] = fpos; B[:, 1, 1] = fpos_d; B[:, 2:, 2:] = Lk
            C5v3 = B @ C5c[has] @ np.transpose(B, (0, 2, 1))
            s2r = m2r = None
            if pos == 'hst' and scan_needed(kern):             # 11-09: scan-law floor component -> the rows' DR3 scan moments
                if scan is None or scan_file is None:
                    raise SystemExit(f'{field_csv.name}: the k_pos table has a scan-law floor: DR3 scan moments needed (bp3m.gaia_scan)')
                fl_rows = has | (sol == 3)
                miss = ~np.isin(sid[fl_rows], scan.index.to_numpy(np.int64))
                if miss.any():
                    raise SystemExit(f'{field_csv.name}: {int(miss.sum())} floor rows have no scan-moment record (rebuild the scandir cache)')
                s2r = np.full(len(G0), np.nan); m2r = np.full(len(G0), np.nan)
                s2r[fl_rows] = scan.loc[sid[fl_rows], 'scan_direction_strength_k2'].to_numpy(float)
                m2r[fl_rows] = scan.loc[sid[fl_rows], 'scan_direction_mean_k2'].to_numpy(float)
            Fpos = _position_floor_cov(pos, sol[has], kern, n10=n10[kern][has], s2=None if s2r is None else s2r[has],
                                       m2=None if m2r is None else m2r[has])   # 11-08: n10 classes (QSO rows n10 = 0 -> class 0); 11-09: full 2x2 + scan law
            if Fpos is not None:                               # measured star-common position floor (RA*, Dec), mas
                C5v3[:, :2, :2] += Fpos
            if not np.allclose(C5v3[:, 2:, 2:], Sk[has], rtol=1e-8, atol=1e-14):
                raise SystemExit('v3 block not reproduced')
            if not (np.linalg.eigvalsh(C5v3).min(axis=1) > 0).all():
                raise SystemExit(f'{field_csv.name}: non-PD covariance')
            for c in [f'{p}_error' for p in P5] + [P.corr_col(out, P5[i], P5[j]) for i in range(5) for j in range(i + 1, 5)]:
                out[c] = out[c].astype('float64')
            P.put_cov(out, C5v3, P5, out.index[has])
            b2 = kpos_table(kern).get('block_2p') if pos == 'hst' else None
            if b2 is not None:                                 # 11-08: 2p rows (sol 3): published 2x2 position block x k(G)^2 + floor(n10 class)^2
                is2 = (sol == 3) & np.isfinite(G0.ra_error.to_numpy(float)) & np.isfinite(G0.dec_error.to_numpy(float))
                if not np.isfinite(n10[kern][is2]).all():
                    raise SystemExit(f'{field_csv.name}: {int((~np.isfinite(n10[kern][is2])).sum())} 2p rows without an all-source n10 count')
                g2 = np.clip(Gm[is2], b2['g_nodes'][0], b2['g_nodes'][-1])
                k2 = np.exp(np.interp(g2, b2['g_nodes'], b2['log_k']))
                k2d = np.exp(np.interp(g2, b2['g_nodes'], b2['log_k_dec'])) if 'log_k_dec' in b2 else k2      # 11-09: optional per axis
                F2 = _full_floor(b2['floor_classes'], None, n10_class(n10[kern][is2], b2['floor_classes']['n10_edges']),
                                 None if s2r is None else s2r[is2], None if m2r is None else m2r[is2])   # 11-09: full 2x2 + scan law
                er, ed = G0.ra_error.to_numpy(float)[is2], G0.dec_error.to_numpy(float)[is2]; rho = np.nan_to_num(G0.ra_dec_corr.to_numpy(float)[is2])
                vr, vd, cv = (k2 * er) ** 2 + F2[:, 0, 0], (k2d * ed) ** 2 + F2[:, 1, 1], k2 * k2d * rho * er * ed + F2[:, 0, 1]
                if not ((vr > 0) & (vd > 0) & (cv ** 2 < vr * vd)).all():
                    raise SystemExit(f'{field_csv.name}: non-PD 2p position block')
                out.loc[is2, 'ra_error'] = np.sqrt(vr); out.loc[is2, 'dec_error'] = np.sqrt(vd); out.loc[is2, 'ra_dec_corr'] = cv / np.sqrt(vr * vd)
                out['pos_2p_inflated'] = is2
        p = out_dir / f'{stem}_gaiacorr_{tag}.csv'
        out.to_csv(p, index=False)
        if kern in PACKAGE_KERNELS:
            pprov = pkg.provenance(kpos=kchoice)
            corr = ['l21_zp', '6p_pseudocolour' if mode == 'mp' else '6p_pseudocolour_mc', 'qso_sys',
                    f'package_zp:{pkg.manifest["parallax_zp"]["id"]}', f'package_frame:{pkg.frame_id}']
            kterms = dict(model_id=pkg.model_id, version=pkg.version, bright_frame=pkg.frame_id,
                          n10_sources=pkg.manifest['n10']['sources'], ruwe_term='stars (package quality_terms ruwe stars_only)',
                          quasar_rows=('catalog_match in the anchors file AND Gaia-CRF3 (manifest quasar_flag gaia_crf3, template quasar_ids); '
                                       'other catalog-matched rows are stars'),
                          **{k_: v_ for k_, v_ in pkg_info[kern].items() if k_ not in ('is_crf3', 'mp')})
        else:
            pprov = None
            corr = ((STAR_CORR if mode == 'mp' else ['l21_zp', '6p_pseudocolour_mc', 'qso_sys', 'v3_star_zp'])
                    + (['cgb21_bright_frame'] if cals[kern].get('bright_frame') else []))
            kterms = dict(ruwe_term=cals[kern].get('ruwe_term'), bright_frame=('cgb21' if cals[kern].get('bright_frame') else None),
                          n10_sources=cals[kern].get('n10_sources', '5p6p'), **clip_info.get(kern, {}))
        meta = dict(model=tag, builder='bp3m.gaia_corrected', build_version=BUILD_VERSION, corrections=corr,
                    n_bright_frame_corrected=n_bf[kern],
                    kernel_terms=kterms,
                    corrections_qso_rows=QSO_CORR, covariance=covname, position_inflation=pos,
                    position_table=(dict(file=kpos_path(kern).name, sha256=_sha(kpos_path(kern)), **{k: v for k, v in kpos_table(kern).items() if k != 'provenance'})
                                    if pos == 'hst' else None),
                    position_factor_median_5p_6p=(None if fpos is None else [float(np.median(fpos[sol[has] == 31])),
                                                                              float(np.median(fpos[sol[has] == 95]))]),
                    conditioned_parameters=P5, six_p_mode={'mp': 'exact per-bin weighted-mean preserving (r3b, 10-21)',
                                                           'mc': 'median-centred (the 10-16 kernel-calibration inputs)'}[mode],
                    six_p_stats=stats[mode], kernel=kern, n10_convention=n10_convention(kern),
                    n10_counts=(None if kern not in PACKAGE_KERNELS and KERNELS[kern]['n10'] != 'all' else dict(file=Path(n10_file).name, sha256=_sha(n10_file))),
                    scan_moments=(dict(file=Path(scan_file).name, sha256=_sha(scan_file)) if scan_file is not None else None),
                    source_csv=field_csv.name, sha256_source_csv=_sha(field_csv),
                    conditioning_sample=sample_csv.name, sha256_conditioning_sample=_sha(sample_csv), conditioning_sample_meta=sample_meta,
                    calibration=cal_name, sha256_calibration=cal_sha, qso_sys=QSOSYS.name,
                    sha256_qso_sys=SHA256[QSOSYS.name], code=code, qso_rows='catalog_match in ' + anchors_csv.name,
                    counts={s_: int((out.value_source == s_).sum()) for s_ in ('calib_sample', 'extended', 'qso', 'none')},
                    n_v3_domain=int(out.v3_domain.sum()), created=created)
        if pprov is not None:
            meta.update(gaia_package=pprov, crf3_flags=dict(file=Path(crf3_file).name, sha256=_sha(crf3_file)))
        Path(str(p) + '.json').write_text(json.dumps(meta, indent=1))
        # anchors: astrometric test on this model's values and covariance
        a = A.copy(); m = a.source_id.isin(sid[has]).to_numpy()
        r = pd.Series(np.arange(len(G0)), index=sid).loc[a.source_id[m]].to_numpy()
        Cq = (Sk[r] if covname == 'v3_noise_cov' else
              P.cov(G0.iloc[r], ASTRO) * np.where(sol[r] == 95, MULT6, MULT5)[:, None, None]**2
              + np.diag([FLOOR_PM**2, FLOOR_PM**2, FLOOR_PLX**2]))
        from .pipeline.secular_aberration import secular_aberration_pm
        ab = np.column_stack(secular_aberration_pm(G0.ra.to_numpy(float)[r], G0.dec.to_numpy(float)[r])) / 1e3
        d = Xk[r, 2:] - np.column_stack([ab, np.zeros(len(r))])
        mah = np.sqrt(np.einsum('ni,nij,nj->n', d, np.linalg.inv(Cq), d))
        a['has_5p_solution'] = m
        a['chi2_astrometric'] = np.nan; a.loc[m, 'chi2_astrometric'] = mah
        a['astrometric_pass'] = False; a.loc[m, 'astrometric_pass'] = mah < SIGMA_CUT
        a['is_qso_anchor'] = a.catalog_match.astype(bool) & a.astrometric_pass
        if kern in PACKAGE_KERNELS:            # 11-20: only the model's quasar class (CRF3) can anchor
            a['is_crf3'] = a.source_id.isin(set(sid[pkg_info[kern]['is_crf3']])).to_numpy()
            a['is_qso_anchor'] = a['is_qso_anchor'] & a['is_crf3']
        pa = out_dir / f'{anchors_csv.name[:-4]}_{tag}.csv'
        a.to_csv(pa, index=False)
        Path(str(pa) + '.json').write_text(json.dumps(dict(
            model=tag, builder='bp3m.gaia_corrected', corrections=QSO_CORR,
            covariance=covname + (' (n10 = 0)' if covname != 'published' else ' x Fabricius + VB21 floor'),
            source_anchors=anchors_csv.name, sha256_source_anchors=_sha(anchors_csv), dropped_not_in_gaia_csv=dropped_ids,
            sigma_cut=SIGMA_CUT, source_csv=field_csv.name, sha256_source_csv=_sha(field_csv), calibration=cal_name,
            sha256_calibration=cal_sha, code=code, created=created)
            | ({} if pprov is None else dict(gaia_package=pprov, quasar_noise=f'package evaluate, is_qso = CRF3 members; quality_terms '
                                                                             f'{pkg.V.quality_rule(pkg.m)}')),
            indent=1))
        written[model] = (p, pa)
        if verbose:
            print(f'  {model}: anchors {int(A.is_qso_anchor.sum())} -> {int(a.is_qso_anchor.sum())}; rows {meta["counts"]}; '
                  f'v3 domain {meta["n_v3_domain"]:,}; position factor median 5p / 6p {meta["position_factor_median_5p_6p"]}')
    return written


# -- bp3m_run integration (--gaia_corrected MODEL) ----------------------------------------------------------------------
def default_spec(model: str) -> str:
    """Gaia-model spec that consumes a table: v3 covariances AS GIVEN without the VB21 floor (field modes add floor=modes);
    corrvals keeps bp3m's Fabricius + VB21 inflation (arm A').  All carry L21 (the table has it; never applied twice)."""
    kernel_name(model)
    if kernel_name(model) in PACKAGE_KERNELS:
        return 'cov=as_given;floor=none;zp=l21'
    return 'cov=fab_scalar;floor=diag;zp=l21' if MODELS[model][2] == 'published' else 'cov=as_given;floor=none;zp=l21'


def legacy_anchors(output_dir, field_name, ra, dec, width, height, lib_dir=None) -> Path:
    """The field's QSO vetting on the PUBLISHED values (canonical *_qso_anchors.csv, zp=none): its catalog_match flags define the
    QSO rows; the builder redoes the astrometric test on each model's values.  Runs the vetting if the file is missing."""
    import os
    from .pipeline import qso_vetting as QV
    old = os.environ.get('BP3M_GAIA_MODEL'), os.environ.get('BP3M_GAIA_FILES')
    os.environ['BP3M_GAIA_MODEL'] = 'cov=fab_scalar;floor=diag;zp=none'; os.environ.pop('BP3M_GAIA_FILES', None)
    try:
        p = QV.qso_anchors_path(Path(output_dir) / field_name / 'Gaia', field_name, ra, dec, width, height)
        if not p.exists():
            QV.vet_qso_candidates(field_name=field_name, output_dir=Path(output_dir), ra=ra, dec=dec,
                                  search_width=width, search_height=height, lib_dir=lib_dir)
    finally:
        for k, v in zip(('BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES'), old):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not p.exists():
        raise SystemExit(f'QSO vetting did not produce {p}')
    return p


def ensure_field(field_csv, anchors_csv, ra: float, dec: float, width: float, height: float, model: str,
                 gaia_tap_server: str | None = None) -> Path:
    """The model table for one field Gaia CSV: conditioning sample downloaded (or reused when its sidecar verifies), tables
    built (or reused when every input sha256, the code and BUILD_VERSION match).  Returns the table's path."""
    field_csv, anchors_csv = Path(field_csv), Path(anchors_csv)
    gdir = field_csv.parent; stem = field_csv.name[:-len('_G0.0_gaia.csv')] if field_csv.name.endswith('_G0.0_gaia.csv') else field_csv.stem
    kern = kernel_name(model)
    pkg = _package(kern) if kern in PACKAGE_KERNELS else None       # 11-20: model package (strict load + self-test)
    r = sample_radius_deg(width, height)
    sp = download_conditioning_sample(gdir, stem, ra, dec, r, gaia_tap_server, pkg=pkg)
    tag = table_tag(model)
    out = gdir / OUT_DIR / f'{field_csv.name[:-4]}_gaiacorr_{tag}.csv'
    side = Path(str(out) + '.json')
    code = _code_hashes(package=pkg is not None)
    crf3 = crf3_file = kchoice = None
    if pkg is not None:
        from . import gaia_package as GP
        kchoice = GP.current_kpos(pkg)
        n10, n10_file = ensure_n10_counts(field_csv, sp, pkg=pkg)
        G = pd.read_csv(field_csv, usecols=['source_id', 'pmra', 'astrometric_params_solved'], dtype={'source_id': 'int64'})
        q_sid = G.source_id[G.astrometric_params_solved.isin([31, 95]) & G.pmra.notna()].to_numpy(np.int64)
        crf3, crf3_file = GP.ensure_quasar_ids(pkg, gdir / OUT_DIR / GP.CRF3_DIR, field_csv.name[:-4], q_sid)
    else:
        n10, n10_file = (ensure_n10_counts(field_csv, sp) if KERNELS[kern]['n10'] == 'all' else (None, None))
    scan, scan_file = (ensure_scan_moments(field_csv) if MODELS[model][1] in ('hst', 'pkg') and scan_needed(kern) else (None, None))
    if out.exists() and side.exists():
        m = json.loads(side.read_text())
        if (m.get('build_version') == BUILD_VERSION and m.get('sha256_source_csv') == _sha(field_csv)
                and m.get('sha256_conditioning_sample') == _sha(sp) and m.get('code') == code
                and (m.get('n10_counts') or {}).get('sha256') == (None if n10_file is None else _sha(n10_file))
                and (m.get('scan_moments') or {}).get('sha256') == (None if scan_file is None else _sha(scan_file))
                and (pkg is None or ((m.get('gaia_package') or {}).get('manifest_sha256') == pkg.manifest_sha256
                                     and (m.get('gaia_package') or {}).get('module_sha256') == pkg.module_sha256
                                     and ((m.get('gaia_package') or {}).get('kpos') or {}).get('key') == kchoice['key']
                                     and (m.get('crf3_flags') or {}).get('sha256') == _sha(crf3_file)))
                and json.loads(Path(str(gdir / OUT_DIR / f'{anchors_csv.name[:-4]}_{tag}.csv') + '.json').read_text()).get(
                    'sha256_source_anchors') == _sha(anchors_csv)):
            return out
    meta = json.loads(Path(str(sp) + '.json').read_text())
    w = build(field_csv, anchors_csv, sp, models=[model], sample_meta={k: meta[k] for k in ('ra', 'dec', 'radius_deg', 'n_rows')},
              n10_all=n10, n10_file=n10_file, scan=scan, scan_file=scan_file, crf3=crf3, crf3_file=crf3_file)
    return w[model][0]
