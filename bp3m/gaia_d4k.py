"""Gaia DR4 noise / systematics model d4k in BP3M (user 12-09: d4k replaces the interim x1.165 as THE DR4 Gaia model).

The model is consumed ONLY through its package (pop_fit_review/freeze_d4k_<version>/, schema d4k-pkg-1), never re-implemented:
  - the package directory is a REQUIRED setting (--gaia_d4k_package or env BP3M_GAIA_D4K_PACKAGE): no default, no fallback;
  - load() checks SHA256SUMS (every listed file, the manifest included), pins the manifest sha256 per version (PINNED), then imports
    the package's OWN d4k.py by path (after its sha256 check) and runs its strict loader d4k.load (manifest keys / terms / frame / sha256
    of every file + the self-test on the package test table at the manifest tolerances).  Unknown schema / model id / version = refused;
  - version, manifest and module sha256, the domain policy and the self-test residuals go into run_config (provenance()).

Per-source inputs: the sidecar <stem>_gaia_d4kin_v2.parquet + .json next to each DR4 cone (d4kin_1208/scripts/build_d4kin_v2.py):
n10 / d_nn (all gaia_source rows within 10"), scan_sig35 / scan_nots (spurious_signal), ipd_gof_harmonic_phase, d4k_eligible,
corrupt_G, n10 domain flags.  Every other input comes from the cone itself (float64), is_qso = gaia_crf_source (Gaia-CRF4, DR4 sidecar).
A missing sidecar, a sidecar of another cone, a cone row absent from it, or a NaN input not listed by the sidecar's .unavailable.csv is a
HARD ERROR (no defaults, no fallback to x1.165).

Rows (README "Order of operations"; user decisions 12-09 D1-D4):
  d4k                    main-AGIS 6p (astrometric_params 95, astro_pipeline 3, quality_flag 0, not corrupt_G), inside the domain:
                         parallax = parallax - tentative_parallax_bias - mean_plx - zp_star;  pm = pm - mean_pm  (CATALOGUE frame: Gaia's
                         glide G0 is KEPT -- BP3M's DR4 QSO anchors carry the same G0 as their secular-aberration prior, 5.83 uas/yr toward
                         (268.5, -32.2) deg = d4k_frame.json G0);  5x5 covariance = catalogue position block, d4k (pmra, pmdec, parallax)
                         block, position x (pm, plx) cross terms x k_c (README "5D propagation").  Encoded back into *_error / *_corr.
  2p                     astrometric_params 3: catalogue position errors, no d4k and no x1.165 (position anchors).
  excluded_*             6p rows that may not be references: corrupt_G / not main AGIS (d4k refuses them), an input the archive does not
                         have (listed by the sidecar; D2), or OUTSIDE the d4k calibration domain (any d4k.FLAG_OUT_OF_DOMAIN bit: G range,
                         n10 > 137, star RUWE, multi-peak, visibility periods; D3/D4, user rule 11-11).  The ROW is kept (matching,
                         photometry) with its catalogue values; bp3m.gaia_model.apply_reference_domain blanks its Gaia astrometry.
                         Domain policy 'keep_flagged' (recorded, non-default) keeps out-of-domain rows as d4k references instead.
  80 <= n10 <= 137       d4k rows, low confidence: column d4k_n10_low_conf, counted.

Correlated field term (d4k.field_cov: large kernel + curl PM field) -> Gaia field modes (bp3m.gaia_model.FieldModes, floor=modes):
M = 0 (d4k gives the kernel unconditioned), W = Nystroem projection of each kernel on an inducing grid (per kernel, amplitude-
separable), truncated at 99.9 % of the trace, R = the exact per-source 3x3 remainder (marginals exact).  Checked against the exact
field_cov on a random subsample: max |K - K_modes| / max |K| > MODE_TOL (1e-3) is a hard error.

Public API for code outside BP3M (ground x,y calibration, Roman, Rubin): reference_table(cone) and propagate(df, t_jyear, tele_xyz)."""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ENV_PACKAGE = 'BP3M_GAIA_D4K_PACKAGE'
ENV_DOMAIN = 'BP3M_GAIA_D4K_DOMAIN'
DOMAIN_POLICIES = ('exclude', 'keep_flagged')
DEFAULT_DOMAIN = 'exclude'                      # user 12-09 (D3 / D4; standing rule 11-11)
SCHEMA = 'd4k-pkg-1'
MODEL_ID = 'd4k'
# version -> manifest sha256 of the ONE package directory BP3M is integrated and tested against.  A new release (1.0) = one line
# here after tests/test_gaia_d4k_1209.py passes on it.  Anything else is refused.
PINNED = {'0.9.0-provisional': 'babbc03041865c8684969af8a3d01ee0a5a16875b90745c838aac85f3737b2e4'}
SIDECAR_SUFFIX = '_gaia_d4kin_v2'
SIDECAR_DEFS = 'pre-manifest 12-08 v2'
COPY_TAG = 'd4k'
BUILD_VERSION = 1
MODE_TOL = 1e-3
MODES_VERSION = 1
LOW_CONF_N10 = (80, 137)
P5 = ('ra', 'dec', 'pmra', 'pmdec', 'parallax')       # BP3M 5x5 order (ra*, dec, pmra, pmdec, parallax)
CORR_COLS = {(0, 1): 'ra_dec_corr', (0, 2): 'ra_pmra_corr', (0, 3): 'ra_pmdec_corr', (0, 4): 'ra_parallax_corr',
             (1, 2): 'dec_pmra_corr', (1, 3): 'dec_pmdec_corr', (1, 4): 'dec_parallax_corr',
             (2, 3): 'pmra_pmdec_corr', (2, 4): 'parallax_pmra_corr', (3, 4): 'parallax_pmdec_corr'}
ERR_COLS = ('ra_error', 'dec_error', 'pmra_error', 'pmdec_error', 'parallax_error')
SIDE_ONLY = ('n10', 'd_nn', 'scan_sig35', 'scan_nots')          # always from the sidecar (derived inputs)
SIDE_FILL = ('ipd_gof_harmonic_phase',)                          # from the sidecar when the cone lacks the column
STATUS_D4K, STATUS_2P = 'd4k', '2p'
D4K_COLS = ('d4k_status', 'd4k_flags', 'd4k_flag_names', 'd4k_n10', 'd4k_n10_low_conf', 'd4k_k_pmra', 'd4k_k_pmdec', 'd4k_k_plx')


class D4KError(SystemExit):
    pass


def _sha(p) -> str:
    from .file_hash import sha256 as _fh      # 12-16 ramfix: memoised (same digest)
    return _fh(p)


def _md5(p) -> str:
    from .file_hash import md5 as _fh         # 12-16 ramfix: memoised (same digest)
    return _fh(p)


# ── package ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def package_dir(path=None) -> Path:
    p = path or os.environ.get(ENV_PACKAGE)
    if not p:
        raise D4KError(f'Gaia DR4 model d4k: package directory required (--gaia_d4k_package PATH or {ENV_PACKAGE}); '
                       f'no default, no fallback to the interim x1.165')
    p = Path(p).resolve()
    if not (p / 'manifest.json').is_file() or not (p / 'SHA256SUMS').is_file():
        raise D4KError(f'{p}: not a d4k package (manifest.json / SHA256SUMS missing)')
    return p


def _check_sums(d: Path) -> dict:
    sums = {}
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            sums[n.strip()] = h
    if 'manifest.json' not in sums:
        raise D4KError(f'{d}/SHA256SUMS does not list manifest.json')
    for n, h in sums.items():
        f = d / n
        if not f.is_file():
            raise D4KError(f'{d}: {n} listed in SHA256SUMS is missing')
        if _sha(f) != h:
            raise D4KError(f'{d}: {n} sha256 differs from SHA256SUMS (modified package)')
    return sums


class Package:
    """A verified d4k package: .V (the package's own d4k.py), .m (V.load result, self-test done)."""

    def __init__(self, path, self_test: bool = True):
        d = package_dir(path)
        sums = _check_sums(d)
        M = json.loads((d / 'manifest.json').read_text())
        if M.get('schema_version') != SCHEMA or M.get('model_id') != MODEL_ID or M.get('data_release') != 'DR4':
            raise D4KError(f'{d}: schema {M.get("schema_version")!r} / model {M.get("model_id")!r} / release {M.get("data_release")!r} '
                           f'is not a package this consumer implements ({SCHEMA}, {MODEL_ID}, DR4)')
        ver = str(M.get('version'))
        man_sha = sums['manifest.json']
        if ver not in PINNED:
            raise D4KError(f'{d}: d4k version {ver!r} is not integrated in BP3M (pinned: {sorted(PINNED)}); add its manifest sha256 to '
                           f'bp3m.gaia_d4k.PINNED after tests/test_gaia_d4k_1209.py passes on it')
        if PINNED[ver] != man_sha:
            raise D4KError(f'{d}: manifest sha256 {man_sha} is not the pinned d4k {ver} manifest {PINNED[ver]}')
        mod = d / 'd4k.py'
        if sums.get('d4k.py') != _sha(mod) or M['files'].get('d4k.py') != sums.get('d4k.py'):
            raise D4KError(f'{d}: d4k.py sha256 does not match SHA256SUMS / manifest')
        spec = importlib.util.spec_from_file_location(f'bp3m_d4k_{man_sha[:16]}', mod)
        V = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(V)
        for a in ('load', 'evaluate', 'field_cov', 'PERM', 'POP', 'FLAG_OUT_OF_DOMAIN', 'FLAG_N10', 'FLAG_NAMES', 'INPUTS', 'NAN_OK', 'ModelError'):
            if not hasattr(V, a):
                raise D4KError(f'{mod}: no {a} (not the d4k API this consumer implements)')
        if list(V.POP) != ['pmra', 'pmdec', 'plx']:
            raise D4KError(f'{mod}: pop order {V.POP} != (pmra, pmdec, plx)')
        try:
            m = V.load(str(d), self_test=self_test)
        except V.ModelError as ex:
            raise D4KError(f'd4k package {d} REFUSED by its strict loader: {ex}') from None
        thr = m['domain']['flag_thresholds']
        if int(round(float(thr['n10_max']))) != LOW_CONF_N10[1]:
            raise D4KError(f'{d}: n10 flag threshold {thr["n10_max"]} is not the 137 this consumer was written for')
        self.path, self.V, self.m, self.manifest = d, V, m, M
        self.version, self.manifest_sha256, self.module_sha256 = ver, man_sha, sums['d4k.py']
        self.self_test = m.get('self_test')

    @property
    def tag(self) -> str:
        return f'{MODEL_ID}_{self.version}'

    def provenance(self) -> dict:
        M = self.manifest
        return dict(model_id=MODEL_ID, version=self.version, status=M.get('status'), package_dir=str(self.path),
                    manifest_sha256=self.manifest_sha256, module_sha256=self.module_sha256, params_sha256=M['files'].get(M['params_file']),
                    frame_id=M['frame']['id'], parallax_zp_id=M['parallax_zp']['id'], data_release='DR4', ref_epoch=2017.5,
                    frame_choice='catalogue frame: pm_corr = pm - mean_pm (Gaia glide G0 kept; BP3M DR4 QSO anchors expect G0)',
                    terms=list(M['terms']), self_test=self.self_test, domain_policy=domain_policy(),
                    incompatible_consumer_terms=sorted(M.get('incompatible_consumer_terms', {})))

    def key(self) -> str:
        return f'{self.tag}|manifest={self.manifest_sha256}|module={self.module_sha256}|domain={domain_policy()}'


_CACHE: dict = {}


def load(path=None, self_test: bool = True) -> Package:
    d = package_dir(path)
    k = (str(d), bool(self_test))
    if k not in _CACHE:
        _CACHE[k] = Package(d, self_test=self_test)
    return _CACHE[k]


def set_package(path) -> Package:
    pkg = load(path)
    os.environ[ENV_PACKAGE] = str(pkg.path)
    return pkg


def active() -> bool:
    return bool(os.environ.get(ENV_PACKAGE))


def domain_policy() -> str:
    v = os.environ.get(ENV_DOMAIN) or DEFAULT_DOMAIN
    if v not in DOMAIN_POLICIES:
        raise D4KError(f'{ENV_DOMAIN}={v!r}: not one of {DOMAIN_POLICIES}')
    return v


def set_domain_policy(v: "str | None") -> str:
    v = v or DEFAULT_DOMAIN
    if v not in DOMAIN_POLICIES:
        raise D4KError(f'--gaia_d4k_domain {v!r}: not one of {DOMAIN_POLICIES}')
    os.environ[ENV_DOMAIN] = v
    return v


# ── sidecar ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def sidecar_path(cone) -> Path:
    c = Path(cone)
    if not c.name.endswith('_gaia.csv'):
        raise D4KError(f'{c}: not a DR4 cone (<stem>_gaia.csv)')
    return c.parent / (c.name[:-len('_gaia.csv')] + SIDECAR_SUFFIX + '.parquet')


def _autobuild_on() -> bool:
    """12-16 store3: build a MISSING d4kin sidecar from local files (BP3M_D4KIN_AUTOBUILD=1, or the Gaia store on)."""
    if os.environ.get('BP3M_D4KIN_AUTOBUILD') == '1':
        return True
    from . import gaia_store as _GS
    return _GS.enabled()


def _autobuild_sidecar(cone: Path, sp: Path, sj: Path) -> None:
    """The d4kin cache-mode builder (bp3m/store_tools/build_d4kin_v2d_store.py: local files only -- the DR4 mirror, the TAP-derived
    spurious_signal index for requested ids and the mirror's SpuriousSignal for the rest; no network) on this cone, under an exclusive lock next to it (a concurrent run waits, then reads the finished sidecar).  An existing
    sidecar is never rebuilt; any builder error is a hard error."""
    import fcntl
    import subprocess
    import sys
    from .pipeline import download_gaia_dr4_local as _lq
    if not _lq.enabled():
        raise D4KError(f'Gaia DR4 d4k inputs missing for {cone.name}: building them from the ESA / TAP services (server mode) is not '
                       f'implemented yet -- pass --gaia_data_path PATH (local Gaia DR4 archive); nothing is skipped')
    lock = cone.parent / f'.{cone.name}.d4kin.lock'
    with open(lock, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        if sp.is_file() and sj.is_file():
            return
        script = Path(__file__).parent / 'store_tools' / 'build_d4kin_v2d_store.py'
        procs = os.environ.get('BP3M_D4KIN_PROCS', '4')
        print(f'  [d4k] d4kin inputs missing for {cone.name}: building them from the local DR4 mirror ({script.name}, procs {procs})',
              flush=True)
        import shutil
        import time
        from . import gaia_store_build as _GSB
        from . import gaia_store as _GS
        _wb = os.environ.get('BP3M_D4KIN_AUTOBUILD_WORK') or (str(Path(os.environ[_GS.ENV_ROOT]) / 'autobuild_work')
                                                              if os.environ.get(_GS.ENV_ROOT) else str(cone.parent / '.d4kin_autobuild'))
        work = Path(_wb) \
            / f"{time.strftime('%m%d_%H%M%S')}_{os.getpid()}_{cone.name[:-len('.csv')]}"
        work.mkdir(parents=True)
        base, extra = _GSB.spur_subset(work, [cone])          # TAP-derived values of this cone's requested ids (local files)
        env = {k: v for k, v in os.environ.items() if k != 'BP3M_STORE_SPUR_INDEX'}
        if base:
            env['BP3M_STORE_SPUR_INDEX'] = base           # the pinned TAP values (--gaia_spur_pinned) of this cone's requested ids
        rc = subprocess.call([sys.executable, '-u', str(script), 'cache', str(cone), '--procs', procs] + (['--spur-extra', *extra] if extra else []),
                             stdin=subprocess.DEVNULL, env=env)
        if rc != 0:
            raise D4KError(f'd4kin build for {cone.name} failed (rc {rc}); nothing is used (no fallback; work folder {work} kept)')
        shutil.rmtree(work)


def read_sidecar(cone) -> "tuple[pd.DataFrame, dict, set]":
    """(sidecar rows indexed by source_id, its JSON, source_ids the builder listed as unavailable in the archive).  Hard errors: missing
    files, another cone's sidecar, wrong definitions, id integrity."""
    cone = Path(os.path.abspath(cone))           # NOT resolved: the sidecar lives next to the path given (links allowed)
    sp = sidecar_path(cone)
    sj = Path(str(sp)[:-len('.parquet')] + '.json')
    if (not sp.is_file() or not sj.is_file()) and _autobuild_on():
        _autobuild_sidecar(cone, sp, sj)
    if not sp.is_file() or not sj.is_file():
        raise D4KError(f'Gaia DR4 d4k inputs missing for {cone.name}: {sp.name} (+ .json) not found; build it with '
                       f'd4kin_1208/scripts/build_d4kin_v2.py cache {cone} (no fallback)')
    meta = json.loads(sj.read_text())
    if not str(meta.get('definitions_version', '')).startswith(SIDECAR_DEFS) or meta.get('mode') != 'cache':
        raise D4KError(f'{sj.name}: definitions {meta.get("definitions_version")!r} / mode {meta.get("mode")!r}; need {SIDECAR_DEFS!r} cache mode')
    if Path(meta.get('input', '')).resolve() != cone.resolve():
        raise D4KError(f'{sj.name}: built from {meta.get("input")}, not {cone}')
    if Path(meta.get('output', '')).name != sp.name:
        raise D4KError(f'{sj.name}: records output {meta.get("output")}, not {sp.name}')
    S = pd.read_parquet(sp)
    sid = S['source_id'].to_numpy()
    if sid.dtype != np.int64 or len(np.unique(sid)) != len(sid) or not (sid % 128 == 0).all() or (sid <= 0).any():
        raise D4KError(f'{sp.name}: source_id integrity (int64, unique, % 128 == 0)')
    if int(meta.get('n_rows', -1)) != len(S):
        raise D4KError(f'{sp.name}: {len(S)} rows, the JSON records {meta.get("n_rows")}')
    unav = set()
    uf = meta.get('unavailable_file')
    if uf:
        up = sp.parent / Path(uf).name
        if not up.is_file():
            raise D4KError(f'{sj.name}: unavailable list {up.name} missing')
        U = pd.read_csv(up, dtype={'source_id': np.int64})
        unav = set(int(i) for i in U['source_id'])
    return S.set_index('source_id'), meta, unav


# ── evaluation on a DR4 table ────────────────────────────────────────────────────────────────────────────────────────────────
def _cov5_from_cols(df) -> np.ndarray:
    n = len(df)
    s = np.stack([df[c].to_numpy(float) for c in ERR_COLS], 1)
    C = np.zeros((n, 5, 5))
    for i in range(5):
        C[:, i, i] = s[:, i] ** 2
    for (i, j), c in CORR_COLS.items():
        v = df[c].to_numpy(float) * s[:, i] * s[:, j]
        C[:, i, j] = C[:, j, i] = v
    return C


def _is_qso(df, cone) -> np.ndarray:
    if 'gaia_crf_source' in df.columns:
        v = df['gaia_crf_source']
    else:
        from . import gaia_dr4_inputs as GI
        ex, _, _ = GI.load_sidecar(Path(cone))
        ex = ex.set_index('source_id')
        miss = ~df['source_id'].isin(ex.index)
        if miss.any():
            raise D4KError(f'{Path(cone).name}: {int(miss.sum())} rows not in the DR4 extra sidecar (gaia_crf_source)')
        if 'gaia_crf_source' not in ex.columns:
            raise D4KError(f'{Path(cone).name}: DR4 extra sidecar has no gaia_crf_source (is_qso; no default)')
        v = ex['gaia_crf_source'].reindex(df['source_id'].to_numpy())
    from .gaia_dr4_inputs import _bool
    return _bool(pd.Series(v).fillna(False).to_numpy(), 'gaia_crf_source')


def correct(df: pd.DataFrame, cone, pkg: "Package | None" = None, policy: "str | None" = None, sidecar=None) -> "tuple[pd.DataFrame, dict]":
    """d4k on the rows of a DR4 cone-format table read from `cone` (the cone itself, read with pd.read_csv or gaia_quality.read_gaia_csv;
    2p_flagged rows allowed).  Returns (corrected copy, counts).  See the module docstring for the row rules."""
    pkg = pkg or load()
    policy = policy or domain_policy()
    if policy not in DOMAIN_POLICIES:
        raise D4KError(f'd4k domain policy {policy!r} not in {DOMAIN_POLICIES}')
    V = pkg.V
    for c in ('d4k_status', 'zp_tpb', 'zp_l21', 'parallax_orig'):
        if c in df.columns:
            raise D4KError(f'{Path(cone).name}: table already carries {c} (corrected copy): d4k is applied to the catalogue values only, once')
    if 'gaia_release' in df.columns and set(df['gaia_release'].dropna().astype(str).str.lower()) - {'dr4'}:
        raise D4KError(f'{Path(cone).name}: d4k is a Gaia DR4 model; this table is not DR4 (refused)')
    ep = pd.to_numeric(df['ref_epoch'], errors='coerce').to_numpy(float) if 'ref_epoch' in df.columns else None
    if ep is None or (np.isfinite(ep) & (np.abs(ep - 2017.5) > 1e-9)).any():
        raise D4KError(f'{Path(cone).name}: ref_epoch must be the DR4 2017.5 on every row (never re-epoched)')
    S, smeta, unav = sidecar if sidecar is not None else read_sidecar(cone)   # 12-16 ramfix4: a chunked caller passes it once
    df = df.reset_index(drop=True).copy()
    sid = df['source_id'].to_numpy()
    if sid.dtype != np.int64:
        raise D4KError(f'{Path(cone).name}: source_id must be int64')
    miss = ~np.isin(sid, S.index.to_numpy())
    if miss.any():
        raise D4KError(f'{Path(cone).name}: {int(miss.sum())} rows absent from {sidecar_path(cone).name} (stale sidecar; rebuild)')
    Sx = S.reindex(sid)
    n = len(df)
    ap = pd.to_numeric(df['astrometric_params'], errors='coerce').to_numpy()
    if (ap != Sx['astrometric_params'].to_numpy()).any():
        raise D4KError(f'{Path(cone).name}: astrometric_params differ between the cone and the d4k sidecar')
    six = ap == 95
    two = ap == 3
    if (~six & ~two).any():
        raise D4KError(f'{Path(cone).name}: {int((~six & ~two).sum())} rows neither 2p (3) nor 6p (95)')
    elig_rule = six & (pd.to_numeric(df['astro_pipeline']).to_numpy() == 3) & (pd.to_numeric(df['quality_flag']).to_numpy() == 0) \
        & ~Sx['corrupt_G'].to_numpy(bool)
    elig = Sx['d4k_eligible'].to_numpy(bool)
    if (elig != elig_rule).any():
        raise D4KError(f'{Path(cone).name}: sidecar d4k_eligible differs from the rule on {int((elig != elig_rule).sum())} rows')
    status = np.where(two, STATUS_2P, 'excluded_not_eligible').astype(object)
    status[six & Sx['corrupt_G'].to_numpy(bool)] = 'excluded_corrupt_G'
    # inputs: the cone (float64) except the sidecar-only derived columns
    data = {}
    for k in V.INPUTS:
        if k == 'source_id':
            data[k] = sid
        elif k == 'is_qso':
            data[k] = _is_qso(df, cone)
        elif k == 'astrometric_params_solved':
            data[k] = ap.astype(float)
        elif k == 'phot_g_mean_mag':
            data[k] = df['gmag'].to_numpy(float)
        elif k in SIDE_ONLY or (k in SIDE_FILL and k not in df.columns):
            data[k] = Sx[k].to_numpy(float)
        elif k in df.columns:
            data[k] = pd.to_numeric(df[k], errors='coerce').to_numpy(float)
        else:
            raise D4KError(f'{Path(cone).name}: d4k input {k!r} missing from the cone and the sidecar (no default)')
    if not (Sx['n10'][six].to_numpy(float) >= 0).all():
        raise D4KError(f'{Path(cone).name}: 6p rows without n10 in the sidecar')
    # D2: an input the ARCHIVE does not have (listed by the builder) -> excluded; any other NaN -> hard error
    bad = np.zeros(n, bool)
    q = data['is_qso']
    for k in V.INPUTS:
        if k in ('source_id', 'is_qso') or k in V.NAN_OK:
            continue
        b = ~np.isfinite(np.asarray(data[k], float))
        if k == 'ipd_gof_harmonic_amplitude':
            b &= ~q
        bad |= b
    bad &= elig
    if bad.any():
        listed = np.isin(sid, np.fromiter(unav, np.int64, len(unav))) if unav else np.zeros(n, bool)
        if (bad & ~listed).any():
            raise D4KError(f'{Path(cone).name}: {int((bad & ~listed).sum())} d4k-eligible rows with a non-finite input that the sidecar does '
                           f'not list as unavailable (first {sid[bad & ~listed][:5].tolist()}): hard error (no fallback)')
        status[bad] = 'excluded_input_unavailable'
    ev = elig & ~bad
    flags = np.zeros(n, np.int64)
    out = {}
    if ev.any():
        sub = {k: (np.asarray(v)[ev]) for k, v in data.items()}
        try:
            o = V.evaluate(pkg.m, sub)                       # colour_rule = 'calibration' (decided 12-08)
        except V.ModelError as ex:
            raise D4KError(f'{Path(cone).name}: d4k.evaluate refused: {ex}') from None
        flags[ev] = o['flags']
        ood = np.zeros(n, bool); ood[ev] = o['out_of_domain']
        use = ev & ~ood if policy == 'exclude' else ev
        status[ev & ood & (policy == 'exclude')] = 'excluded_domain'
        status[use] = STATUS_D4K
        # corrected astrometry + 5x5 on the rows used
        u_in_ev = use[ev]
        idx = np.flatnonzero(use)
        S5 = _cov5_from_cols(df.iloc[idx])
        kpop = np.exp(o['logk'][pkg.V.PERM]).T[u_in_ev]       # (m, 3) pop order (pmra, pmdec, plx)
        C5 = np.zeros_like(S5)
        C5[:, :2, :2] = S5[:, :2, :2]
        C5[:, 2:, 2:] = o['cov'][u_in_ev]
        C5[:, :2, 2:] = S5[:, :2, 2:] * kpop[:, None, :]
        C5[:, 2:, :2] = np.transpose(C5[:, :2, 2:], (0, 2, 1))
        ev_pos = np.flatnonzero(ev)
        out = dict(o=o, ev=ev, use=use, idx=idx, C5=C5, kpop=kpop, u_in_ev=u_in_ev, ev_pos=ev_pos)
    # write the table
    for c in ('parallax', 'pmra', 'pmdec'):
        df[f'{c}_orig'] = df[c].to_numpy(float)
    for c in ERR_COLS + tuple(CORR_COLS.values()):
        df[f'{c}_cat'] = df[c].to_numpy(float)
    df['d4k_mean_pmra'] = np.nan; df['d4k_mean_pmdec'] = np.nan; df['d4k_mean_plx'] = np.nan; df['d4k_zp_star'] = np.nan
    df['zp_tpb'] = np.nan
    df['d4k_k_pmra'] = np.nan; df['d4k_k_pmdec'] = np.nan; df['d4k_k_plx'] = np.nan
    for c in ('pmra', 'pmdec', 'plx'):
        df[f'd4k_floor2_{c}'] = np.nan; df[f'd4k_crowd2_{c}'] = np.nan
    if out:
        o, idx, uin = out['o'], out['idx'], out['u_in_ev']
        df.loc[idx, 'parallax'] = o['plx_corr'][uin]
        df.loc[idx, 'pmra'] = o['pmra_corr'][uin]
        df.loc[idx, 'pmdec'] = o['pmdec_corr'][uin]
        df.loc[idx, 'zp_tpb'] = data['tentative_parallax_bias'][idx]
        df.loc[idx, 'd4k_mean_pmra'] = o['mean'][uin, 0]; df.loc[idx, 'd4k_mean_pmdec'] = o['mean'][uin, 1]
        df.loc[idx, 'd4k_mean_plx'] = o['mean'][uin, 2]; df.loc[idx, 'd4k_zp_star'] = o['zp_star'][uin]
        df.loc[idx, 'd4k_k_pmra'] = out['kpop'][:, 0]; df.loc[idx, 'd4k_k_pmdec'] = out['kpop'][:, 1]; df.loc[idx, 'd4k_k_plx'] = out['kpop'][:, 2]
        for j, c in enumerate(('plx', 'pmra', 'pmdec')):                 # calibration order of floor2 / crowd2
            df.loc[idx, f'd4k_floor2_{c}'] = o['floor2'][j][uin]; df.loc[idx, f'd4k_crowd2_{c}'] = o['crowd2'][j][uin]
        C5 = out['C5']
        sg = np.sqrt(np.diagonal(C5, axis1=1, axis2=2))
        for i, c in enumerate(ERR_COLS):
            df.loc[idx, c] = sg[:, i]
        for (i, j), c in CORR_COLS.items():
            df.loc[idx, c] = C5[:, i, j] / (sg[:, i] * sg[:, j])
    n10 = Sx['n10'].to_numpy(float)
    df['d4k_status'] = status
    df['d4k_flags'] = flags
    df['d4k_flag_names'] = [';'.join(V.flag_names(f)) if f else '' for f in flags]
    df['d4k_n10'] = np.where(six, n10, np.nan)
    df['d4k_n10_low_conf'] = six & (n10 >= LOW_CONF_N10[0]) & (n10 <= LOW_CONF_N10[1])
    df['gaia_model'] = f'release=dr4;zp=d4k;d4k={pkg.version}'
    counts = summarize(df, V)
    counts['sidecar'] = sidecar_path(cone).name
    counts['sidecar_sha256'] = _sha(sidecar_path(cone))
    counts['n_unavailable_listed'] = len(unav)
    if out:
        k_d4k = out['kpop']
        k_cat = np.sqrt(np.diagonal(out['C5'], axis1=1, axis2=2))[:, 2:] / np.stack(
            [df.loc[out['idx'], c + '_cat'].to_numpy(float) for c in ('pmra_error', 'pmdec_error', 'parallax_error')], 1)
        counts['median_k_pmra_pmdec_plx'] = [float(np.median(k_d4k[:, j])) for j in range(3)]
        counts['median_sigma_ratio_vs_catalogue_pmra_pmdec_plx'] = [float(np.median(k_cat[:, j])) for j in range(3)]
        counts['interim_factor_replaced'] = 1.165
    return df, counts


def summarize(df, V=None) -> dict:
    st = df['d4k_status'].astype(str)
    six = st != STATUS_2P
    c = {'n_rows': int(len(df)), 'n_2p': int((~six).sum()), 'n_6p': int(six.sum()),
         'status': {k: int(v) for k, v in st.value_counts().items()}}
    n6 = max(int(six.sum()), 1)
    c['frac_of_6p'] = {k: v / n6 for k, v in c['status'].items() if k != STATUS_2P}
    c['n_n10_low_conf_d4k'] = int((df['d4k_n10_low_conf'].to_numpy(bool) & (st == STATUS_D4K)).sum())
    if V is not None:
        f = df['d4k_flags'].to_numpy(np.int64)
        c['flag_counts_evaluated'] = {nm: int(((f & b) > 0).sum()) for b, nm in V.FLAG_NAMES.items()}
        dom = st == 'excluded_domain'
        c['excluded_domain_by_flag'] = {nm: int((((f & b) > 0) & dom).sum()) for b, nm in V.FLAG_NAMES.items()
                                        if b & V.FLAG_OUT_OF_DOMAIN}
    return c


# ── corrected copy (the table every BP3M stage reads through the Gaia override) ─────────────────────────────────────────────
def copy_path(cone, pkg: "Package | None" = None, policy: "str | None" = None) -> Path:
    pkg = pkg or load(); policy = policy or domain_policy()
    c = Path(cone)
    stem = c.name[:-len('_gaia.csv')]
    return c.parent / 'corrected' / f'{stem}_gaiacorr_{COPY_TAG}_{pkg.version}_{policy}.csv'


def build_copy(cone, force: bool = False, verbose: bool = True) -> Path:
    """Write (or reuse, when its sidecar verifies) the d4k copy of one DR4 cone: Gaia_dr4/corrected/<stem>_gaiacorr_d4k_<ver>_<policy>.csv
    + .json (stamped dr4, zp d4k, source + md5, d4k inputs sidecar sha256, package provenance, counts)."""
    from . import gaia_release as _gr
    pkg = load(); policy = domain_policy()
    cone = Path(os.path.abspath(cone))           # NOT resolved: the copy goes next to the path given
    _gr.check_stamp(cone, 'd4k source table', 'dr4')
    out = copy_path(cone, pkg, policy); side = Path(str(out) + '.json')
    m5 = _md5(cone); ssha = _sha(sidecar_path(cone)) if sidecar_path(cone).exists() else None
    if out.exists() and side.exists() and not force:
        meta = json.loads(side.read_text())
        if (meta.get('source_md5') == m5 and meta.get('build_version') == BUILD_VERSION and meta.get('d4k_inputs_sha256') == ssha
                and (meta.get('d4k_package') or {}).get('manifest_sha256') == pkg.manifest_sha256 and meta.get('d4k_domain_policy') == policy
                and meta.get('copy_md5') == _md5(out)):
            return out
    df = pd.read_csv(cone, dtype={'source_id': np.int64})
    _gr.check_stamp(cone, 'd4k source table', 'dr4', df)
    D, counts = correct(df, cone, pkg, policy)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix('.csv.tmp'); D.to_csv(tmp, index=False); tmp.replace(out)
    side.write_text(json.dumps(_gr.stamp({
        'zp': COPY_TAG, 'correction_mode': 'd4k', 'build_version': BUILD_VERSION, 'source': str(cone), 'source_md5': m5,
        'copy_md5': _md5(out), 'd4k_inputs': str(sidecar_path(cone)), 'd4k_inputs_sha256': ssha, 'd4k_domain_policy': policy,
        'd4k_package': pkg.provenance(), 'counts': counts,
        'correction': 'd4k rows: parallax - tentative_parallax_bias - mean_plx - zp_star, pm - mean_pm (glide kept); 5x5 = catalogue '
                      'position block + d4k (pm, plx) block + cross terms x k; 2p rows catalogue; excluded rows catalogue values, '
                      'astrometry blanked downstream (apply_reference_domain)',
        'created': datetime.datetime.now().isoformat(timespec='seconds')}, 'dr4'), indent=1))
    if verbose:
        st = counts['status']
        print(f'  d4k copy {out.name}: {st.get(STATUS_D4K, 0)} d4k / {counts["n_6p"]} 6p rows, {counts["n_2p"]} 2p; excluded '
              f'{ {k: v for k, v in st.items() if k.startswith("excluded")} }; n10 80-137 {counts["n_n10_low_conf_d4k"]}', flush=True)
    return out


def is_copy(path) -> bool:
    side = Path(str(path) + '.json')
    return side.exists() and json.loads(side.read_text()).get('zp') == COPY_TAG


def check_copy(path, pkg: "Package | None" = None):
    """A d4k copy in use must be built with the loaded package, the current policy, the current d4k inputs and the current cone."""
    pkg = pkg or load()
    meta = json.loads(Path(str(path) + '.json').read_text())
    gp = meta.get('d4k_package') or {}
    if gp.get('manifest_sha256') != pkg.manifest_sha256 or gp.get('module_sha256') != pkg.module_sha256:
        raise D4KError(f'{Path(path).name}: built with d4k {gp.get("version")} ({str(gp.get("manifest_sha256"))[:12]}), not the loaded '
                       f'{pkg.version} ({pkg.manifest_sha256[:12]}); rebuild')
    if meta.get('d4k_domain_policy') != domain_policy():
        raise D4KError(f'{Path(path).name}: domain policy {meta.get("d4k_domain_policy")} != the run\'s {domain_policy()}')
    src = Path(meta['source'])
    if not src.exists() or _md5(src) != meta.get('source_md5'):
        raise D4KError(f'{Path(path).name}: source cone {src} changed or missing; rebuild')
    if not sidecar_path(src).exists() or _sha(sidecar_path(src)) != meta.get('d4k_inputs_sha256'):
        raise D4KError(f'{Path(path).name}: d4k inputs sidecar changed or missing; rebuild')
    if _md5(path) != meta.get('copy_md5'):
        raise D4KError(f'{Path(path).name}: copy modified after it was built')
    return meta


def counts_of(paths) -> dict:
    """run_config record of the copies in use (per file counts)."""
    out = {}
    for p in paths or []:
        meta = json.loads(Path(str(p) + '.json').read_text())
        out[Path(p).name] = meta.get('counts')
    return out


# ── public API for consumers outside BP3M (ground x,y calibration, Roman, Rubin) ─────────────────────────────────────────────
def reference_table(cone) -> pd.DataFrame:
    """The d4k-corrected DR4 table of a cone (the copy, built if needed): corrected values, d4k 5x5 in *_error / *_corr, d4k_status.
    Use only rows with d4k_status in ('d4k', '2p') as references (2p: positions only)."""
    p = build_copy(cone, verbose=False)
    return pd.read_csv(p, dtype={'source_id': np.int64})


def cov5(df) -> np.ndarray:
    """(n, 5, 5) covariance of (ra*, dec, pmra, pmdec, parallax) [mas, mas/yr] from the *_error / *_corr columns (a d4k table gives d4k's)."""
    return _cov5_from_cols(df)


def propagate(df, t_jyear, tele_xyz):
    """Full 5D propagation of a d4k table to epoch t_jyear for an observer at tele_xyz (AU, barycentric): (ra, dec) [deg] and the 2x2
    (ra*, dec) covariance [mas^2] = U C U^T, from the table's own ref_epoch (2017.5).  2p rows: position block only (no motion)."""
    from .astro_utils import get_parallax_factors
    ep = df['ref_epoch'].to_numpy(float)
    if (np.abs(ep - 2017.5) > 1e-9).any():
        raise D4KError('propagate: DR4 tables keep ref_epoch 2017.5')
    n = len(df); dt = float(t_jyear) - ep
    ra0, de0 = df['ra'].to_numpy(float), df['dec'].to_numpy(float)
    fa, fd = get_parallax_factors(ra0, de0, tele_xyz)
    full = np.isfinite(df['pmra'].to_numpy(float)) & np.isfinite(df['parallax'].to_numpy(float))
    pm_a = np.where(full, df['pmra'].to_numpy(float), 0.0); pm_d = np.where(full, df['pmdec'].to_numpy(float), 0.0)
    plx = np.where(full, df['parallax'].to_numpy(float), 0.0)
    ra = ra0 + (pm_a * dt + plx * fa) / 3.6e6 / np.cos(np.radians(de0))
    de = de0 + (pm_d * dt + plx * fd) / 3.6e6
    C = np.nan_to_num(_cov5_from_cols(df))
    U = np.zeros((n, 2, 5)); U[:, 0, 0] = U[:, 1, 1] = 1.0
    U[full, 0, 2] = dt[full]; U[full, 1, 3] = dt[full]; U[full, 0, 4] = fa[full]; U[full, 1, 4] = fd[full]
    return ra, de, np.einsum('nij,njk,nlk->nil', U, C, U)


# ── correlated field term -> field modes ───────────────────────────────────────────────────────────────────────────────────
def _tangent(ra, dec, c_ra, c_dec):
    a, d, a0, d0 = map(np.radians, (ra, dec, c_ra, c_dec))
    cz = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / cz
    y = (np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) / cz
    return np.degrees(x), np.degrees(y)


def _untangent(x, y, c_ra, c_dec):
    x, y = np.radians(x), np.radians(y); a0, d0 = np.radians(c_ra), np.radians(c_dec)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0.0))
    a = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(a) % 360.0, np.degrees(d)


GRID_KEEP = 3.0            # 12-13: inducing points kept within GRID_KEEP x spacing of a selected source (as gaia_modes.pruned_grid)


def _grid(ra, dec, c_ra, c_dec, spacing):
    """Square inducing grid over the sources' tangent-plane box, PRUNED to the points within GRID_KEEP x spacing of a source (12-13: the
    cost follows the covered area, not the bounding box; ngc_4605's two pointings 0.8 deg apart gave 5,325 points for 205 sources)."""
    from scipy.spatial import cKDTree
    x, y = _tangent(ra, dec, c_ra, c_dec)
    pad = spacing
    gx = np.arange(x.min() - pad, x.max() + pad + 1e-12, spacing)
    gy = np.arange(y.min() - pad, y.max() + pad + 1e-12, spacing)
    X, Y = np.meshgrid(gx, gy)
    X, Y = X.ravel(), Y.ravel()
    d, _ = cKDTree(np.c_[x, y]).query(np.c_[X, Y], distance_upper_bound=GRID_KEEP * spacing * (1 + 1e-9))
    keep = np.isfinite(d)
    return _untangent(X[keep], Y[keep], c_ra, c_dec)


G_INDUCING = 21.0          # any G with non-zero large and curl amplitudes (a2 > 0 above G 20.43): the amplitudes factor out exactly


class _Nystrom:
    """Per kernel (large, curl) Nystroem factors on the inducing grid Z: W_X = K_XZ Kzz^-1/2 (3n x r), computed chunk by chunk so that only
    r x r products are kept in memory (W^T W and the exact zero-lag 3x3 blocks)."""

    def __init__(self, pkg, zra, zde, c_ra, c_dec):
        self.V, self.m, self.c = pkg.V, pkg.m, (c_ra, c_dec)
        self.zra, self.zde = zra, zde
        nz = len(zra); self.Gz = np.full(nz, G_INDUCING)
        KLz, KCz = self.V.field_cov(self.m, zra, zde, self.Gz, c_ra, c_dec, parts=True)
        self.P = []
        for Kzz4, comps in ((KLz, [0, 1, 2]), (KCz, [0, 1])):
            Kzz = Kzz4[:, comps][:, :, :, comps].reshape(nz * len(comps), nz * len(comps))
            lam, U = np.linalg.eigh(Kzz)
            keep = lam > lam.max() * 1e-10
            self.P.append((comps, U[:, keep] / np.sqrt(lam[keep])))
        self.r = sum(P.shape[1] for _, P in self.P)

    def _amp(self, G):
        """Large-kernel amplitudes per component (POP order), as d4k.field_cov."""
        c = self.m['params']; g = np.asarray(G, float) - self.m['G_ref']; b = c['large']['beta_large']
        return np.stack([np.exp(b[1] * g), np.exp(b[2] * g), np.exp(b[0] * g)], 1) * float(c['large']['a6'])

    def _curl_geo(self, u, G):
        """Tangent-plane x, y, rotation and amplitude of each point for the curl field, as d4k._curl_block."""
        q = self.m['params']['large2']; GH, SD, CAP = float(q['G_h']), float(q['sd_mas_yr_at_G21']), float(q['a2_cap_G'])
        c0 = self.V._unit([self.c[0]], [self.c[1]])[0]; c0 = c0 / np.sqrt(np.sum(c0**2)); cd0 = np.sqrt(c0[0]**2 + c0[1]**2)
        e0 = np.array([-c0[1], c0[0], 0.0]) / cd0; n0 = np.array([-c0[2] * c0[0], -c0[2] * c0[1], cd0**2]) / cd0
        cz = u @ c0; cd = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
        ei = np.stack([-u[:, 1] / cd, u[:, 0] / cd, 0.0 * cd], 1); ni = np.stack([-u[:, 2] * u[:, 0] / cd, -u[:, 2] * u[:, 1] / cd, cd], 1)
        ph = np.arctan2(ni @ e0 - ei @ n0, ei @ e0 + ni @ n0); c_, s_ = np.cos(ph), np.sin(ph)
        R = np.stack([np.stack([c_, -s_], 1), np.stack([s_, c_], 1)], 1)
        return (u @ e0) / cz, (u @ n0) / cz, R, np.clip(np.minimum(np.asarray(G, float), CAP) - GH, 0.0, None) / (21.0 - GH) * SD

    def chunk(self, ra, dec, G):
        """(W (3k x r), exact zero-lag blocks (k, 3, 3)) for k sources.  12-22: only the sources x grid block of d4k.field_cov is
        evaluated (the grid x grid block was recomputed for every chunk); equality with field_cov is checked in build_field_modes."""
        V, m = self.V, self.m; k, nz = len(ra), len(self.zra); G = np.asarray(G, float)
        lo, hi = m['params']['g_range_guard']
        if not ((G >= lo) & (G <= hi)).all():
            raise D4KError('d4k field modes: G non-finite or outside g_range_guard')
        u, uz = V._unit(ra, dec), V._unit(self.zra, self.zde); a, az = self._amp(G), self._amp(self.Gz); BL = m['B_large_pop']
        kk = np.exp(-V._theta_deg(u, uz) / float(m['params']['large']['theta_large_deg']))
        KL = kk[:, None, :, None] * (a[:, :, None, None] * BL[None, :, None, :] * az[None, None, :, :])
        x, y, R, s = self._curl_geo(u, G); xz, yz, Rz, sz = self._curl_geo(uz, self.Gz)
        dx = xz[None, :] - x[:, None]; dy = yz[None, :] - y[:, None]; r = np.sqrt(dx**2 + dy**2)
        l_ = float(m['params']['large2']['l_deg']) * V.DEG
        f = np.exp(-r / l_); h = f / (l_ * np.where(r > 0, r, 1.0))
        Cw = np.stack([np.stack([f - h * dy * dy, h * dx * dy], -1), np.stack([h * dx * dy, f - h * dx * dx], -1)], -2)
        KC = np.zeros((k, 3, nz, 2))
        KC[:, :2] = np.einsum('iac,ijcd,jbd->iajb', R, Cw, Rz, optimize=True) * s[:, None, None, None] * sz[None, None, :, None]
        Kd = a[:, :, None] * BL * a[:, None, :]
        Kd[:, :2, :2] += np.einsum('iac,ibc->iab', R, R) * (s**2)[:, None, None]
        return np.concatenate([KL.reshape(3 * k, -1) @ self.P[0][1], KC.reshape(3 * k, -1) @ self.P[1][1]], 1), Kd

    def _chunk_ref(self, ra, dec, G):
        """chunk() through the package's own field_cov (the pre-12-22 code), for the check in build_field_modes."""
        k = len(ra)
        KL, KC = self.V.field_cov(self.m, np.r_[ra, self.zra], np.r_[dec, self.zde], np.r_[G, self.Gz], *self.c, parts=True)
        Ws = []
        for K, (comps, P) in zip((KL, KC), self.P):
            Ws.append(K[:k, :, k:, :][:, :, :, comps].reshape(k * 3, -1) @ P)
        ar = np.arange(k)
        return np.concatenate(Ws, 1), KL[ar, :, ar, :] + KC[ar, :, ar, :]


GRID_REFINE = (1.0, 1 / 1.5, 0.5, 1 / 3, 1 / 4, 1 / 4.8, 1 / 6, 1 / 8, 1 / 12)     # 12-13: inducing-grid spacing factors, tried in order (MAX_INDUCING caps); 12-14: + 1/4 .. 1/12 (NGC_3109, Fornax_dSph, crater_2 failed at 1/3: err 1.2-2.5e-3, 294-423 pts)
MAX_INDUCING = 6000
GRID_SKIP = 1.0            # 12-22: a spacing is skipped when its full-rank error is above GRID_SKIP x MODE_TOL
TRACE_STEPS = (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999, 1.0)


def build_field_modes(*args, **kw) -> Path:
    """_build_field_modes, with BP3M_MODES_THREADS BLAS threads for the build only (unset: the process's own setting)."""
    nt = os.environ.get('BP3M_MODES_THREADS', '').strip()
    if not nt:
        return _build_field_modes(*args, **kw)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=int(nt), user_api='blas'):
        return _build_field_modes(*args, **kw)


def _build_field_modes(copies, centre, out_npz, spacing_deg=None, check_n=400, seed=0, chunk=400, verbose=True, footprints=None,
                      pad_arcsec=None) -> Path:
    """Field-mode npz (bp3m.gaia_model.FieldModes) of the d4k correlated field term for every d4k row of the copies.  K = the smallest
    trace truncation (TRACE_STEPS) whose reconstruction passes the MODE_TOL check against the exact field_cov.
    12-13: with `footprints` (sky polygons, bp3m.gaia_modes.image_footprints) only the d4k rows inside them or within pad_arcsec
    of their edges (bp3m.gaia_modes.in_footprints, the v3 10-29 rule) get modes."""
    pkg = load()
    rows = []
    for p in copies:
        check_copy(p, pkg)
        d = pd.read_csv(p, usecols=['source_id', 'ra', 'dec', 'gmag', 'd4k_status'], dtype={'source_id': np.int64})
        rows.append(d[d.d4k_status == STATUS_D4K])
    T = pd.concat(rows, ignore_index=True).drop_duplicates('source_id').sort_values('source_id').reset_index(drop=True)
    if len(T) == 0:
        raise D4KError('d4k field modes: no d4k rows in the copies')
    n_all = len(T)
    if footprints is not None:
        from .gaia_modes import in_footprints
        T = T[in_footprints(T.ra.to_numpy(float), T.dec.to_numpy(float), footprints, pad_arcsec)].reset_index(drop=True)
        if len(T) == 0:
            raise D4KError('d4k field modes: no d4k row inside the image footprints')
    n = len(T)
    ra, dec, G = T.ra.to_numpy(float), T.dec.to_numpy(float), T.gmag.to_numpy(float)
    c_ra, c_dec = float(centre[0]), float(centre[1])
    x, y = _tangent(ra, dec, c_ra, c_dec)
    ext = max(np.ptp(x), np.ptp(y), 0.05)
    sp0 = float(spacing_deg) if spacing_deg else max(ext / 24.0, 0.01)
    # 12-13: refine the inducing grid until the reconstruction passes MODE_TOL (large fields failed at ext/24).  The first passing
    # spacing is used, so every field that passed before is unchanged.
    rng = np.random.default_rng(seed)
    j = np.sort(rng.choice(n, size=min(check_n, n), replace=False))
    Kex = pkg.V.field_cov(pkg.m, ra[j], dec[j], G[j], c_ra, c_dec)
    err, K = None, None
    for f_sp in GRID_REFINE:
        sp = sp0 * f_sp
        zra, zde = _grid(ra, dec, c_ra, c_dec, sp)
        if len(zra) > MAX_INDUCING:
            break
        NY = _Nystrom(pkg, zra, zde, c_ra, c_dec)
        # 12-22: the source x grid covariance must equal the package's field_cov; and a spacing whose FULL-rank reconstruction already misses
        # MODE_TOL by a factor GRID_SKIP cannot pass truncated: go to the next one without the pass over every source
        jc = j[:20]; Wa, ka = NY.chunk(ra[jc], dec[jc], G[jc]); Wb, kb = NY._chunk_ref(ra[jc], dec[jc], G[jc])
        if np.abs(Wa - Wb).max() > 1e-10 * np.abs(Wb).max() or np.abs(ka - kb).max() > 1e-12 * np.abs(kb).max():
            raise D4KError('d4k field modes: source x grid covariance differs from field_cov')
        Wj, kj = NY.chunk(ra[j], dec[j], G[j]); Wj = Wj.reshape(len(j), 3, -1)
        Kap = np.einsum('ick,jdk->icjd', Wj, Wj, optimize=True); Kap[np.arange(len(j)), :, np.arange(len(j)), :] = kj
        err = float(np.abs(Kap - Kex).max() / np.abs(Kex).max())
        if err > GRID_SKIP * MODE_TOL:
            if verbose:
                print(f'  d4k field modes: spacing {sp:.4f} deg ({len(zra)} points) skipped, full-rank error {err:.1e}', flush=True)
            continue
        # pass 1: W^T W and the exact zero-lag blocks
        WtW = np.zeros((NY.r, NY.r)); Kd = np.zeros((n, 3, 3))
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            W, kd = NY.chunk(ra[s:e], dec[s:e], G[s:e])
            WtW += W.T @ W; Kd[s:e] = kd
        lam, U = np.linalg.eigh(WtW)
        o = np.argsort(lam)[::-1]; lam, U = np.clip(lam[o], 0, None), U[:, o]
        cum = np.cumsum(lam) / lam.sum()
        err, K = None, None
        for f in TRACE_STEPS:
            K = int(min(np.searchsorted(cum, f) + 1, len(lam)))
            Wjk = Wj @ U[:, :K]
            Kap = np.einsum('ick,jdk->icjd', Wjk, Wjk)
            Kap[np.arange(len(j)), :, np.arange(len(j)), :] = Kd[j]       # R restores the exact zero-lag blocks
            err = float(np.abs(Kap - Kex).max() / np.abs(Kex).max())
            if err <= MODE_TOL:
                break
        if err <= MODE_TOL:
            break
    if err is None or err > MODE_TOL:
        raise D4KError(f'd4k field modes: Nystroem reconstruction error {err} > {MODE_TOL} at the finest grid tried '
                       f'(spacing {sp:.4f} deg, {len(zra)} inducing points, limit {MAX_INDUCING})')
    # pass 2: the K modes per source and the remainder
    Wk = np.zeros((n, 3, K))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        W, _ = NY.chunk(ra[s:e], dec[s:e], G[s:e])
        Wk[s:e] = (W @ U[:, :K]).reshape(e - s, 3, K)
    R = Kd - np.einsum('ick,idk->icd', Wk, Wk)
    R = 0.5 * (R + np.transpose(R, (0, 2, 1)))
    ev = np.linalg.eigvalsh(R)
    if (ev < -1e-10 * np.abs(Kd).max()).any():
        raise D4KError(f'd4k field modes: remainder R not PSD (min eigenvalue {ev.min():.3e})')
    out = Path(out_npz); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, source_id=T.source_id.to_numpy(np.int64), M=np.zeros((n, 3)), W=Wk, R=R,
             qso_excluded=np.zeros(0, np.int64), model=np.array('d4k'), calibration=np.array(f'd4k {pkg.version}'),
             sha256_calibration=np.array(pkg.manifest_sha256), created=np.array(datetime.datetime.now().isoformat(timespec='seconds')),
             conditioning=np.array('none'), centre=np.array([c_ra, c_dec]), spacing_deg=np.array(sp), n_inducing=np.array(len(zra)),
             check_rel_err=np.array(err), K=np.array(K), modes_version=np.array(MODES_VERSION))
    meta = dict(model='d4k', d4k_package=pkg.provenance(), copies=[str(p) for p in copies], copies_md5=[_md5(p) for p in copies],
                centre=[c_ra, c_dec], spacing_deg=sp, n_inducing=int(len(zra)), n_sources=int(n), K=K, trace_fraction=float(cum[K - 1]),
                check_rel_err=err, check_n=int(len(j)), tol=MODE_TOL, conditioning='none (d4k gives the kernel; no QSO conditioning)',
                M='zero', modes_version=MODES_VERSION, n_d4k_rows_copies=int(n_all),
                footprint_key=(None if footprints is None else _fp_key(footprints)), footprint_pad_arcsec=pad_arcsec,
                n_footprints=(None if footprints is None else len(footprints)),
                footprints=(None if footprints is None else [np.asarray(q, float).tolist() for q in footprints]), sha256=_sha(out), created=datetime.datetime.now().isoformat(timespec='seconds'))
    Path(str(out) + '.json').write_text(json.dumps(meta, indent=1))
    if verbose:
        print(f'  d4k field modes {out.name}: {n} sources' + (f' (of {n_all} d4k rows; {len(footprints)} footprints + {pad_arcsec:g}")' if footprints is not None else '') + f', K = {K} ({cum[K - 1]:.4f} of the trace), {len(zra)} inducing points '
              f'(spacing {sp:.3f} deg), check max rel err {err:.1e}', flush=True)
    return out


def _recorded_footprints(meta, folder, centre):
    """The footprints a mode file was built with, or None.  Files from 12-29 on list them in their json.  Older ones hold only the
    hash; the per-image cache beside them is taken instead when its polygons give exactly that hash (so it is proven, not assumed)."""
    want = meta.get('footprint_key')
    if not want or want == 'full-table':
        return None
    tries = []
    if meta.get('footprints'):
        tries.append([np.asarray(q, float) for q in meta['footprints']])
    else:
        try:
            c = json.loads((Path(folder) / 'd4k_image_footprints.json').read_text())
        except (OSError, ValueError):
            return None
        for names in (list(c), sorted(c)):                      # the hash depends on the order: as cached, by image name
            q = [np.asarray(x, float) for k in names for x in c[k]['polys']]
            tries.append(q)
            if len(q) != meta.get('n_footprints') and q:        # stray images of the field are in the cache but not in the hash
                from .gaia_modes import _unit, FOOTPRINT_MARGIN_DEG
                c0 = _unit([centre[0]], [centre[1]])[0]
                far = np.array([np.degrees(np.arccos(np.clip(_unit(x[:, 0], x[:, 1]) @ c0, -1, 1))).min() for x in q])
                n = int(meta.get('n_footprints') or 0)
                if 0 < n < len(q):
                    lim = np.sort(far)[n - 1]; tries.append([x for x, r in zip(q, far) if r <= lim])
    for q in tries:
        if q and _fp_key(q) == want:
            return q
    return None


def _covering_file(folder, pkg, copies, centre, polys, pad_arcsec, verbose=True):
    """12-29 (audit review 447 item 4): a mode file already in `folder` that covers this run, or None (then one is built).

    The file name holds the hash of the footprints of the SELECTED images, so a run with fewer images (27 polariser exposures left
    out in two fields) built a new file and every stored single-image fit counted as made with another model.  A stored file is
    taken only when all of this holds: same package, same Gaia tables (md5), centre, modes version, tolerance and pad; its own
    footprints are known (_recorded_footprints) and every footprint of the run is one of them; every d4k source of the tables inside
    the run's footprints + pad is in the file, by id; the content has the hash of its json.  Of several the one with the fewest
    sources, then by name.  The exact name is looked for before this is called."""
    from .gaia_modes import in_footprints
    md5 = [_md5(p) for p in copies]; cen = [round(float(c), 6) for c in centre]; vert = lambda q: np.round(np.asarray(q, float), 7).tobytes()
    need, found, ids = {vert(q) for q in polys}, [], None
    for j in sorted(Path(folder).glob(f'd4kmodes_{pkg.version}_fp*.npz.json')):
        f = Path(str(j)[:-5])
        if _ext_base(f) != f or not f.exists():
            continue
        try:
            m = json.loads(j.read_text())
            same = (m['d4k_package']['manifest_sha256'] == pkg.manifest_sha256 and m['copies_md5'] == md5 and m['modes_version'] == MODES_VERSION
                    and [round(float(c), 6) for c in m['centre']] == cen and m['tol'] == MODE_TOL and float(m['footprint_pad_arcsec']) == pad_arcsec)
            n = int(m['n_sources'])
        except (ValueError, KeyError, TypeError):
            continue
        if same:
            found.append((n, f.name, f, m))
    for n, name, f, m in sorted(found, key=lambda t: t[:2]):
        q = _recorded_footprints(m, folder, centre)
        if q is None or not need <= {vert(x) for x in q}:
            continue
        if m.get('sha256') != _sha(f):
            print(f'  d4k field modes: {name} not taken, its content does not match its json', flush=True)
            continue
        if ids is None:
            T = pd.concat([pd.read_csv(p, usecols=['source_id', 'ra', 'dec', 'd4k_status'], dtype={'source_id': np.int64}) for p in copies], ignore_index=True)
            T = T[T.d4k_status == STATUS_D4K]; ids = np.unique(T.source_id.to_numpy()[in_footprints(T.ra.to_numpy(float), T.dec.to_numpy(float), polys, pad_arcsec)])
        with np.load(f, allow_pickle=False) as z:
            lack = int((~np.isin(ids, z['source_id'])).sum())
        if lack:
            print(f'  d4k field modes: {name} not taken, {lack} source(s) of this run are not in it', flush=True)
            continue
        if verbose:
            print(f'  d4k field modes: {name} taken, not built again: made with {len(q)} image footprints, among them all {len(polys)} of this run; '
                  f'holds all {len(ids)} d4k sources needed (of its {n})', flush=True)
        return f
    return None


def _fp_key(polys) -> str:
    from .gaia_modes import footprint_key
    return footprint_key(polys)


def _extended(npz) -> Path:
    """12-22: BP3M_MODES_EXT=1 -> the extended copy <stem>_ext1.npz of a cached mode file (bp3m.gaia_modes_extend: added sources in the
    same basis, old rows bit-identical, covariance error < 1 %) when it lies beside it and its sidecar hash holds; else the file."""
    _x = _ext_files(npz)                  # 12-23: the highest _ext<N> (was: _ext2, else _ext1)
    e = _x[-1][1] if _x else Path(npz).with_name(Path(npz).stem + '_ext1.npz')
    if os.environ.get('BP3M_MODES_EXT') != '1' or not e.exists():
        return Path(npz)
    if json.loads(Path(str(e) + '.json').read_text()).get('sha256') != _sha(e):
        raise D4KError(f'{e.name}: sidecar hash does not match the file')
    print(f'  Gaia field modes: extended file {e.name}', flush=True)
    return e


def _ext_base(npz) -> Path:
    """The original mode file of an extended one (<stem>_ext<N>.npz -> <stem>.npz); a file that is not extended is returned."""
    import re
    p = Path(npz); return p.with_name(re.sub(r'_ext\d+$', '', p.stem) + '.npz')


def _ext_files(npz) -> list:
    """[(N, path)] of the extended copies <stem>_ext<N>.npz of a mode file that lie beside it, ascending N."""
    import re
    b = _ext_base(npz); out = []
    for q in b.parent.glob(b.stem + '_ext*.npz'):
        m = re.fullmatch(re.escape(b.stem) + r'_ext(\d+)', q.stem)
        if m:
            out.append((int(m.group(1)), q))
    return sorted(out)


def ensure_modes_cover(npz, copies, needed_ids, verbose=True) -> Path:
    """12-23 (lmc missing-star failures; audit R17/R18): the mode file that holds every d4k source of `needed_ids`.

    A mode file holds the d4k sources inside the HEADER footprints of the images + a pad.  The matchers accept images whose true
    pointing is farther from the header than the pad (first-pass discovery, sibling pass, drift search), so matched d4k stars
    near such an image's edge can be absent and FieldModes.align then refuses the image.  This returns the newest file of the
    family (<stem>.npz, <stem>_ext<N>.npz) when it already holds every needed d4k source; otherwise it writes <stem>_ext<N+1>.npz
    = the ORIGINAL file + the sources of the newest extension + the missing ones (bp3m.gaia_modes_extend: original rows
    bit-identical, same mode basis, covariance error of every added source < 1 % or nothing is written) and returns it.
    Sources of needed_ids that are not d4k rows of the copies (2p, out of domain) carry no field term and are ignored.
    Nothing is ever overwritten.  The caller makes the returned file the process's model."""
    import fcntl
    base = _ext_base(npz)
    # 12-23 (audit, fourth review item 3): one process at a time per family, so two runs of a field cannot both choose _ext<N+1>;
    # the second one reads the first one's file and reuses it or writes the next number.
    with open(str(base) + '.extlock', 'a') as _lk:
        fcntl.flock(_lk, fcntl.LOCK_EX)
        return _ensure_modes_cover_locked(base, copies, needed_ids, verbose)


_PENDING_COVER_IDS = None      # 12-27: ids Step 4g of bp3m_run hands on when the joint catalogue (cover_catalogue) makes the one call


def defer_cover(ids):
    """12-27 (audit review 232 item 1a): Step 4g of a JOINT run with another telescope's store does not extend the mode file itself;
    it hands the matched HST ids on, and cover_catalogue makes ONE call with the union once the joint star catalogue is final."""
    global _PENDING_COVER_IDS
    _PENDING_COVER_IDS = np.unique(np.asarray(ids, np.int64))


def modes_on(m) -> bool:
    """True when the model is d4k WITH field modes.  Off is recorded as the word 'none' (GaiaModel.modes), not as an empty value."""
    return bool(getattr(m, 'is_d4k', False)) and getattr(m, 'modes', None) not in (None, '', 'none')


def cover_catalogue(gaia_catalog, copies, what='joint catalogue', verbose=True):
    """12-27 (audit review 232 item 1; T2-HE stop of 1386zn: '56 Gaia sources with a PM are not in the mode file'): the field
    modes must hold every Gaia star WITH A PM of the catalogue the solver is about to use.  Step 2b builds the mode file from the
    HST header footprints (+ pad) and Step 4g adds the stars of the HST match tables; the Gaia stars that enter through another
    telescope's store (Euclid units outside the HST footprints, re-admitted by ground_join) were in neither.  This makes them
    present through the SAME function (ensure_modes_cover: original rows bit-identical, covariance of every added source checked
    to < 1 % against all rows or nothing is written, never an overwrite) and makes the returned file the process's model.
    No star is dropped and no Gaia astrometry is removed.  If the 1 % check refuses, the error stands: the answer is a base file
    built on the union of the footprints, not a looser tolerance.  Returns the mode file in use, or None when the run's model has
    no field modes.  `copies` must be the run's Gaia tables INCLUDING the other telescope's focal-plane list
    (bp3m.pipeline.telescopes.gaia_tables)."""
    global _PENDING_COVER_IDS
    from dataclasses import replace
    from .gaia_model import current, set_current
    m = current()
    if not modes_on(m):
        return None
    ids = pd.to_numeric(gaia_catalog['Gaia_id'], errors='coerce').fillna(0).to_numpy(np.int64)
    has_pm = np.isfinite(pd.to_numeric(gaia_catalog['pmra'], errors='coerce').to_numpy(float)) if 'pmra' in gaia_catalog.columns else np.zeros(len(ids), bool)
    need = ids[has_pm & (ids > 0)]
    if _PENDING_COVER_IDS is not None:
        need = np.r_[need, _PENDING_COVER_IDS]; _PENDING_COVER_IDS = None
    cur = Path(m.modes)
    with np.load(cur, allow_pickle=False) as z:
        have = z['source_id'].astype(np.int64)
    new = ensure_modes_cover(cur, copies, need, verbose=verbose)
    if Path(new).resolve() == cur.resolve():
        if verbose:
            print(f"  Gaia field modes ({what}): {cur.name} holds every d4k source with a PM of the catalogue "
                  f"({len(np.unique(need))} ids asked; nothing written)", flush=True)
        return cur
    with np.load(new, allow_pickle=False) as z:
        now = z['source_id'].astype(np.int64)
    with np.load(_ext_base(cur), allow_pickle=False) as z:
        orig = z['source_id'].astype(np.int64)
    added = now[~np.isin(now, have)]
    if verbose:                                  # review 232 item 1b: how far outside the original sources the added stars lie
        T = pd.concat([pd.read_csv(p, usecols=['source_id', 'ra', 'dec'], dtype={'source_id': np.int64}) for p in copies],
                      ignore_index=True).drop_duplicates('source_id').set_index('source_id')
        a, o = T.reindex(added).dropna(), T.reindex(orig).dropna()
        if len(a) and len(o):
            c = np.cos(np.radians(float(o.dec.median())))
            d = np.sqrt((((a.ra.to_numpy()[:, None] - o.ra.to_numpy()[None, :]) * c) ** 2
                         + (a.dec.to_numpy()[:, None] - o.dec.to_numpy()[None, :]) ** 2)).min(axis=1) * 3600.0
            dist = f'largest distance of an added star from the nearest original source {d.max():.1f} arcsec (median {np.median(d):.1f})'
        else:
            dist = 'distance of the added stars from the original sources: not available'
        print(f"  Gaia field modes ({what}): {len(added)} d4k source(s) with a PM were not in {cur.name}; now {Path(new).name} "
              f"({len(now)} sources, {len(orig)} original rows unchanged); {dist}", flush=True)
    set_current(replace(m, modes=str(Path(new).resolve())))
    return Path(new)


def _ensure_modes_cover_locked(base, copies, needed_ids, verbose) -> Path:
    xs = _ext_files(base); cur = xs[-1][1] if xs else base
    if json.loads(Path(str(cur) + '.json').read_text()).get('sha256') != _sha(cur):
        raise D4KError(f'{cur.name}: sidecar hash does not match the file')
    with np.load(cur, allow_pickle=False) as z:
        have = z['source_id'].astype(np.int64)
    need = np.unique(np.asarray(needed_ids, np.int64)); need = need[need > 0]
    miss = need[~np.isin(need, have)]
    if len(miss):
        d4 = np.concatenate([(lambda d: d.source_id[d.d4k_status == STATUS_D4K].to_numpy(np.int64))(
            pd.read_csv(p, usecols=['source_id', 'd4k_status'], dtype={'source_id': np.int64})) for p in copies])
        miss = miss[np.isin(miss, d4)]
    if len(miss) == 0:
        return cur
    with np.load(base, allow_pickle=False) as z:
        b_ids = z['source_id'].astype(np.int64)
    prev = have[~np.isin(have, b_ids)]
    out = base.with_name(f'{base.stem}_ext{(xs[-1][0] if xs else 0) + 1}.npz')
    from .gaia_modes_extend import extend_field_modes
    rec = extend_field_modes(base, copies, np.r_[prev, miss], out)
    if verbose:
        print(f"  Gaia field modes: {len(miss)} matched d4k source(s) were not in {cur.name} (outside the header footprints + pad); "
              f"extended file {out.name} written ({rec['n_added']} added to the original rows, covariance check "
              f"{100 * rec['new_check_rel_err']:.2f} %)", flush=True)
    return out


_FAMILY_CACHE: dict = {}


def _family_view(npz):
    """(scalars that define the shared model, sorted ids, order, M, W, R) of a mode file; W memory-mapped when it can be."""
    p = Path(os.path.abspath(npz)); k = (str(p), p.stat().st_mtime_ns, p.stat().st_size)
    if k not in _FAMILY_CACHE:
        from .gaia_model import npz_member_memmap
        with np.load(p, allow_pickle=False) as z:
            ids = z['source_id'].astype(np.int64)
            head = {q: z[q].tolist() for q in ('model', 'calibration', 'sha256_calibration', 'conditioning', 'centre', 'spacing_deg',
                                               'n_inducing', 'K', 'modes_version') if q in z.files}
            arr = {}
            for q in ('M', 'W', 'R'):
                m = npz_member_memmap(p, q)
                arr[q] = m if m is not None else z[q]
        o = np.argsort(ids, kind='stable')
        if len(_FAMILY_CACHE) > 8:
            _FAMILY_CACHE.clear()
        _FAMILY_CACHE[k] = (head, ids[o], o, arr)
    return _FAMILY_CACHE[k]


def modes_family_equivalent(file_a, file_b, star_ids):
    """Audit, fourth review item 4 / sixth review item 3 (2026-12-23): may a fit made with mode file `file_a` be treated as made
    with the same Gaia model as one that uses `file_b`?

    True only when ALL of these hold; otherwise (False, reason) and the caller starts cold:
      * both files belong to one family (the same original file beside them: <stem>.npz and its <stem>_ext<N>.npz copies);
      * the quantities that define the shared modes and their prior are identical (model, calibration and its hash, conditioning,
        centre, spacing, number of inducing points, K, modes version); the prior of the mode amplitudes is the unit normal in
        every file, so identical K and basis definition is the whole shared part;
      * each of `star_ids` is in both files or in neither, and for those in both the rows M, W and R are byte-identical.
    Rows of the ORIGINAL file are copied unchanged into every extension, so they pass; a source ADDED by two different
    extensions agrees only to rounding and fails here by design.
    Returns (ok, reason, n_checked)."""
    a, b = Path(os.path.abspath(file_a)), Path(os.path.abspath(file_b))
    if a == b:
        return True, 'same file', 0
    if _ext_base(a) != _ext_base(b):
        return False, 'different mode-file families', 0
    if not (a.exists() and b.exists()):
        return False, 'mode file missing', 0
    ha, ia, oa, xa = _family_view(a); hb, ib, ob, xb = _family_view(b)
    if ha != hb:
        return False, 'shared mode definition differs (' + ','.join(sorted(q for q in set(ha) | set(hb) if ha.get(q) != hb.get(q))) + ')', 0
    ids = np.unique(np.asarray(star_ids, np.int64)); ids = ids[ids > 0]
    in_a, in_b = np.isin(ids, ia), np.isin(ids, ib)
    if np.any(in_a != in_b):
        return False, f'{int(np.sum(in_a != in_b))} star(s) in only one of the two files', 0
    ids = ids[in_a]
    ra = oa[np.searchsorted(ia, ids)]; rb = ob[np.searchsorted(ib, ids)]
    def _rows(x, r):                      # rows r of x in the order given; a memory map is read in ascending file order
        o = np.argsort(r, kind='stable'); v = np.ascontiguousarray(x[r[o]]); inv = np.empty_like(o); inv[o] = np.arange(len(o))
        return v[inv]
    for q in ('M', 'W', 'R'):
        for s0 in range(0, len(ids), 20000):
            va, vb = _rows(xa[q], ra[s0:s0 + 20000]), _rows(xb[q], rb[s0:s0 + 20000])
            if va.shape != vb.shape or va.tobytes() != vb.tobytes():
                return False, f'rows of {q} differ for stars the image uses', len(ids)
    return True, f'same family, rows of {len(ids)} star(s) byte-identical', len(ids)


def ensure_field_modes(copies, centre, out_dir=None, verbose=True, image_files=None, half_diag_deg=None, pad_arcsec=20.0) -> Path:
    """12-13: with `image_files` the modes cover only the d4k rows inside the image footprints + pad_arcsec (the v3 10-29 rule:
    bp3m.gaia_modes.image_footprints / drop_stray_footprints / in_footprints); the footprint key and pad are part of the cache key
    and the file name.  Without image files (Gaia + Euclid / ground runs) every d4k row of the copies gets modes, as before."""
    pkg = load()
    copies = [Path(os.path.abspath(p)) for p in copies]
    d = Path(out_dir) if out_dir else copies[0].parent
    polys = None
    if image_files:
        from .gaia_modes import image_footprints, drop_stray_footprints
        if half_diag_deg is None:
            raise ValueError('ensure_field_modes: half_diag_deg (field Gaia extent, deg) is required with image footprints')
        polys = image_footprints(image_files, cache_path=d / 'd4k_image_footprints.json')
        polys, _ = drop_stray_footprints(polys, centre, half_diag_deg)
    fp = [_fp_key(polys), float(pad_arcsec)] if polys else []         # [] keeps the full-table key (and file) of 12-09 .. 12-13
    key = hashlib.sha256(json.dumps([pkg.manifest_sha256, [_md5(p) for p in copies], [round(float(c), 6) for c in centre],
                                     MODES_VERSION, MODE_TOL] + ([fp] if fp else [])).encode()).hexdigest()[:16]
    out = d / (f'd4kmodes_{pkg.version}_fp{fp[0][:8]}_{key}.npz' if fp else f'd4kmodes_{pkg.version}_{key}.npz')
    if out.exists() and Path(str(out) + '.json').exists():
        meta = json.loads(Path(str(out) + '.json').read_text())
        if meta.get('sha256') == _sha(out):
            return _extended(out)
    if polys:
        cov = _covering_file(d, pkg, copies, centre, polys, float(pad_arcsec), verbose=verbose)
        if cov is not None:
            return _extended(cov)
    return build_field_modes(copies, centre, out, verbose=verbose, footprints=polys, pad_arcsec=(float(pad_arcsec) if polys else None))
