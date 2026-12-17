"""Strict Gaia systematics MODEL PACKAGE consumer (handoff hst_dist_corr/GAIA_SYSTEMATICS_BP3M_HANDOFF.md section 15, contract 0.B;
user 11-19: "BP3M must use J2_CAND exactly ... never silently real4c").

A model package is a directory produced by the pop_fit side (manifest.json, parameter JSON, frame JSON, reference module, test
table, SHA256SUMS).  BP3M consumes it ONLY through the package's own reference implementation, vendored UNCHANGED as
bp3m/gaia_sys/<model_id>.py and checked by sha256 against the manifest:
  - the package directory is a REQUIRED setting (CLI --gaia_model_package or env BP3M_GAIA_PACKAGE); there is no default model and
    no fallback to real4c or to the old vendored gaia_v3.py / bright_frame.py;
  - load() pins the manifest sha256 per model_id (PINNED), checks the vendored module against the manifest, then calls the
    package's strict loader V.load (sha256 of every file; unknown schema / term / key / frame id / zp id / quasar rule refused;
    the self-test on the package test table against the manifest tolerances);
  - evaluate() maps BP3M column names onto the package inputs and calls V.evaluate (offsets, zp, 3x3 noise covariance);
  - check_consumer_terms() passes every BP3M-side term with the model_id it was calibrated on to V.assert_compatible
    (hst_1111_real4c_kpm and every real4c-calibrated table are refused);
  - the Gaia position table (k_pos, position floors, RUWE nodes; env BP3M_GAIA_KPOS) must carry the package's model_id and
    manifest sha256 (user 11-20: refit on HST with the J2_CAND PM block FIRST; the real4c tables are never an interim).  Default:
    the table installed for the pinned release (KPOS_INSTALLED, sha256-pinned; 11-23 hst_1123_v3j2cand_1.1_geom_cons).  'none'
    (unit position factor, no floor) exists for tests only and is refused unless BP3M_GAIA_KPOS_NONE_TEST=1.
Downloads (driven by the manifest gaia_inputs): required_columns(), n10 via the package template n10_count (bp3m.gaia_n10 machinery),
is_qso via the template quasar_ids (gaiadr3.agn_cross_id; ensure_quasar_ids).  Never fills an input."""
from __future__ import annotations
import datetime, hashlib, importlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd

ENV_PACKAGE = 'BP3M_GAIA_PACKAGE'
ENV_KPOS = 'BP3M_GAIA_KPOS'
ENV_KPOS_NONE_TEST = 'BP3M_GAIA_KPOS_NONE_TEST'
# model_id -> the ONE package release BP3M is integrated and tested against (a new package = a new entry, after its tests pass).
# 11-20: v3j2cand 1.1.0 (schema 2, FROZEN 11-20) replaces 1.0.0 (manifest 68fb395c..., refused: never use it).
PINNED = {'v3j2cand': dict(manifest_sha256='693f059a325f93a29149ee86fea17e44a6849d6144d2d385e26ca9c678679b13', version='1.1.0', schema='2')}
QUASAR_FLAG = {'gaia_crf3': 'gaiadr3.agn_cross_id'}      # the quasar definitions this consumer implements (manifest quasar_flag.source -> table)
GAIA_SYS = Path(__file__).resolve().parent / 'gaia_sys'
DATA = Path(__file__).resolve().parent / 'data' / 'gaia_sys'
# model_id -> the HST position table (k_pos, position floors, RUWE nodes, 2p block) INSTALLED for the pinned release: refit on HST with
# that release's PM block, copied unchanged into bp3m/data/gaia_sys and pinned here by sha256 (a modified copy is refused).  It is the
# table every run of the model uses unless --gaia_kpos names another table fitted with the same package (or 'none', TESTS ONLY).
# 11-23 (user decision): v3j2cand 1.1.0 -> hst_1123_v3j2cand_1.1_geom_cons = the refit hst_1123_v3j2cand_1.1_geom (ssh job 446d) with the
# CONSERVATIVE bootstrap p84 k_pos for 5p G < 18 (1.357) and 18-19 (1.1185) (bimodal bootstraps at the k = 1 bound); everything else as fitted.
KPOS_INSTALLED = {'v3j2cand': dict(file='kpos_hst_v3j2cand_1.1_cons.json', version='hst_1123_v3j2cand_1.1_geom_cons',
                                   sha256='f5edb8fa594b640f432248b145b12eb5674bd4b38498329e98d3a98231a9dd57',
                                   package_manifest_sha256='693f059a325f93a29149ee86fea17e44a6849d6144d2d385e26ca9c678679b13')}
# superseded installed tables (version -> sha256): refused everywhere (kept in git history only; 11-23 the fitted 5p bright k_pos was replaced)
KPOS_SUPERSEDED = {'hst_1123_v3j2cand_1.1_geom': '41d0e6b59945962608b8981b596abf0614be04d8ad26fa98b1213c368d3815f2'}
KPOS_INSTALLED_NAME = 'installed'    # --gaia_kpos installed (= unset): the KPOS_INSTALLED table of the loaded package
# BP3M column name for each package input that BP3M stores under another name (the field / sample tables call G 'gmag')
BP3M_NAMES = {'phot_g_mean_mag': 'gmag'}
CRF3_DIR = 'crf3'                    # Gaia/corrected_bp3m/crf3/<stem>_<model_id>_crf3.parquet (outside every Gaia-CSV pattern)
QSO_CHUNK = 2_000
QSO_MIRRORS = {'heidelberg': ('https://gaia.ari.uni-heidelberg.de/tap', 'gaiadr3.agn_cross_id'),
               'esa': ('https://gea.esac.esa.int/tap-server/tap', 'gaiadr3.agn_cross_id')}


class PackageError(SystemExit):
    pass


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def package_dir(cli: str | None = None) -> Path:
    """The package directory: the CLI value, else BP3M_GAIA_PACKAGE.  Neither = hard error (no default model)."""
    p = cli or os.environ.get(ENV_PACKAGE)
    if not p:
        raise PackageError(f'Gaia model package required: --gaia_model_package PATH or {ENV_PACKAGE} (no default model, no fallback)')
    p = Path(p).resolve()
    if not (p / 'manifest.json').is_file():
        raise PackageError(f'Gaia model package {p}: no manifest.json')
    return p


def vendored_module(model_id: str):
    """The package's reference implementation, vendored unchanged as bp3m/gaia_sys/<model_id>.py."""
    if model_id not in PINNED:
        raise PackageError(f'Gaia model package model_id {model_id!r} is not integrated in BP3M (known: {sorted(PINNED)}); '
                           f'vendor its module and pin its manifest after its tests pass')
    return importlib.import_module(f'bp3m.gaia_sys.{model_id}')


class Package:
    """A loaded, verified package: .V (vendored module), .m (V.load result), provenance()."""

    def __init__(self, path, self_test: bool = True):
        path = package_dir(str(path))
        man_sha = _sha(path / 'manifest.json')
        model_id = json.loads((path / 'manifest.json').read_text()).get('model_id')
        V = vendored_module(model_id)
        pin = PINNED[model_id]
        if man_sha != pin['manifest_sha256']:
            raise PackageError(f'{path}/manifest.json sha256 {man_sha} is not the pinned {model_id} {pin["version"]} manifest '
                               f'{pin["manifest_sha256"]} (other releases, e.g. 1.0.0, are refused)')
        try:
            m = V.load(str(path), self_test=self_test)
        except V.ModelError as ex:
            raise PackageError(f'Gaia model package {path} REFUSED by the strict loader: {ex}') from None
        M = m['manifest']
        if str(M['schema_version']) != pin['schema'] or M['version'] != pin['version'] or m.get('schema') != pin['schema']:
            raise PackageError(f'{path}: schema {M["schema_version"]} / version {M["version"]}, pinned schema {pin["schema"]} / {pin["version"]}')
        qf = M.get('quasar_flag') or {}
        if QUASAR_FLAG.get(qf.get('source')) != qf.get('table') or qf.get('table') != M['gaia_inputs']['tables']['quasar']:
            raise PackageError(f'{path}: quasar_flag {qf.get("source")!r} / {qf.get("table")!r} is not one this consumer implements {QUASAR_FLAG}')
        if any(t != qf['table'] for _, t in QSO_MIRRORS.values()):
            raise PackageError(f'quasar flag mirrors {QSO_MIRRORS} do not query the package quasar table {qf["table"]}')
        mod_file = f'{model_id}.py'
        mod_sha = _sha(V.__file__)
        if m['manifest']['files'].get(mod_file) != mod_sha:
            raise PackageError(f'vendored {V.__file__} sha256 {mod_sha} differs from the package manifest '
                               f'{m["manifest"]["files"].get(mod_file)} (re-vendor unchanged)')
        self.path, self.V, self.m, self.manifest_sha256, self.module_sha256 = path, V, m, man_sha, mod_sha
        self.model_id = model_id
        self.self_test = m.get('self_test')

    # -- identity --------------------------------------------------------------------------------------------------------------
    @property
    def manifest(self) -> dict:
        return self.m['manifest']

    @property
    def frame_id(self) -> str:
        return self.manifest['frame']['id']

    @property
    def version(self) -> str:
        return str(self.manifest['version'])

    @property
    def tag(self) -> str:
        """File tag of every product built with this release (e.g. v3j2cand_1.1.0): never shared with another release."""
        return f'{self.model_id}_{self.version}'

    def provenance(self, kpos: dict | None = None) -> dict:
        M = self.manifest
        out = dict(model_id=self.model_id, version=M.get('version'), data_release=M['data_release'], package_dir=str(self.path),
                   manifest_sha256=self.manifest_sha256, module=f'bp3m/gaia_sys/{self.model_id}.py', module_sha256=self.module_sha256,
                   files_sha256=dict(M['files']), frame_id=self.frame_id, bright_frame=self.frame_id, parallax_zp_id=M['parallax_zp']['id'],
                   schema=str(M['schema_version']), quality_terms=self.V.quality_rule(self.m), edges=dict(self.m['edges']),
                   quasar_flag=dict(source=M['quasar_flag']['source'], table=M['quasar_flag']['table']),
                   supersedes=dict(version=M['supersedes']['version'], manifest_sha256=M['supersedes']['manifest_sha256']),
                   n10=dict(radius_arcsec=M['n10']['radius_arcsec'], sources=M['n10']['sources']),
                   terms=list(M['terms']), manifest_status=M.get('status'), self_test=self.self_test,
                   not_covered=M.get('not_covered'))
        if kpos is not None:
            out['kpos'] = kpos
        return out

    def key(self, kpos: dict | None = None) -> str:
        """Cache-key string: model id, manifest sha256, module sha256, frame id and the position table choice."""
        k = (kpos or {}).get('key', 'unset')
        return f'{self.tag}|manifest={self.manifest_sha256}|module={self.module_sha256}|frame={self.frame_id}|kpos={k}'

    # -- downloads -------------------------------------------------------------------------------------------------------------
    def required_columns(self, upstream: bool = True) -> list:
        return list(self.V.required_gaia_columns(self.m, upstream=upstream))

    def adql(self, kind: str, **kw) -> str:
        return self.V.adql_template(self.m, kind, **kw)

    # -- evaluation ------------------------------------------------------------------------------------------------------------
    def evaluate(self, df: pd.DataFrame, is_qso, n10, cov_pop) -> dict:
        """V.evaluate on BP3M rows: df carries ra, dec, gmag (= phot_g_mean_mag), astrometric_params_solved, ruwe,
        ipd_frac_multi_peak; is_qso (bool), n10 and cov_pop ((N, 3, 3) pop order, the 6p-CONDITIONED block) are given.  Missing
        inputs / NaN where the model needs a value raise (the package's own checks); nothing is filled here."""
        data = {}
        for name in ('ra', 'dec', 'phot_g_mean_mag', 'astrometric_params_solved', 'ruwe', 'ipd_frac_multi_peak'):
            col = BP3M_NAMES.get(name, name)
            if col not in df.columns:
                raise PackageError(f'{self.model_id}: input column {col!r} ({name}) missing (never filled)')
            data[name] = df[col].to_numpy()
        data['astrometric_params_solved'] = np.asarray(data['astrometric_params_solved']).astype(int)
        for name in ('ra', 'dec', 'phot_g_mean_mag', 'ruwe', 'ipd_frac_multi_peak'):
            data[name] = np.asarray(data[name], float)
        data['is_qso'] = np.asarray(is_qso, bool)
        data['n10'] = np.asarray(n10, float)
        data['cov_pop'] = np.asarray(cov_pop, float)
        try:
            return self.V.evaluate(self.m, data)
        except self.V.ModelError as ex:
            raise PackageError(f'{self.model_id} evaluate: {ex}') from None

    # -- BP3M-side terms (contract 0.B.7) ---------------------------------------------------------------------------------------
    def check_consumer_terms(self, terms: dict) -> dict:
        """terms: {term name: model_id it was calibrated on}.  V.assert_compatible refuses the manifest's incompatible terms
        (hst_1111_real4c_kpm) and any term calibrated on another model_id.  Returns the terms (for provenance)."""
        try:
            self.V.assert_compatible(self.m, dict(terms))
        except self.V.ModelError as ex:
            raise PackageError(f'BP3M-side Gaia terms refused with {self.model_id}: {ex}') from None
        return dict(terms)


_CACHE: dict = {}


def load(path=None) -> Package:
    """The package of this process (CLI path or BP3M_GAIA_PACKAGE), loaded once (strict load + self-test) per path."""
    p = package_dir(str(path) if path else None)
    if str(p) not in _CACHE:
        _CACHE[str(p)] = Package(p)
    return _CACHE[str(p)]


def set_package(path) -> Package:
    """CLI: record the package for every stage / worker (environment) and load it now (hard error if refused)."""
    pkg = load(path)
    os.environ[ENV_PACKAGE] = str(pkg.path)
    return pkg


def active() -> bool:
    return bool(os.environ.get(ENV_PACKAGE))


# -- Gaia position table (k_pos, position floors, RUWE nodes, 2p block) ---------------------------------------------------------
def _table_terms(t: dict) -> dict:
    """BP3M-side terms carried by a k_pos table, with the model_id each was calibrated on.  Tables written before model_id existed
    were fitted with kernel <kernel> -> model_id v3<kernel> (e.g. v3real4c)."""
    mid = t.get('model_id') or f"v3{t.get('kernel', 'real2p')}"
    terms = {str(t.get('version', 'kpos_table')): mid}
    pb = t.get('pm_block')
    if pb is not None:
        terms[str(pb.get('version', f"{t.get('version', 'kpos_table')}.pm_block"))] = pb.get('model_id', mid)
    return terms


def installed_kpos(pkg: Package) -> Path:
    """The installed position table of the loaded package release (KPOS_INSTALLED): file present, sha256 pinned, fitted with this
    release (manifest sha256).  Hard error otherwise (no fallback)."""
    rec = KPOS_INSTALLED.get(pkg.model_id)
    if rec is None or rec['package_manifest_sha256'] != pkg.manifest_sha256:
        raise PackageError(f'no position table installed for {pkg.model_id} manifest {pkg.manifest_sha256[:12]} (KPOS_INSTALLED); '
                           f'refit k_pos on HST with this package first')
    p = DATA / rec['file']
    if not p.is_file():
        raise PackageError(f'installed position table {p} missing')
    if _sha(p) != rec['sha256']:
        raise PackageError(f'installed position table {p.name} sha256 {_sha(p)} is not the pinned {rec["sha256"]} (never edit it)')
    return p


def kpos_choice(pkg: Package, value: str | None) -> dict:
    """The position-table choice of a package run.  value: unset / 'installed' = the table installed for this package release
    (KPOS_INSTALLED, sha256-pinned); a k_pos table JSON fitted with this package (model_id + manifest sha256 inside, checked through
    V.assert_compatible); or 'none' (TEST ONLY).  Every table goes through the same checks.  Returns a dict for provenance / cache
    keys: {'choice', 'key', 'file', 'sha256', 'version', 'installed', 'terms'}."""
    if value == 'none':
        if os.environ.get(ENV_KPOS_NONE_TEST) != '1':
            raise PackageError(f'--gaia_kpos none is for TESTS ONLY (unit position factor, no position floor): refused for '
                               f'production; set {ENV_KPOS_NONE_TEST}=1 in a test')
        return dict(choice='none', key='none-TEST-ONLY', file=None, sha256=None, version=None, installed=False, terms={},
                    warning='TEST ONLY: Gaia positions not inflated, no position floor')
    p = installed_kpos(pkg) if value in (None, '', KPOS_INSTALLED_NAME) else Path(value).resolve()
    if not p.is_file():
        raise PackageError(f'--gaia_kpos {p}: no such file')
    t = json.loads(p.read_text())
    terms = pkg.check_consumer_terms(_table_terms(t))          # real4c-calibrated tables (and their pm_block) are refused here
    if t.get('model_id') != pkg.model_id:
        raise PackageError(f'{p.name}: model_id {t.get("model_id")!r}, not the package {pkg.model_id}')
    if t.get('package_manifest_sha256') != pkg.manifest_sha256:
        raise PackageError(f'{p.name}: fitted with package manifest {t.get("package_manifest_sha256")}, not the loaded '
                           f'{pkg.manifest_sha256}')
    if t.get('package_module_sha256') not in (None, pkg.module_sha256):
        raise PackageError(f'{p.name}: fitted with package module {t.get("package_module_sha256")}, not the loaded {pkg.module_sha256}')
    sha = _sha(p); ver = str(t.get('version'))
    if ver in KPOS_SUPERSEDED or sha in KPOS_SUPERSEDED.values():
        raise PackageError(f'{p.name}: position table {ver} ({sha[:12]}) is SUPERSEDED (11-23: conservative 5p bright k_pos); use the installed '
                           f'{(KPOS_INSTALLED.get(pkg.model_id) or {}).get("file")}')
    rec = KPOS_INSTALLED.get(pkg.model_id) or {}
    inst = sha == rec.get('sha256')
    if inst and ver != rec.get('version'):
        raise PackageError(f'{p.name}: version {ver} is not the installed {rec.get("version")}')
    out = dict(choice='table', key=f'{ver}:{p.name}:{sha}', file=str(p), sha256=sha, version=ver, installed=inst, terms=terms)
    if not inst:
        out['warning'] = f'not the installed position table ({rec.get("file")} {str(rec.get("sha256"))[:12]})'
    return out


def set_kpos(pkg: Package, value: str | None) -> dict:
    """Record the choice for every stage / worker (environment: the resolved table path, or 'none')."""
    c = kpos_choice(pkg, value)
    os.environ[ENV_KPOS] = 'none' if c['choice'] == 'none' else c['file']
    return c


def current_kpos(pkg: Package) -> dict:
    return kpos_choice(pkg, os.environ.get(ENV_KPOS))


# -- derived inputs: quasar flag (template quasar_ids) -----------------------------------------------------------------------
def _qso_chunk(pkg: Package, sid, mirrors, retries=2):
    """CRF3 membership of one chunk of source_ids via the package template quasar_ids (sync upload join with an explicit MAXREC;
    TAP status must be OK = not truncated).  Returns (bool array, mirror)."""
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Gaia QSO flag TAP query (gaiadr3.agn_cross_id)')
    import pyvo
    from astropy.table import Table
    from .pipeline.download_gaia import GAIA_MAXREC
    errors = []
    for name in mirrors:
        url, tab = QSO_MIRRORS[name]
        q = pkg.adql('quasar_ids', qso_table=tab)
        for k in range(retries):
            try:
                res = pyvo.dal.TAPService(url).run_sync(q, uploads={'ids': Table({'source_id': np.asarray(sid, np.int64)})},
                                                        maxrec=GAIA_MAXREC, timeout=600)
                if str(res.query_status).upper() != 'OK':
                    raise RuntimeError(f'result status {res.query_status} (truncated)')
                r = res.to_table()['source_id']
                r = np.asarray(r, np.int64)
                if not np.isin(r, sid).all() or len(np.unique(r)) != len(r):
                    raise RuntimeError('unknown or repeated source_ids returned')
                return np.isin(sid, r), name
            except Exception as exc:                     # noqa: BLE001 - retry / next mirror (same table), then hard error
                errors.append(f'{name} attempt {k + 1}: {str(exc)[:160]}')
                time.sleep(5 * (k + 1))
    raise PackageError('quasar_ids: all TAP mirrors failed: ' + ' | '.join(errors))


def ensure_quasar_ids(pkg: Package, out_dir, stem: str, sid, verbose: bool = True) -> tuple[pd.Series, Path]:
    """CRF3 (gaiadr3.agn_cross_id) membership for the sources sid (template quasar_ids), cached in out_dir as
    <stem>_<package tag>_crf3.parquet + sidecar (source-set sha256, query, mirrors).  A cache whose sidecar does not verify is
    re-queried, never used."""
    from .gaia_n10 import set_key
    sid = np.asarray(sid, np.int64)
    if len(np.unique(sid)) != len(sid) or not (sid % 128 == 0).all():
        raise PackageError('quasar_ids: duplicate or non-int64-exact source_ids')
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{stem}_{pkg.tag}_crf3.parquet'; side = Path(str(out) + '.json')
    key = set_key(sid); query = pkg.adql('quasar_ids')
    if out.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get('source_set_sha256') == key and meta.get('sha256') == _sha(out) and meta.get('query') == query:
            C = pd.read_parquet(out)
            return C.set_index('source_id').is_crf3.loc[sid], out
    flags, used = np.zeros(len(sid), bool), []
    for i in range(0, len(sid), QSO_CHUNK):
        f, m = _qso_chunk(pkg, sid[i:i + QSO_CHUNK], list(QSO_MIRRORS)); flags[i:i + QSO_CHUNK] = f; used.append(m)
    C = pd.DataFrame({'source_id': sid, 'is_crf3': flags})
    C.to_parquet(out)
    side.write_text(json.dumps(dict(definition=pkg.manifest['gaia_inputs']['derived']['is_qso']['definition'], query=query,
                                    n_sources=len(sid), n_crf3=int(flags.sum()), source_set_sha256=key, sha256=_sha(out),
                                    mirrors=sorted(set(used)), model_id=pkg.model_id, version=pkg.version, manifest_sha256=pkg.manifest_sha256,
                                    quasar_flag=pkg.manifest['quasar_flag']['source'],
                                    created=datetime.datetime.now().isoformat(timespec='seconds')), indent=1))
    if verbose:
        print(f'  CRF3 flags {out.name}: {int(flags.sum())} of {len(sid):,} sources in gaiadr3.agn_cross_id ({sorted(set(used))})', flush=True)
    return C.set_index('source_id').is_crf3.loc[sid], out


def n10_query_for(pkg: Package):
    """The package's n10_count template with a mirror's table name (for bp3m.gaia_n10.ensure(query_for=...))."""
    return lambda tab: pkg.adql('n10_count', table=tab)


# -- 11-23: package inputs of the field-mode conditioning QSOs (template by_source_id on the main table) ----------------------------
QSO_FEATURE_COLS = ('source_id', 'ipd_frac_multi_peak', 'ruwe', 'phot_g_mean_mag', 'astrometric_params_solved')
FEATURE_MIRRORS = {'heidelberg': 'https://gaia.ari.uni-heidelberg.de/tap', 'esa': 'https://gea.esac.esa.int/tap-server/tap'}


def _feature_chunk(pkg: Package, sid, retries=2):
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Gaia feature TAP query')
    import pyvo
    from astropy.table import Table
    from .pipeline.download_gaia import GAIA_MAXREC
    q = pkg.adql('by_source_id', columns=', '.join(f'g.{c}' for c in QSO_FEATURE_COLS), table=pkg.manifest['gaia_inputs']['tables']['main'])
    errors = []
    for name, url in FEATURE_MIRRORS.items():
        for k in range(retries):
            try:
                res = pyvo.dal.TAPService(url).run_sync(q, uploads={'ids': Table({'source_id': np.asarray(sid, np.int64)})},
                                                        maxrec=GAIA_MAXREC, timeout=600)
                if str(res.query_status).upper() != 'OK':
                    raise RuntimeError(f'result status {res.query_status} (truncated)')
                r = res.to_table().to_pandas(); r['source_id'] = r.source_id.astype(np.int64)
                if len(r) != len(sid) or r.source_id.duplicated().any() or not np.isin(r.source_id, sid).all():
                    raise RuntimeError(f'{len(r)} rows for {len(sid)} sources (missing / unknown / repeated)')
                return r.set_index('source_id').loc[np.asarray(sid, np.int64)].reset_index(), name
            except Exception as exc:                     # noqa: BLE001 - retry / next mirror, then hard error
                errors.append(f'{name} attempt {k + 1}: {str(exc)[:160]}'); time.sleep(5 * (k + 1))
    raise PackageError('by_source_id: all TAP mirrors failed: ' + ' | '.join(errors))


def ensure_qso_features(pkg: Package, out_dir, stem: str, sid, verbose: bool = True) -> tuple[pd.DataFrame, Path]:
    """Package inputs (ipd_frac_multi_peak, RUWE, G, solution type) of the field-mode conditioning QSOs, fetched by source_id through the
    package template by_source_id (sync upload join, explicit MAXREC, status OK, every id returned), cached as
    <stem>_<package tag>_qsofeat.parquet + sidecar (source-set sha256, query).  A cache whose sidecar does not verify is re-queried."""
    from .gaia_n10 import set_key
    sid = np.asarray(sid, np.int64)
    if len(np.unique(sid)) != len(sid) or not (sid % 128 == 0).all():
        raise PackageError('qso features: duplicate or non-int64-exact source_ids')
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{stem}_{pkg.tag}_qsofeat.parquet'; side = Path(str(out) + '.json')
    key = set_key(sid)
    query = pkg.adql('by_source_id', columns=', '.join(f'g.{c}' for c in QSO_FEATURE_COLS), table=pkg.manifest['gaia_inputs']['tables']['main'])
    if out.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get('source_set_sha256') == key and meta.get('sha256') == _sha(out) and meta.get('query') == query:
            return pd.read_parquet(out).set_index('source_id').loc[sid].reset_index(), out
    parts, used = [], []
    for i in range(0, len(sid), QSO_CHUNK):
        d, m = _feature_chunk(pkg, sid[i:i + QSO_CHUNK]); parts.append(d); used.append(m)
    C = pd.concat(parts, ignore_index=True)
    C.to_parquet(out)
    side.write_text(json.dumps(dict(query=query, n_sources=len(sid), source_set_sha256=key, sha256=_sha(out), mirrors=sorted(set(used)),
                                    model_id=pkg.model_id, version=pkg.version, manifest_sha256=pkg.manifest_sha256,
                                    created=datetime.datetime.now().isoformat(timespec='seconds')), indent=1))
    if verbose:
        print(f'  QSO package inputs {out.name}: {len(sid):,} sources ({sorted(set(used))})', flush=True)
    return C, out
