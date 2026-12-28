"""Gaia data release selection for every BP3M level (2026-12-02; design ~/data_bootes/bp3m/dr4_bp3m/DR4_BP3M_DESIGN.md).

User 12-02: "We are going all in on DR4". DR4 is the DEFAULT release; `--gaia_release dr3` (or BP3M_GAIA_RELEASE=dr3) reproduces
DR3 behaviour bit for bit (same tables, directories, file names, corrections).

One `Release` record per release holds everything that differs between them:
- the TAP tables and the join BP3M downloads;
- the reference epoch (2016.0 for DR3, 2017.5 for DR4);
- the field sub-directory (`Gaia/` for DR3, untouched; `Gaia_dr4/` for DR4) and the results-directory tag ('' / '_dr4');
- the corrections allowed with it.

The process-wide release is read from the environment variable BP3M_GAIA_RELEASE on every call (like BP3M_GAIA_MODEL), so a
release set in a CLI's main() reaches fork / forkserver / spawn workers alike.

Release stamp: every DR4 table / sidecar BP3M writes carries "gaia_release": "dr4"; `check_stamp` refuses a file whose stamp differs
from the run's release. Unstamped files are legacy DR3 by definition (everything written before 12-02), so a DR4 run refuses them
and a DR3 run accepts them.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ENV = 'BP3M_GAIA_RELEASE'
DEFAULT = 'dr4'                       # user 12-02
STAMP_KEY = 'gaia_release'

# J2000.0 = MJD 51544.5; Julian year = 365.25 d
def _jyear_to_mjd(jy: float) -> float:
    return 51544.5 + (jy - 2000.0) * 365.25


@dataclass(frozen=True)
class Release:
    name: str
    ref_epoch: float                  # Julian year of the catalogue positions
    subdir: str                       # <field>/<subdir>/ holds this release's Gaia products
    results_tag: str                  # appended to BP3M_results / suffix directories ('' for DR3: unchanged names)
    source_table: str                 # astrometry table queried
    photometry_table: str | None      # joined on source_id (None: photometry is in source_table)
    flags_table: str | None
    dsc_table: str | None             # classprob_dsc_combmod_* source (gaia_source in DR4)
    qso_table: str
    galaxy_table: str
    crf_table: str | None
    # solution codes in BP3M's internal column astrometric_params_solved
    codes_2p: tuple = (3,)
    codes_5p: tuple = ()
    codes_6p: tuple = ()
    # interim correction mode the Gaia model must carry with this release (None: the DR3 model family applies)
    required_model: str | None = None
    provisional: tuple = field(default_factory=tuple)

    @property
    def ref_mjd(self) -> float:
        return _jyear_to_mjd(self.ref_epoch)

    @property
    def tables(self) -> dict:
        return {k: getattr(self, k) for k in ('source_table', 'photometry_table', 'flags_table', 'dsc_table',
                                              'qso_table', 'galaxy_table', 'crf_table') if getattr(self, k)}


RELEASES = {
    'dr3': Release(name='dr3', ref_epoch=2016.0, subdir='Gaia', results_tag='',
                   source_table='gaiadr3.gaia_source', photometry_table=None, flags_table=None, dsc_table=None,
                   qso_table='gaiadr3.qso_candidates', galaxy_table='gaiadr3.galaxy_candidates', crf_table=None,
                   codes_2p=(3,), codes_5p=(31,), codes_6p=(95,)),
    # DR4 (user 12-02): all_source_astrometry AGIS rows (astro_pipeline = 3, quality_flag = 0), 2p (3) and 6p (95); no 5p exists.
    # 12-09: model d4k (bp3m.gaia_d4k; tpb + d4k mean + zp_star, d4k covariance, field modes).  Pre-12-09 interim (explicit spec only):
    # parallax -= tentative_parallax_bias, every astrometric error x 1.165 (mean of DPAC's 1.03-1.3).
    'dr4': Release(name='dr4', ref_epoch=2017.5, subdir='Gaia_dr4', results_tag='_dr4',
                   source_table='gaiadr4.all_source_astrometry', photometry_table='gaiadr4.all_source_photometry',
                   flags_table='gaiadr4.all_source_flags', dsc_table='gaiadr4.gaia_source',
                   qso_table='gaiadr4.qso_candidates', galaxy_table='gaiadr4.galaxy_candidates', crf_table='gaiadr4.gaia_crf4',
                   codes_2p=(3,), codes_5p=(), codes_6p=(95,),
                   required_model='release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none',
                   provisional=('Gaia DR4 model d4k (user 12-09; replaces the interim x1.165, which stays only as an explicit spec); '
                                'package version / sha256 in run_config gaia_d4k',
                                'quality rule dr4_q0 (preliminary pop_fit spec q0, no RUWE; references = q0_ref_ok incl. 2p, '
                                '2p_flagged rows kept but never references; calibrators = q0_clean incl. 5 sigma C*; re-issue '
                                'expected after the DR4 systematics model)',
                                'telescope calibrations (HST GDC / noise model / floors) are the DR3 '
                                'v3j2cand-era ones (user 12-02: good enough for initial DR4 tests; rebuilt after the DR4 tables and '
                                'DR4 Gaia systematics models); Euclid: a DR4 run needs a store built on DR4, and a provisional Euclid '
                                'calibration only with --euclid_provisional_calibration (recorded as gaia_provisional_euclid)')),
}

# DR4 quality / selection rule (PROVISIONAL until the D4 fraction-matching study)
DR4_ASTRO_PIPELINE_AGIS = 3
DR4_RUWE_MAX = 1.4   # 12-03 LEGACY: only the frozen cone-cache text + the cone CSV's legacy clean_label column; never a cut
                     # (DR4 quality = bp3m.gaia_quality q0: no RUWE; readers replace clean_label with q0_clean)


def get(name: "str | Release | None" = None) -> Release:
    if isinstance(name, Release):
        return name
    n = (name or os.environ.get(ENV) or DEFAULT).strip().lower()
    if n not in RELEASES:
        raise ValueError(f"unknown Gaia release {n!r} (known: {sorted(RELEASES)})")
    return RELEASES[n]


def current() -> Release:
    return get(None)


def set_current(name: "str | None") -> Release:
    """Set the process-wide release (environment, so every worker sees it). None -> DEFAULT."""
    r = get(name or DEFAULT)
    os.environ[ENV] = r.name
    return r


def is_dr4(rel: "str | Release | None" = None) -> bool:
    return get(rel).name == 'dr4'


def gaia_dir(output_dir, field_name, rel: "str | Release | None" = None) -> Path:
    """<output_dir>/<field>/<release subdir>: the ONLY place a field's Gaia products for that release live."""
    return Path(output_dir) / field_name / get(rel).subdir


def results_name(base: str, rel: "str | Release | None" = None) -> str:
    """'BP3M_results' -> 'BP3M_results_dr4' for DR4 (DR3 names unchanged). Idempotent."""
    tag = get(rel).results_tag
    return base if (not tag or base.endswith(tag)) else base + tag


def recorded(cfg: "dict | None") -> str:
    """Release recorded by an alignment's run_config.json; a run_config without the key predates 12-02 and is DR3."""
    return str((cfg or {}).get(STAMP_KEY) or 'dr3').strip().lower()


def adopt_upstream(cfg: "dict | None", stage: str, upstream: str) -> Release:
    """12-02 (user): a downstream stage (bp3m-v2, pop fits v1 / v2 / rotation, CTE, egsf, ...) runs on the Gaia release of the
    alignment it reads -- the one recorded in that run_config.json -- unless the user explicitly asked for one
    (BP3M_GAIA_RELEASE / --gaia_release), which must then agree (a release change needs its own alignment: hard error).
    Sets the process-wide release (environment: workers inherit it; call before any worker pool) and returns it.
    cfg None (no upstream alignment) leaves the release as it is."""
    if cfg is None:
        return current()
    rec = get(recorded(cfg))
    exp = os.environ.get(ENV)
    if exp and get(exp).name != rec.name:
        raise SystemExit(f"{stage}: Gaia release {get(exp).name.upper()} was requested ({ENV} / --gaia_release) but the {upstream} "
                         f"alignment ran on Gaia {rec.name.upper()}; DR3 and DR4 products are never mixed -- use that "
                         f"release, or point at an alignment of the release you want")
    if not exp:
        print(f"  {stage}: Gaia {rec.name.upper()} (the release recorded by the {upstream} alignment)")
    set_current(rec.name)
    return rec


def default_upstream(field_dir, base: str = 'BP3M_results') -> str:
    """Upstream results directory when the user names none.  An explicitly requested release picks its own name
    (BP3M_results / BP3M_results_dr4); otherwise the default release's directory if it exists, else the other release's;
    neither exists -> the default release's name (the caller reports it missing).  Printed whenever it is not obvious."""
    from pathlib import Path as _P
    exp = os.environ.get(ENV)
    if exp:
        return results_name(base, exp)
    names = [results_name(base, DEFAULT)] + [results_name(base, r) for r in sorted(RELEASES) if r != DEFAULT]
    names = list(dict.fromkeys(names))
    hits = [n for n in names if (_P(field_dir) / n).is_dir()]
    if hits and hits[0] != names[0]:
        print(f"  no {names[0]} in {_P(field_dir).name}: using {hits[0]} (no release requested; its run_config sets the release)")
    elif len(hits) > 1:
        print(f"  {_P(field_dir).name}: {', '.join(hits)} exist; using {hits[0]} (default release {DEFAULT.upper()}); "
              f"pass the directory name or --gaia_release to choose")
    return hits[0] if hits else names[0]


def table_release(df, default: "str | None" = None) -> str:
    """12-02: the release of a Gaia TABLE from its stamp column (download_gaia writes gaia_release on every DR4 row; DR3 tables have
    none).  A table without the column -> `default` (None: the process release).  Mixed releases are a hard error."""
    if df is not None and 'gaia_release' in getattr(df, 'columns', ()):
        v = set(df['gaia_release'].dropna().astype(str).str.strip().str.lower())
        if len(v) > 1:
            raise ValueError(f'Gaia table mixes releases {sorted(v)}')
        if v:
            return get(v.pop()).name
    return get(default).name if default is not None else current().name


def stamp(meta: dict, rel: "str | Release | None" = None) -> dict:
    """Return meta with the release stamp and tables added.  DR3 sidecars stay UNSTAMPED (unchanged keys, so every existing DR3
    cache still validates and DR3 runs stay bit-identical); unstamped = DR3 by definition."""
    r = get(rel)
    out = dict(meta)
    if r.name != 'dr3':
        out[STAMP_KEY] = r.name
        out['gaia_tables'] = r.tables
    return out


def file_release(meta: "dict | None") -> str:
    """Release recorded in a sidecar dict; unstamped (legacy) = dr3."""
    return (meta or {}).get(STAMP_KEY, 'dr3')


def sidecar_release(path) -> str:
    """Release of a Gaia CSV from its sidecar (<stem>.query.json, or <file>.json). No sidecar = legacy DR3."""
    p = Path(path)
    for cand in (p.with_suffix('.query.json'), Path(str(p) + '.json'), p.with_suffix('.json')):
        if cand.exists():
            try:
                return file_release(json.loads(cand.read_text()))
            except Exception as exc:      # noqa: BLE001
                raise RuntimeError(f'unreadable Gaia sidecar {cand}: {exc!r}') from exc
    return 'dr3'


def check_stamp(path, what: str = 'Gaia table', rel: "str | Release | None" = None, df=None) -> None:
    """Hard error when a Gaia file's release differs from the run's release (no silent DR3/DR4 mixing).
    With df, a 'gaia_release' column (DR4 tables carry one) must agree as well."""
    r = get(rel)
    got = sidecar_release(path)
    if df is not None and STAMP_KEY in getattr(df, 'columns', ()):
        vals = set(map(str, df[STAMP_KEY].dropna().unique()))
        if vals and vals != {r.name}:
            raise SystemExit(f'{what} {path}: column gaia_release = {sorted(vals)} but this run uses Gaia {r.name.upper()}')
        if vals:
            got = r.name
    if got != r.name:
        raise SystemExit(f'{what} {path} is Gaia {got.upper()} but this run uses Gaia {r.name.upper()} '
                         f'(--gaia_release {got} to use it; DR3 and DR4 products are never mixed)')


def run_config_record(rel: "str | Release | None" = None) -> dict:
    """Keys every run_config.json records about the Gaia release."""
    r = get(rel)
    rec = {'gaia_release': r.name, 'gaia_tables': r.tables, 'gaia_ref_epoch': r.ref_epoch, 'gaia_subdir': r.subdir}
    if r.name == 'dr4':
        rec['gaia_selection'] = (f'{r.source_table} astro_pipeline={DR4_ASTRO_PIPELINE_AGIS} & quality_flag=0 '
                                 f'(2p astrometric_params=3 and 6p =95)')
        from . import gaia_quality as _gq, gaia_dr4_inputs as _gi   # 12-03 (user): the pop_fit q0 rule, no RUWE
        rec.update(_gq.rule_record())
        rec['gaia_dr4_inputs_manifest'] = {'version': _gi.manifest()['version'], 'sha256': _gi.manifest_sha256()}
        rec['gaia_provisional'] = list(r.provisional)
        _eu = os.environ.get('BP3M_EUCLID_PROVISIONAL_CAL')
        if _eu:                           # 12-03: the explicit opt-in to a provisional Euclid calibration (euclid_store)
            rec['gaia_provisional_euclid'] = (f'Euclid calibration {_eu} accepted as PROVISIONAL (--euclid_provisional_calibration / '
                                              f'BP3M_EUCLID_PROVISIONAL_CAL); details in euclid_stores[...].calibration.provisional')
            rec['gaia_provisional'].append(rec['gaia_provisional_euclid'])
        # user 12-02 (second round): HST-side models trained on DR3 labels are KEPT for interim DR4 runs, recorded as such
        rec['hst_models_trained_on'] = ('Gaia DR3: pos_corr_model / GDC, hst_noise_model, hst_prior, Euclid GROUP_SIGMA '
                                        '(kept for interim DR4 runs, user 12-02; retrain on DR4 in P4)')
    else:
        rec['gaia_quality_rule'] = 'DR3 apply_quality_flags (ruwe<=1.4, AEN_sig<=2, C* sigma clip)'
    return rec


def subdir(rel: "str | Release | None" = None) -> str:
    """The field sub-directory of the run's Gaia release ('Gaia' for DR3, 'Gaia_dr4' for DR4)."""
    return get(rel).subdir


# ── 12-03 (Euclid DR4 audit): release-aware helpers for the Gaia + Euclid path ────────────────────────────────────────────────
def astrometric_codes(rel: "str | Release | None" = None) -> tuple:
    """astrometric_params_solved codes of the release's full-astrometry (PM + parallax) solutions: DR3 (31, 95), DR4 (95,)."""
    r = get(rel)
    return tuple(r.codes_5p) + tuple(r.codes_6p)


def ref_epochs(df, rel: "str | Release | None" = None):
    """Per-row Gaia reference epoch [Julian yr] of a table: its own ref_epoch (or Gaia_time) column -- a DR4 table is at 2017.5,
    a DR3 one at 2016.0 -- never a hard-coded value.  A table WITHOUT the column takes the epoch of its release (stamp column,
    else `rel`, else the process release); a column with missing values on rows that carry a position is a hard error."""
    import numpy as np
    for c in ('ref_epoch', 'Gaia_time'):
        if c in getattr(df, 'columns', ()):
            v = df[c].to_numpy(float)
            if (~np.isfinite(v)).any():
                raise ValueError(f'Gaia table: {int((~np.isfinite(v)).sum())} rows without {c} (no fallback epoch)')
            return v
    return np.full(len(df), get(table_release(df, rel)).ref_epoch, float)


def model_copy_path(raw, model: str, rel: "str | Release | None" = None) -> Path:
    """The corrected copy of a RAW field Gaia table for the run's table tag `model` (the <tag> of ..._gaiacorr_<tag>.csv):
      DR4 'tpb'      -> Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv      (bp3m.gaia_zp.copy_path_tpb, the copy bp3m_run builds);
      DR3 model tags -> Gaia/corrected_bp3m/<name-.csv>_gaiacorr_<tag>.csv (bp3m.gaia_corrected copies).
    12-03: the Euclid focal-plane list / ground re-admission / Gaia-only seeds hard-coded the DR3 form for both releases (a DR4
    run looked for Gaia_dr4/corrected_bp3m/..._gaia_gaiacorr_tpb.csv, which never exists).  The raw table must live in the
    release's own sub-directory (hard error otherwise: never a DR3 table on a DR4 run)."""
    r = get(rel)
    raw = Path(raw)
    if raw.parent.name != r.subdir:
        raise SystemExit(f'Gaia table {raw} is not in the Gaia {r.name.upper()} folder <field>/{r.subdir}/ (DR3 and DR4 tables '
                         f'are never mixed; point the list at the {r.subdir}/ tables)')
    if model == 'tpb':
        if r.name != 'dr4':
            raise SystemExit(f'Gaia table tag tpb (DR4 tentative_parallax_bias) on a Gaia {r.name.upper()} run')
        from .gaia_zp import copy_path_tpb
        return copy_path_tpb(raw)
    if is_d4k_tag(model):                    # 12-09: d4k copy of the loaded package / domain policy (the tag must be theirs)
        if r.name != 'dr4':
            raise SystemExit(f'Gaia table tag {model} (DR4 model d4k) on a Gaia {r.name.upper()} run')
        from . import gaia_d4k as _d4k
        c = _d4k.copy_path(raw)
        if not c.name.endswith(f'_gaiacorr_{model}.csv'):
            raise SystemExit(f'Gaia table tag {model} is not the loaded d4k package / domain policy ({c.name})')
        return c
    if r.name == 'dr4':
        raise SystemExit(f'Gaia DR4 run: table tag {model!r} is not a DR4 table (only d4k / tpb copies exist on DR4; no DR3 model '
                         f'copy may be used)')
    return raw.parent / 'corrected_bp3m' / f'{raw.name[:-4]}_gaiacorr_{model}.csv'


def ensure_model_copy(raw, model: str, rel: "str | Release | None" = None) -> Path:
    """model_copy_path, building a missing DR4 tpb copy (deterministic, stamp-checked: bp3m.gaia_zp.build_copy_tpb -- the copy
    bp3m_run builds for the pointing tables).  DR3 model copies are never built here (missing = hard error at the caller)."""
    c = model_copy_path(raw, model, rel)
    if model == 'tpb':
        from .gaia_zp import build_copy_tpb
        c2 = build_copy_tpb(raw)
        assert os.path.abspath(c2) == os.path.abspath(c), (c2, c)       # 12-27: the builders answer with absolute paths
    elif is_d4k_tag(model):
        from . import gaia_d4k as _d4k
        c2 = _d4k.build_copy(raw, verbose=False)
        assert os.path.abspath(c2) == os.path.abspath(c), (c2, c)       # 12-27: the builders answer with absolute paths
    return c


def is_d4k_tag(model) -> bool:
    """12-09: the table tag of a d4k copy (<stem>_gaiacorr_d4k_<version>_<policy>.csv)."""
    return str(model or '').startswith('d4k_')


def is_dr4_copy_tag(model) -> bool:
    """A DR4 corrected-copy table tag (sidecar names its source cone): d4k (12-09) or the interim tpb."""
    return model == 'tpb' or is_d4k_tag(model)
