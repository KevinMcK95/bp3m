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
    # Interim corrections only: parallax -= tentative_parallax_bias, every astrometric error x 1.165 (mean of DPAC's 1.03-1.3).
    'dr4': Release(name='dr4', ref_epoch=2017.5, subdir='Gaia_dr4', results_tag='_dr4',
                   source_table='gaiadr4.all_source_astrometry', photometry_table='gaiadr4.all_source_photometry',
                   flags_table='gaiadr4.all_source_flags', dsc_table='gaiadr4.gaia_source',
                   qso_table='gaiadr4.qso_candidates', galaxy_table='gaiadr4.galaxy_candidates', crf_table='gaiadr4.gaia_crf4',
                   codes_2p=(3,), codes_5p=(), codes_6p=(95,),
                   required_model='release=dr4;zp=tpb;inflate=1.165',
                   provisional=('error inflation x1.165 uniform (interim, user 12-02; DR4 systematics model pending)',
                                'quality rule quality_flag=0 & ruwe<=1.4 (D4 fraction-matching thresholds pending)',
                                'no colour-excess (C*) cut (DR4 C colour trend not yet calibrated)',
                                'telescope calibrations (HST GDC / noise model / floors, Euclid camera / error model) are the DR3 '
                                'v3j2cand-era ones (user 12-02: good enough for initial DR4 tests; rebuilt after the DR4 tables and '
                                'DR4 Gaia systematics models)')),
}

# DR4 quality / selection rule (PROVISIONAL until the D4 fraction-matching study)
DR4_ASTRO_PIPELINE_AGIS = 3
DR4_RUWE_MAX = 1.4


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
        rec['gaia_quality_rule'] = f'clean_label = ruwe<={DR4_RUWE_MAX} (PROVISIONAL)'
        rec['gaia_provisional'] = list(r.provisional)
        # user 12-02 (second round): HST-side models trained on DR3 labels are KEPT for interim DR4 runs, recorded as such
        rec['hst_models_trained_on'] = ('Gaia DR3: pos_corr_model / GDC, hst_noise_model, hst_prior, Euclid GROUP_SIGMA '
                                        '(kept for interim DR4 runs, user 12-02; retrain on DR4 in P4)')
    else:
        rec['gaia_quality_rule'] = 'DR3 apply_quality_flags (ruwe<=1.4, AEN_sig<=2, C* sigma clip)'
    return rec


def subdir(rel: "str | Release | None" = None) -> str:
    """The field sub-directory of the run's Gaia release ('Gaia' for DR3, 'Gaia_dr4' for DR4)."""
    return get(rel).subdir
