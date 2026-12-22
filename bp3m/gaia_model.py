"""Gaia error / systematics model shared by every BP3M level (2026-10-28; plan hst_dist_corr/GAIA_SYSTEMATICS_BP3M_PLAN.md).

Every place that weights a Gaia measurement (solver, cross-match, catalogue builder, GDC header-frame labels, QSO vetting,
synthetic fields, ground alignment) builds the PUBLISHED covariance its own way (its own parameter order and fallbacks for
missing errors) and then calls `inflate` here for the model-dependent part, so one spec controls all of them:

    cov   = fab_scalar  Fabricius+21 scalar sigma multipliers by solution type (1.22 6p / 1.05 5p / 1.00 2p) [default]
            fab_mag     Fabricius+21 Fig. 19/20 magnitude-dependent multipliers (astro_utils.gaia_cov_scale_vector)
            as_given    no multiplier: the catalogue's *_error / *_corr already encode the model covariance
    floor = diag        Vasiliev & Baumgardt 21 floors (0.026 mas/yr PM, 0.011 mas parallax) on each star's diagonal [default]
            none        no floor
            modes       no per-star floor: the systematic is carried by shared field modes (later phase)

Spec string: "cov=<...>;floor=<...>" (order free, missing keys = defaults); "" or "default" = the defaults.
The process-wide model is read from the environment variable BP3M_GAIA_MODEL on every call, so a model set in a CLI's
main() before any worker pool exists reaches fork / forkserver / spawn workers alike (the old module-global
astro_utils.GAIA_UWU_MAG did not reach forkserver indv workers).  Defaults reproduce the pre-2026-10-28 numbers bit for bit.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
import numpy as np
from .astro_utils import GAIA_SYS_DICT

ENV = 'BP3M_GAIA_MODEL'
_CHOICES = {'cov': ('fab_scalar', 'fab_mag', 'as_given'), 'floor': ('diag', 'none', 'modes'), 'modes': None,   # modes: a path
            'zp': ('l21', 'tpb', 'd4k', 'none'), 'release': ('dr3', 'dr4'), 'inflate': None}
# 12-02 (user): Gaia DR4 has ONE interim model until the pop-fit sessions deliver a DR4 systematics model: the published
# covariance x inflate^2 (inflate = 1.165, the mean of DPAC's 1.03-1.3) and parallax - tentative_parallax_bias (zp=tpb).  Every
# DR3 component (Fabricius multipliers, VB21 floor, L21, field modes, model copies / packages / kpos) is refused with DR4.
DR4_INTERIM = 'release=dr4;zp=tpb;inflate=1.165'
# 12-09 (user): THE DR4 model is the Gaia pop-fit session's d4k package (bp3m.gaia_d4k): corrected astrometry + d4k covariance carried
# by the d4k copy of each cone (cov=as_given), field term by field modes (floor=modes).  DR4 default; x1.165 only by the explicit
# DR4_INTERIM spec (reproducing / inheriting pre-12-09 runs).  d4k with any inflate is refused (never stacked).
DR4_D4K = 'release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none'
CANONICAL = (0, 1, 2, 3, 4)          # axis positions of (ra*, dec, pmra, pmdec, parallax) in the solver's 5x5 order


@dataclass(frozen=True)
class GaiaModel:
    cov: str = 'fab_scalar'
    floor: str = 'diag'
    modes: str = 'none'          # field-mode npz (handoff 3.2) or 'none'
    zp: str = 'l21'              # parallax zero point: Lindegren+21 (default since 2026-10-28, user) or none (legacy runs);
                                 # tpb = DR4 tentative_parallax_bias (DR4 only)
    release: str = 'dr3'         # Gaia release the model belongs to (12-02); must equal the run's release (bp3m.gaia_release)
    inflate: str = 'none'        # DR4 only: one scalar multiplier on every astrometric standard error

    @classmethod
    def parse(cls, spec: "str | GaiaModel | None") -> "GaiaModel":
        """'' / 'default' = the default model of the run's Gaia release (DR3: cov=fab_scalar;floor=diag;zp=l21, unchanged;
        DR4: the d4k model DR4_D4K, 12-09; the interim DR4_INTERIM only by explicit spec)."""
        if isinstance(spec, GaiaModel):
            return spec
        s = (spec or '').strip()
        if s in ('', 'default'):
            from . import gaia_release as _gr
            return cls() if _gr.current().name == 'dr3' else cls.parse(DR4_D4K)
        kw = {}
        for tok in s.replace(',', ';').split(';'):
            if not tok.strip():
                continue
            if '=' not in tok:
                raise ValueError(f"gaia model spec {spec!r}: token {tok!r} is not key=value")
            k, v = (t.strip() for t in tok.split('=', 1))
            if k not in _CHOICES:
                raise ValueError(f"gaia model spec {spec!r}: unknown key {k!r} (known: {sorted(_CHOICES)})")
            if _CHOICES[k] is not None and v not in _CHOICES[k]:
                raise ValueError(f"gaia model spec {spec!r}: {k}={v!r} not in {_CHOICES[k]}")
            kw[k] = v
        if kw.get('release') == 'dr4' and kw.get('zp', 'd4k' if 'inflate' not in kw else 'tpb') == 'd4k':
            # 12-09: the d4k model.  Field modes (floor=modes;modes=<npz>) carry its correlated field term; nothing else may be named
            bad = {k: v for k, v in kw.items() if (k == 'cov' and v != 'as_given') or (k == 'floor' and v not in ('none', 'modes'))}
            if bad:
                raise ValueError(f"gaia model spec {spec!r}: {bad} is a DR3 component; the DR4 d4k model is {DR4_D4K!r} "
                                 f"(+ floor=modes;modes=<npz>)")
            if kw.get('inflate', 'none') != 'none':
                raise ValueError(f"gaia model spec {spec!r}: d4k is built on the RAW catalogue covariance; an inflate factor on top "
                                 f"double counts (package incompatible_consumer_terms bp3m_dr4_uniform_1p165): refused")
            kw.update(cov='as_given', zp='d4k', inflate='none'); kw.setdefault('floor', 'none')
        elif kw.get('release') == 'dr4':
            # the DR4 interim model (pre-12-09): no DR3 component may be named (cov / floor default to as_given / none, zp must be tpb)
            bad = {k: v for k, v in kw.items() if (k == 'cov' and v != 'as_given') or (k == 'floor' and v != 'none')
                   or (k == 'modes' and v != 'none') or (k == 'zp' and v != 'tpb')}
            if bad:
                raise ValueError(f"gaia model spec {spec!r}: {bad} is a DR3 component; Gaia DR4 has only d4k {DR4_D4K!r} and the "
                                 f"interim {DR4_INTERIM!r} (user 12-02: no DR3 correction, floor or field mode on DR4)")
            kw.setdefault('cov', 'as_given'); kw.setdefault('floor', 'none'); kw.setdefault('zp', 'tpb')
            try:
                f = float(kw.get('inflate', 'x'))
            except ValueError:
                raise ValueError(f"gaia model spec {spec!r}: DR4 needs inflate=<float> (interim {DR4_INTERIM!r})")
            if not 1.0 <= f <= 3.0:
                raise ValueError(f"gaia model spec {spec!r}: inflate={f} outside [1, 3]")
            kw['inflate'] = f'{f:g}'
        else:
            if kw.get('zp') in ('tpb', 'd4k'):
                raise ValueError(f"gaia model spec {spec!r}: zp={kw['zp']} is a DR4 correction (needs release=dr4; d4k is never "
                                 f"applied to DR3)")
            if kw.get('inflate', 'none') != 'none':
                raise ValueError(f"gaia model spec {spec!r}: inflate is a DR4 interim key (release=dr4)")
        m = cls(**kw)
        if m.modes != 'none' and m.floor == 'diag':
            raise ValueError(f"gaia model spec {spec!r}: field modes with the per-star VB21 floor would count the same "
                             f"systematic twice; use floor=modes (floor moved into the modes) or floor=none")
        if m.modes == 'none' and m.floor == 'modes':
            raise ValueError(f"gaia model spec {spec!r}: floor=modes needs a modes=<npz> file")
        return m

    @property
    def spec(self) -> str:
        if self.release == 'dr4':
            return (f"release=dr4;cov={self.cov};floor={self.floor};zp={self.zp};inflate={self.inflate}"
                    + (f";modes={self.modes}" if self.modes != 'none' else ''))
        return f"cov={self.cov};floor={self.floor};zp={self.zp}" + (f";modes={self.modes}" if self.modes != 'none' else '')

    @property
    def inflate_factor(self) -> float:
        return 1.0 if self.inflate == 'none' else float(self.inflate)

    @property
    def is_default(self) -> bool:
        return self == GaiaModel() or self == GaiaModel.parse(DR4_D4K)

    @property
    def is_d4k(self) -> bool:
        return self.release == 'dr4' and self.zp == 'd4k'

    @property
    def correction_mode(self) -> str:
        if self.release == 'dr4':
            return 'd4k' if self.zp == 'd4k' else f'interim_x{self.inflate}'
        return f'dr3:{self.cov}/{self.floor}/{self.zp}'


# Runs recorded before the zp key existed (or with no gaia_model at all) used published parallaxes
LEGACY = GaiaModel(zp='none')


def parse_recorded(rec) -> GaiaModel:
    """A model READ BACK from a run_config: nothing recorded, or a spec recorded before the zp key existed (2026-10-28),
    means the run used published parallaxes (zp=none).  User-given specs go through GaiaModel.parse (default zp=l21)."""
    if not rec:
        return LEGACY
    s = str(rec)
    return GaiaModel.parse(s if 'zp=' in s else s + ';zp=none')


def check_release(m: GaiaModel, what: str = 'Gaia model') -> GaiaModel:
    """12-02: the model must belong to the run's Gaia release (bp3m.gaia_release): a DR3 model on DR4 data (or the reverse) is
    a hard error, never a silent correction from the wrong release."""
    from . import gaia_release as _gr
    r = _gr.current().name
    if m.release != r:
        raise SystemExit(f"{what} {m.spec!r} is a Gaia {m.release.upper()} model but the run's Gaia release is {r.upper()} "
                         f"({_gr.ENV} / --gaia_release); DR3 corrections are never applied to DR4 (user 12-02)")
    return m


def current() -> GaiaModel:
    """The process-wide model (environment variable BP3M_GAIA_MODEL; the release's default when unset).  Checked against the
    run's Gaia release on every call."""
    return check_release(GaiaModel.parse(os.environ.get(ENV, '')))


def set_current(model: "str | GaiaModel | None") -> GaiaModel:
    """Set the process-wide model.  Call in a CLI's main() BEFORE any worker pool is created, so every worker inherits it."""
    m = check_release(GaiaModel.parse(model))
    os.environ[ENV] = m.spec
    return m


ENV_FILES = 'BP3M_GAIA_FILES'


def override_files() -> "list | None":
    """Gaia CSV(s) that replace the field's canonical files (environment BP3M_GAIA_FILES, os.pathsep-separated), or None."""
    v = os.environ.get(ENV_FILES, '')
    return [p for p in v.split(os.pathsep) if p] or None


def files_md5(paths) -> "str | None":
    import hashlib
    from pathlib import Path
    from .file_hash import md5 as _fh_md5     # 12-16 ramfix: chunked + memoised (same digest)
    out = [_fh_md5(p) for p in (paths or []) if p is not None and Path(p).exists()]
    return ','.join(out) or None


def set_override_files(paths) -> "list | None":
    """Use these Gaia CSV(s) instead of the field's canonical files at every level (set before any worker pool exists).
    Hard errors: a missing file, or a file named *_gaia.csv (overrides live in Gaia/corrected/ as *_gaiacorr_<model>.csv so
    the canonical glob fallback can never mix them with the originals)."""
    from pathlib import Path
    if not paths:
        os.environ.pop(ENV_FILES, None); return None
    paths = [str(Path(p).resolve()) for p in paths]
    for p in paths:
        if not Path(p).exists():
            raise SystemExit(f"--gaia_csv_override: {p} does not exist")
        if p.endswith('_gaia.csv'):
            raise SystemExit(f"--gaia_csv_override: {p} is named like a canonical field file (*_gaia.csv); "
                             f"name overrides *_gaiacorr_<model>.csv")
    os.environ[ENV_FILES] = os.pathsep.join(paths)
    return paths


def gaia_data_record() -> dict:
    """12-16: where this process reads Gaia DR4 inputs: 'local' (--gaia_data_path PATH = env GAIA_DR4_ROOT; every input from files
    under PATH, a missing one is a hard error) or 'server' (the ESA / TAP services).  + the optional spurious_signal pin."""
    import os
    root = os.environ.get('GAIA_DR4_ROOT')
    pin = os.environ.get('BP3M_GAIA_SPUR_PINNED')
    rec = {'gaia_data_mode': 'local' if root else 'server', 'gaia_data_path': root or None, 'gaia_spur_pinned': pin or None}
    from . import gaia_store as _gs
    if _gs.enabled():                       # store5: the shared tiled store folder
        rec['gaia_store_path'] = os.environ.get(_gs.ENV_ROOT)
    if root:
        from .pipeline import download_gaia_dr4_local as _lq
        rec['gaia_data_tables'] = _lq.provenance(tables=('all_source_astrometry', 'all_source_photometry', 'all_source_flags',
                                                         'gaia_source', 'spurious_signal'))['tables']
    return rec


def provenance() -> dict:
    """run_config.json entries for the Gaia inputs of this process."""
    ov = override_files()
    from . import gaia_release as _gr
    out = {**_gr.run_config_record(), 'gaia_model': current().spec, 'gaia_csv_override': ov, 'gaia_csv_override_md5': files_md5(ov) if ov else None,
           'gaia_reference_domain': ('v3_domain (11-11: 5p/6p astrometry outside the calibration domain not used)'
                                     if ov and model_copy() is not None else None)}
    pp = package_provenance()
    if pp is not None:                     # 11-20: only when a model package is in use (old-model run_configs unchanged)
        out['gaia_package'] = pp
    m = current()
    if m.release == 'dr4':                 # 12-09: the DR4 correction mode, unmistakably
        out['gaia_correction_mode'] = m.correction_mode
        out.update(gaia_data_record())     # 12-16: server (ESA / TAP) or local (--gaia_data_path) for every Gaia input
        if m.is_d4k:
            from . import gaia_d4k as _d4k
            pk = _d4k.load()
            out['gaia_d4k'] = pk.provenance()
            out['gaia_d4k_domain_policy'] = _d4k.domain_policy()
            out['gaia_d4k_copies'] = _d4k.counts_of([p for p in (ov or []) if _d4k.is_copy(p)])
            out['gaia_field_modes_required'] = field_modes_status()
    if pp is not None or (ov and model_copy() is not None):
        out['gaia_field_modes_required'] = field_modes_status()     # 11-30 (user): field modes are a requirement
    return out


def package_provenance() -> "dict | None":
    """11-20: the Gaia model package of this process (model_id, manifest / module sha256, frame id, kpos choice), or None."""
    from . import gaia_package as GP
    if not GP.active():
        return None
    pkg = GP.load()
    return pkg.provenance(kpos=GP.current_kpos(pkg))


def package_key() -> "str | None":
    """11-20: cache-key string of the package in use (indv cache, handoff C4), or None."""
    from . import gaia_package as GP
    if not GP.active():
        return None
    pkg = GP.load()
    return pkg.key(GP.current_kpos(pkg))


def resolve_inherited_package(upstream_cfg: "dict | None", stage: str, upstream: str):
    """11-20: a downstream stage uses the upstream alignment's model package: the recorded package (manifest sha256 must match;
    strict load + self-test again) and position-table choice.  A package set here but not upstream (or the reverse) is a hard
    error: a Gaia-model change needs its own alignment."""
    import os
    from . import gaia_package as GP
    rec = (upstream_cfg or {}).get('gaia_package') if upstream_cfg is not None else None
    if upstream_cfg is None:
        return None
    if rec is None:
        if GP.active():
            raise SystemExit(f"{stage}: Gaia model package {os.environ.get(GP.ENV_PACKAGE)} set, but the {upstream} alignment used none")
        return None
    pkg = GP.set_package(os.environ.get(GP.ENV_PACKAGE) or rec['package_dir'])
    if pkg.manifest_sha256 != rec.get('manifest_sha256') or pkg.module_sha256 != rec.get('module_sha256'):
        raise SystemExit(f"{stage}: Gaia model package {pkg.path} ({pkg.manifest_sha256}) is not the {upstream} alignment's "
                         f"{rec.get('package_dir')} ({rec.get('manifest_sha256')})")
    kp = rec.get('kpos') or {}
    val = os.environ.get(GP.ENV_KPOS) or ('none' if kp.get('choice') == 'none' else kp.get('file'))
    c = GP.set_kpos(pkg, val)
    if c['key'] != kp.get('key'):
        raise SystemExit(f"{stage}: Gaia position table {c['key']} differs from the {upstream} alignment's {kp.get('key')}")
    print(f"  {stage}: Gaia model package {pkg.model_id} (manifest {pkg.manifest_sha256[:12]}), kpos {c['key']}")
    return pkg


def resolve_inherited_files(cli_files, upstream_cfg: "dict | None", stage: str, upstream: str) -> "list | None":
    """Gaia file override for a downstream stage: the upstream alignment's recorded override (md5 must still match), or
    the CLI value, which must then equal the upstream one.  No override anywhere = the canonical files (unchanged)."""
    from . import gaia_release as _gr
    _gr.adopt_upstream(upstream_cfg, stage, upstream)     # 12-02 (user): the upstream alignment's Gaia release, first
    rec = (upstream_cfg or {}).get('gaia_csv_override') or None
    rec_md5 = (upstream_cfg or {}).get('gaia_csv_override_md5')
    if cli_files:
        from pathlib import Path
        cli = [str(Path(p).resolve()) for p in cli_files]
        if rec is not None and cli != list(rec):
            raise SystemExit(f"{stage}: --gaia_csv_override {cli} differs from the {upstream} alignment's {rec}")
        files = cli
    else:
        files = list(rec) if rec else None
    if files and rec_md5 is not None and files_md5(files) != rec_md5:
        raise SystemExit(f"{stage}: Gaia override file(s) changed since the {upstream} alignment (md5): {files}")
    out = set_override_files(files)
    if out:
        print(f"  {stage}: Gaia CSV override {out}")
    return out


def check_zp_consistency():
    """zp=l21 requires the Gaia table(s) in use to be L21-corrected copies; zp=tpb (DR4) requires DR4 tentative_parallax_bias
    copies; zp=none forbids both (no zero-point applied twice, from the wrong release, or silently missing)."""
    from .gaia_zp import is_corrected, zp_of
    m = current(); ov = override_files() or []
    if m.release == 'dr4':
        from . import gaia_release as _gr
        bad = [p for p in ov if zp_of(p) != m.zp]
        if not ov or bad:
            raise SystemExit(f"Gaia model zp={m.zp} (DR4) but the Gaia table(s) in use are not DR4 {m.zp} copies: "
                             f"{bad or 'no override set'}")
        for p in ov:
            _gr.check_stamp(p, 'Gaia table in use', 'dr4')
        if m.is_d4k:                       # 12-09: each copy built with the loaded package, policy, inputs and current cone
            from . import gaia_d4k as _d4k
            for p in ov:
                _d4k.check_copy(p)
        if model_copy() is not None:
            raise SystemExit(f"Gaia DR4: model copy {model_copy()} in use; v3 / package model copies are DR3 models")
        return
    if any(zp_of(p) == 'tpb' for p in ov):
        raise SystemExit(f"Gaia DR3 model {m.spec} but the override file(s) carry the DR4 tentative_parallax_bias correction: {ov}")
    if m.zp == 'l21':
        bad = [p for p in ov if not is_corrected(p)]
        if not ov or bad:
            raise SystemExit(f"Gaia model zp=l21 but the Gaia table(s) in use are not L21-corrected copies: {bad or 'no override set'}")
    else:
        bad = [p for p in ov if is_corrected(p)]
        if bad:
            raise SystemExit(f"Gaia model zp=none but the override file(s) carry an L21-corrected parallax: {bad}")
    check_model_copies()


ENV_ACK_DOMAIN = 'BP3M_ACK_LEGACY_REFERENCE_DOMAIN'


def check_reference_domain_record(upstream_cfg, stage: str, upstream: str):
    """11-28 (audit A9): this stage applies the reference-domain cut (a model copy is in use) but the upstream run_config
    predates the 'gaia_reference_domain' record: that alignment may have run WITHOUT the cut (committed gaia-model code
    skipped it -- the Leo I 41 uas/yr item), so the two stages would see different Gaia reference stars.  Hard error unless
    acknowledged explicitly (--ack_legacy_reference_domain -> BP3M_ACK_LEGACY_REFERENCE_DOMAIN=1)."""
    if upstream_cfg is None or model_copy() is None or 'gaia_reference_domain' in upstream_cfg:
        return
    if os.environ.get(ENV_ACK_DOMAIN) == '1':
        print(f"  WARNING: {stage}: the {upstream} run_config.json predates the gaia_reference_domain record; this stage "
              f"applies the reference-domain cut ({ENV_ACK_DOMAIN}=1 acknowledges the possible mismatch)")
        return
    raise SystemExit(f"{stage}: this stage applies the Gaia reference-domain cut ({model_copy()}) but the {upstream} "
                     f"run_config.json predates its record (gaia_reference_domain): the alignment may have run without the "
                     f"cut.  Re-align, or acknowledge with --ack_legacy_reference_domain ({ENV_ACK_DOMAIN}=1).")


ENV_NO_MODES = 'BP3M_NO_GAIA_FIELD_MODES'


def has_field_term() -> bool:
    """11-30 (user: Gaia field modes are a requirement): True when the Gaia model in use has a spatially correlated field term
    that its per-star covariance EXCLUDES, so it can only enter through field modes: a model package whose manifest lists
    kernel.mid / kernel.large (v3j2cand: 'cov ... excludes the mid / large field GP'), or a v3 model copy (V3_CALIBRATION).
    Legacy models (no model copy, Fabricius factors + VB21 diagonal floor) have none."""
    from . import gaia_package as GP
    if current().is_d4k:                   # 12-09: d4k field_cov (large kernel + curl PM field) is outside its per-source cov
        from . import gaia_d4k as _d4k
        terms = _d4k.load().manifest.get('terms') or []
        return any(str(t) in ('large', 'large2.curl_matern32') for t in terms)
    if GP.active():
        terms = GP.load().manifest.get('terms') or []
        return any(str(t).startswith(('kernel.mid', 'kernel.large')) for t in terms)
    mc = model_copy()
    return mc is not None and any(mc == k or mc.startswith(k + '_') for k in V3_CALIBRATION)


def field_modes_status() -> str:
    """'met' | 'opted out (...)' | 'MISSING' | 'n/a (...)' for the current process (recorded in run_config)."""
    if not has_field_term():
        return 'n/a (the Gaia model has no correlated field term outside its per-star covariance)'
    if current().modes != 'none':
        return 'met'
    if os.environ.get(ENV_NO_MODES) == '1':
        return f'opted out (--no_gaia_field_modes / {ENV_NO_MODES}=1)'
    return 'MISSING'


def require_field_modes(stage: str) -> str:
    """11-30 (user): a Gaia model with a correlated field term must run WITH its field modes (shared z, marginalised), else the
    population / frame uncertainties omit the mid / large-scale Gaia systematic (the 12-UFD Gaia+Euclid runs of 11-24..11-30 did).
    Hard error unless explicitly opted out (--no_gaia_field_modes -> BP3M_NO_GAIA_FIELD_MODES=1: tests / reproducing old runs only)."""
    s = field_modes_status()
    if s == 'MISSING':
        raise SystemExit(f"{stage}: the Gaia model in use ({model_copy() or 'package'}; spec {current().spec}) has a correlated "
                         f"field term (kernel mid / large) that its per-star covariance excludes, but no field modes are set.  "
                         f"Gaia field modes are required (user 11-30): align with --gaia_field_modes (later stages inherit "
                         f"them), or opt out explicitly with --no_gaia_field_modes ({ENV_NO_MODES}=1; tests only, recorded).")
    if s.startswith('opted out'):
        print(f"  WARNING: {stage}: Gaia field modes OFF ({s}): the mid / large-scale Gaia systematic is NOT in the "
              f"uncertainties of this run (not for science)")
    return s


def resolve_inherited_d4k(m: GaiaModel, upstream_cfg, stage: str, upstream: str):
    """12-09: a downstream stage of a d4k alignment uses the SAME d4k package (manifest + module sha256; strict load + self-test again)
    and domain policy as recorded upstream.  A d4k model without an upstream record (and no package set) is a hard error."""
    from . import gaia_d4k as _d4k
    if not m.is_d4k:
        if upstream_cfg is not None and upstream_cfg.get('gaia_d4k') is not None:
            raise SystemExit(f"{stage}: the {upstream} alignment used d4k; this stage's model is {m.spec}")
        return None
    rec = (upstream_cfg or {}).get('gaia_d4k')
    if upstream_cfg is not None and rec is None:
        raise SystemExit(f"{stage}: Gaia model d4k but the {upstream} run_config records no gaia_d4k package")
    pkg = _d4k.set_package(os.environ.get(_d4k.ENV_PACKAGE) or (rec or {}).get('package_dir'))
    if rec is not None:
        if pkg.manifest_sha256 != rec.get('manifest_sha256') or pkg.module_sha256 != rec.get('module_sha256'):
            raise SystemExit(f"{stage}: d4k package {pkg.path} ({pkg.manifest_sha256[:12]}) is not the {upstream} alignment's "
                             f"{rec.get('package_dir')} ({str(rec.get('manifest_sha256'))[:12]})")
        pol = upstream_cfg.get('gaia_d4k_domain_policy') or rec.get('domain_policy')
        env = os.environ.get(_d4k.ENV_DOMAIN)
        if env and env != pol:
            raise SystemExit(f"{stage}: {_d4k.ENV_DOMAIN}={env} differs from the {upstream} alignment's d4k domain policy {pol}")
        _d4k.set_domain_policy(pol)
    print(f"  {stage}: Gaia DR4 model d4k {pkg.version} (manifest {pkg.manifest_sha256[:12]}), domain policy {_d4k.domain_policy()}")
    return pkg


def resolve_inherited(cli_spec, upstream_cfg: "dict | None", stage: str, upstream: str) -> GaiaModel:
    """The model for a downstream stage (v2, pop-fits): the CLI value if given, else the one recorded in the upstream
    run_config.json.  A CLI value that differs from a recorded upstream model is a hard error (a Gaia-model change is an
    alignment input: re-align from indv instead).  An upstream run_config without the key predates the recording
    (2026-10-28) and used the default unless run with --gaia_uwu_mag, which was not recorded either -> default + a warning.
    Sets the process-wide model (call before any worker pool exists) and returns it."""
    from . import gaia_release as _gr
    _gr.adopt_upstream(upstream_cfg, stage, upstream)     # 12-02 (user): the release before the model (a DR4 model needs DR4)
    rec = (upstream_cfg or {}).get('gaia_model')
    up = parse_recorded(rec) if upstream_cfg is not None else None
    if cli_spec is not None:
        m = GaiaModel.parse(cli_spec)
        if up is not None and m != up:
            raise SystemExit(f"{stage}: --gaia_model {m.spec!r} differs from the {upstream} alignment's {up.spec!r}; "
                             f"a Gaia-model change needs its own alignment (indv -> v1 -> v2)")
    elif up is not None:
        m = up
        if not rec:
            print(f"  {stage}: {upstream} run_config.json records no gaia_model (pre-2026-10-28 run) -> the legacy model "
                  f"{m.spec} it was run with (a --gaia_uwu_mag upstream run would not have been recorded)")
    else:
        m = current()                       # no upstream alignment at all
    set_current(m)
    resolve_inherited_d4k(m, upstream_cfg, stage, upstream)       # 12-09: the upstream alignment's d4k package + domain policy
    resolve_inherited_package(upstream_cfg, stage, upstream)     # 11-20: the upstream alignment's model package (or none)
    check_zp_consistency()                  # call resolve_inherited_files BEFORE this (override files must be set)
    check_reference_domain_record(upstream_cfg, stage, upstream)
    require_field_modes(stage)              # 11-30 (user): field modes are a requirement for models with a field term
    if not m.is_default:
        print(f"  {stage}: Gaia model {m.spec}")
    return m


def _type_multiplier_sq(is_6p, is_5p):
    """(n,) squared scalar sigma multipliers by solution type; anything neither 6p nor 5p gets mult_2p**2 (= 1)."""
    m6, m5, m2 = (GAIA_SYS_DICT[k] ** 2 for k in ('mult_6p', 'mult_5p', 'mult_2p'))
    is_6p = np.asarray(is_6p, bool); is_5p = np.asarray(is_5p, bool)
    return np.where(is_6p, m6, np.where(is_5p, m5, m2))


def d4k_status_of(df):
    """The d4k_status column of a Gaia table (d4k copies carry it), or None."""
    return df['d4k_status'].to_numpy(object) if df is not None and 'd4k_status' in getattr(df, 'columns', ()) else None


def _check_d4k_status(m, d4k_status, n, what):
    """12-09: under d4k every DR4 covariance must come from a d4k copy (the caller passes its d4k_status column); under the interim
    model a d4k copy is refused (x1.165 on top of d4k double counts)."""
    if m.is_d4k:
        if d4k_status is None:
            raise SystemExit(f"Gaia DR4 model d4k ({what}): the Gaia table is not a d4k copy (no d4k_status column) -- its errors "
                             f"would be the raw catalogue's.  Read the d4k copies (bp3m.gaia_d4k.build_copy) here (no fallback)")
        if len(d4k_status) != n:
            raise SystemExit(f"Gaia DR4 model d4k ({what}): d4k_status has {len(d4k_status)} rows for {n} covariances")
    elif d4k_status is not None and any(str(v) == 'd4k' for v in d4k_status):
        raise SystemExit(f"Gaia DR4 model {m.spec} ({what}): the table is a d4k copy; x{m.inflate_factor} on top of d4k double counts "
                         f"(refused)")


def inflate(C, is_6p, is_5p, gmag=None, idx=CANONICAL, model=None, d4k_status=None):
    """Apply the model's multipliers and floor to published Gaia covariances C (n, k, k), IN PLACE; returns C.

    idx  : positions of (ra*, dec, pmra, pmdec, parallax) along C's axes; None for a parameter C does not carry
           (e.g. (None, None, 0, 1, 2) for a PM / parallax 3x3 block).
    gmag : (n,) Gaia G, needed only for cov=fab_mag.
    """
    m = current() if model is None else GaiaModel.parse(model)
    C = np.asarray(C)
    if m.release == 'dr4':
        _check_d4k_status(m, d4k_status, len(C), 'inflate')
        if m.is_d4k:                # 12-09: the d4k copy's *_error / *_corr ARE the model covariance (cov=as_given): nothing added
            return C
        C *= m.inflate_factor ** 2  # 12-02 interim: every published (co)variance x inflate^2, no floor, nothing else
        return C
    if m.cov == 'fab_scalar':
        C *= _type_multiplier_sq(is_6p, is_5p)[:, None, None]
    elif m.cov == 'fab_mag':
        if gmag is None:
            raise ValueError("gaia model cov=fab_mag needs gmag")
        from .astro_utils import gaia_cov_scale_vector
        f5 = gaia_cov_scale_vector(np.asarray(gmag, float), np.asarray(is_6p, bool), np.asarray(is_5p, bool))
        F = np.ones(C.shape[:2])
        for j, a in enumerate(idx):
            if a is not None:
                F[:, a] = f5[:, j]
        C *= F[:, :, None] * F[:, None, :]
    if m.floor == 'diag':
        pm2, plx2 = GAIA_SYS_DICT['pm_sys_err'] ** 2, GAIA_SYS_DICT['parallax_sys_err'] ** 2
        for j, add in ((2, pm2), (3, pm2), (4, plx2)):
            a = idx[j]
            if a is not None:
                C[:, a, a] += add
    return C


def inflate_pm_sigma(sig_pmra, sig_pmdec, is_6p, has_pm, gmag=None, model=None, d4k_status=None):
    """Per-star inflated PM sigmas sqrt(mult^2 sigma^2 + floor^2) for diagnostics that only use the PM diagonal
    (cross-match pulls).  Rows without a PM keep their raw sigma."""
    m = current() if model is None else GaiaModel.parse(model)
    sig_pmra = np.asarray(sig_pmra, float); sig_pmdec = np.asarray(sig_pmdec, float)
    has_pm = np.asarray(has_pm, bool); is_6p = np.asarray(is_6p, bool)
    if m.release == 'dr4':
        _check_d4k_status(m, d4k_status, len(sig_pmra), 'inflate_pm_sigma')
        f = 1.0 if m.is_d4k else m.inflate_factor
        return np.where(has_pm, f * sig_pmra, sig_pmra), np.where(has_pm, f * sig_pmdec, sig_pmdec)
    if m.cov == 'fab_scalar':
        mult = np.where(is_6p, GAIA_SYS_DICT['mult_6p'], np.where(has_pm, GAIA_SYS_DICT['mult_5p'], GAIA_SYS_DICT['mult_2p']))
    elif m.cov == 'fab_mag':
        from .astro_utils import gaia_uwu_pm
        mult = gaia_uwu_pm(np.asarray(gmag, float), is_6p, has_pm & ~is_6p)
    else:
        mult = np.ones_like(sig_pmra)
    fl2 = GAIA_SYS_DICT['pm_sys_err'] ** 2 if m.floor == 'diag' else 0.0
    return (np.where(has_pm, np.sqrt(mult ** 2 * sig_pmra ** 2 + fl2), sig_pmra),
            np.where(has_pm, np.sqrt(mult ** 2 * sig_pmdec ** 2 + fl2), sig_pmdec))


def modes_reduce_on() -> bool:
    """12-22: per-fit reduction of the Gaia field modes (default on; BP3M_MODES_REDUCE=0 = every mode of the field file)."""
    v = os.environ.get('BP3M_MODES_REDUCE', '1')
    if v not in ('0', '1'):
        raise SystemExit(f"BP3M_MODES_REDUCE={v!r}: 0 or 1 expected")
    return v == '1'


def npz_member_memmap(path, name):
    """Read-only memory map of a float64, uncompressed .npy member of an .npz; None if it cannot be mapped (caller loads it)."""
    import struct
    import zipfile
    with zipfile.ZipFile(path) as zf:
        zi = zf.getinfo(name + '.npy')
    if zi.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, 'rb') as f:
        f.seek(zi.header_offset); h = f.read(30)
        if h[:4] != b'PK\x03\x04':
            return None
        n, e = struct.unpack('<HH', h[26:30]); f.seek(zi.header_offset + 30 + n + e)
        v = np.lib.format.read_magic(f)
        rd = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(v)
        if rd is None:
            return None
        shape, fortran, dtype = rd(f); off = f.tell()
    if fortran or dtype != np.dtype('<f8'):
        return None
    return np.memmap(path, dtype=dtype, mode='r', offset=off, shape=shape)


MODES_REDUCE_RTOL = 1e-9       # singular values of the fit's loadings below RTOL x the largest are numerically zero


def reduce_loadings(W, rtol=MODES_REDUCE_RTOL):
    """12-22: the combinations of the K shared modes that the sources of ONE fit can see.

    W (n, 3, K) loadings of the fit's sources.  With the SVD of the stacked loadings, W = U S V^T, z' = V^T z has the prior
    N(0, I_r) and W z = (W V) z', so a fit with W V (n, 3, r) is the same model; the K - r combinations orthogonal to V have
    no loading on any source of the fit and keep their N(0, I) prior.  Returns (W V, V (K, r)), or (W, None) if nothing is gained.
    The rank follows the sources given: one image keeps ~100-200, a joint fit what its combined footprints need."""
    n, _, K = W.shape
    rows = np.flatnonzero(np.any(W != 0, axis=(1, 2)))
    if K == 0 or len(rows) == 0:
        return W, None
    R = np.zeros((0, K)); step = max(1, (2 * K) // 3)
    for a in range(0, len(rows), step):                      # QR in row blocks: memory ~3K x K, singular values kept to rounding
        A = np.concatenate([R, W[rows[a:a + step]].reshape(-1, K)])
        R = np.linalg.qr(A, mode='r') if len(A) > K else A
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    r = max(int((s > rtol * s[0]).sum()), 1)
    if r >= K:
        return W, None
    V = Vt[:r].T.copy(); out = np.zeros((n, 3, r)); out[rows] = W[rows] @ V
    return out, V


def expand_modes(V, z, C, C_cross=None):
    """Posterior of the reduced modes (z, C, cross block C_cross = cov(r, z')) -> all K modes of the file."""
    zf = V @ z
    Cf = V @ (C - np.eye(V.shape[1])) @ V.T; Cf = 0.5 * (Cf + Cf.T); Cf[np.diag_indices_from(Cf)] += 1.0
    return zf, Cf, (None if C_cross is None else C_cross @ V.T)


class FieldModes:
    """Gaia field modes (handoff 3.2): per Gaia source a mean shift M (3: pmra, pmdec mas/yr, parallax mas), loadings
    W (3 x K) of K shared N(0, 1) coefficients z, and an independent remainder R (3 x 3):
        v_meas,i = v_true,i + M_i + W_i z + e_i,   e_i ~ N(0, C_star,i + R_i).
    Positions carry no field term.  `align(ids, has_pm)` returns the arrays in the order of a Gaia table; every source with
    a Gaia PM must be in the file (hard error otherwise); sources without one (2p, synthetic HST-only / DELVE rows) get 0."""

    def __init__(self, path):
        from pathlib import Path
        self.path = str(Path(path).resolve())
        z = np.load(self.path, allow_pickle=False)
        self.source_id = z['source_id'].astype(np.int64)
        # 12-22 (BP3M_MODES_REDUCE, default on): W memory-mapped -- align() reads only the rows of the sources in the fit
        # (the whole array is n_field x 3 x K doubles, 6.9 GB for smc, and used to be loaded by every worker)
        _wm = npz_member_memmap(self.path, 'W') if modes_reduce_on() else None
        self.M = np.asarray(z['M'], float); self.W = np.asarray(z['W'], float) if _wm is None else _wm; self.R = np.asarray(z['R'], float)
        self.has_popfit_mu = 'popfit_mu_mean' in z.files      # (mu, z) cross-covariance in the file's own mode basis
        n = len(self.source_id)
        if self.M.shape != (n, 3) or self.W.ndim != 3 or self.W.shape[:2] != (n, 3) or self.R.shape != (n, 3, 3):
            raise ValueError(f"{self.path}: bad shapes M {self.M.shape} W {self.W.shape} R {self.R.shape} for {n} sources")
        if len(np.unique(self.source_id)) != n:
            raise ValueError(f"{self.path}: duplicate source_id")
        self.K = self.W.shape[2]
        self.qso_excluded = (z['qso_excluded'].astype(np.int64) if 'qso_excluded' in z.files else np.zeros(0, np.int64))
        self.meta = {k: str(z[k]) for k in ('model', 'calibration', 'sha256_calibration', 'created') if k in z.files}
        self.md5 = files_md5([self.path])

    def align(self, ids, has_pm):
        ids = np.asarray(ids, np.int64); has_pm = np.asarray(has_pm, bool); n = len(ids)
        pos = {int(s): k for k, s in enumerate(self.source_id)}
        idx = np.array([pos.get(int(i), -1) for i in ids], dtype=np.int64)   # 11-11: int even when ids is empty
        miss = has_pm & (idx < 0) & (ids > 0)
        if miss.any():
            raise ValueError(f"{self.path}: {int(miss.sum())} Gaia sources with a PM are not in the mode file "
                             f"(first {ids[miss][:5].tolist()})")
        use = has_pm & (idx >= 0) & (ids > 0)
        M = np.zeros((n, 3)); W = np.zeros((n, 3, self.K)); R = np.zeros((n, 3, 3))
        M[use] = self.M[idx[use]]; W[use] = self.W[idx[use]]; R[use] = self.R[idx[use]]
        return M, W, R

    def check_anchors(self, anchor_ids):
        """Every QSO BP3M anchors to must be absent from the mode conditioning set (no double counting)."""
        a = set(int(i) for i in anchor_ids)
        bad = a - set(int(i) for i in self.qso_excluded)
        # vb21 / d4k (12-09): unconditioned kernels (no QSO conditioning set), so an anchor cannot count twice
        if bad and self.meta.get('model') not in ('vb21', 'd4k'):
            raise SystemExit(f"{self.path}: {len(bad)} BP3M QSO anchors are not in qso_excluded (they would count twice), "
                             f"e.g. {sorted(bad)[:5]}")


_MODES_CACHE = {}


def field_modes(model=None) -> "FieldModes | None":
    m = current() if model is None else GaiaModel.parse(model)
    if m.modes == 'none':
        return None
    if m.modes not in _MODES_CACHE:
        _MODES_CACHE[m.modes] = FieldModes(m.modes)
    return _MODES_CACHE[m.modes]


# ── Model copies built by the pop_fit side (handoff 3.1 / 3.2a, 2026-10-29) ──────────────────────────────────────────────
# A model copy (Gaia/corrected/<stem>_gaiacorr_<model>.csv) carries a sidecar with 'model', 'corrections' (+
# 'corrections_qso_rows'), 'covariance' when *_error / *_corr already encode the model covariance, the source CSV and its
# sha256, and the calibration file and its sha256.  Its QSO anchors are the sibling Gaia/corrected/*_qso_anchors_<model>.csv
# whose sidecar names the same source CSV.
V3_CALIBRATION = {'v3real2p': ('gaia_dr3_kernel_v3_real2p.json',
                               '30a5aa238a52c8f8e9e30716bc4229dd9c21c1013042b85b13fe233c0dd8b302'),   # production kernel (pop_fit 10-29)
                  'v3real3': ('gaia_dr3_kernel_v3_real3.json',
                              'ed7faf38cb8f3c912025cc695535e035dd98370137ba1f68cdb3c286b2dfaf33'),    # all-source n10 (user 10-31)
                  'v3real4c': ('gaia_dr3_kernel_v3_real4c.json',
                               '88a9e596cdf8c60758b6f0043f4694ad648755b1593de9d7b061b60fb126f522')}   # FINAL DR3 model (11-07 port)


def _sidecar(path) -> dict:
    import json
    from pathlib import Path
    s = Path(str(path) + '.json')
    return json.loads(s.read_text()) if s.exists() else {}


def _sha256(path) -> str:
    import hashlib
    from pathlib import Path
    h = hashlib.sha256()
    with open(Path(path), 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def model_copy() -> "str | None":
    """The model name of the override copies when they are pop_fit model copies (all the same model), else None."""
    ov = override_files() or []
    names = {_sidecar(p).get('model') for p in ov}
    if not ov or names == {None}:
        return None
    if len(names) != 1:
        raise SystemExit(f"Gaia override files mix models / plain copies: {sorted(map(str, names))} ({ov})")
    return names.pop()


def check_model_copies():
    """Hard errors for a model copy used with an inconsistent spec or stale inputs: the copy's covariance is the model's
    (cov must be as_given and the per-star VB21 floor off, else it would be inflated twice); the calibration must be the
    production file (sha256); the copy must have been built from the field's current canonical CSV (sha256)."""
    from pathlib import Path
    from . import gaia_package as GP
    mc = model_copy()
    if GP.active() and mc is None:         # 11-20: a package run never uses a canonical / non-model table (never silently real4c)
        raise SystemExit(f"Gaia model package {GP.load().model_id} set, but the Gaia table(s) in use are not its model copies: "
                         f"{override_files()}")
    if mc is None:
        return
    m = current()
    for p in override_files():
        meta = _sidecar(p)
        if meta.get('covariance') not in (None, 'published') and (m.cov != 'as_given' or m.floor == 'diag'):
            # 'published' (corrvals, arm A'): corrected values with the published errors, inflated by bp3m as usual
            raise SystemExit(f"{Path(p).name}: covariance '{meta['covariance']}' is the model's own; use cov=as_given and "
                             f"floor=none|modes (got {m.spec}) or the Fabricius factors / VB21 floor are applied twice")
        gp = meta.get('gaia_package')
        if GP.active() or gp is not None:  # 11-20: package copies: same package (manifest + module sha256) and position table
            if not GP.active():
                raise SystemExit(f"{Path(p).name}: built with model package {gp.get('model_id')} but no package is set "
                                 f"(--gaia_model_package / {GP.ENV_PACKAGE})")
            pkg = GP.load(); kc = GP.current_kpos(pkg)
            if gp is None or gp.get('manifest_sha256') != pkg.manifest_sha256 or gp.get('module_sha256') != pkg.module_sha256 \
                    or (gp.get('kpos') or {}).get('key') != kc['key']:
                raise SystemExit(f"{Path(p).name}: not built with the loaded package {pkg.model_id} {pkg.manifest_sha256[:12]} / "
                                 f"kpos {kc['key']} (sidecar: {None if gp is None else (gp.get('model_id'), gp.get('manifest_sha256'), (gp.get('kpos') or {}).get('key'))}); rebuild")
            base = None
        else:
            base = next((k for k in V3_CALIBRATION if mc == k or mc.startswith(k + '_')), None)   # v3real2p_mc, _posgm, ...
        if base is not None:
            cal, sha = V3_CALIBRATION[base]
            if meta.get('calibration') != cal or meta.get('sha256_calibration') != sha:
                raise SystemExit(f"{Path(p).name}: calibration {meta.get('calibration')} / {meta.get('sha256_calibration')} "
                                 f"is not the production {cal} / {sha}")
        src = Path(p).resolve().parent.parent / str(meta.get('source_csv', ''))
        if not meta.get('source_csv') or not src.exists():
            raise SystemExit(f"{Path(p).name}: source CSV {meta.get('source_csv')} not found next to Gaia/corrected/")
        if _sha256(src) != meta.get('sha256_source_csv'):
            raise SystemExit(f"{Path(p).name}: built from a different version of {src.name} (sha256); rebuild the copy")


def model_anchor_files() -> "list | None":
    """The QSO anchor files that belong to the model copies in use (one per copy, same model and source CSV), or None when
    the override is not a model copy.  A copy without its anchors file is a hard error (no fallback to canonical anchors)."""
    from pathlib import Path
    mc = model_copy()
    if mc is None:
        return None
    out = []
    for p in override_files():
        meta = _sidecar(p); d = Path(p).resolve().parent
        hits = [a for a in sorted(d.glob(f'*_qso_anchors_{mc}.csv'))
                if _sidecar(a).get('source_csv') == meta.get('source_csv')
                and _sidecar(a).get('sha256_source_csv') == meta.get('sha256_source_csv')]
        if len(hits) != 1:
            raise SystemExit(f"{Path(p).name}: expected one *_qso_anchors_{mc}.csv for {meta.get('source_csv')}, found {hits}")
        out.append(hits[0])
    return out


def check_anchor_files(paths):
    """Explicit anchor files with a model copy must be exactly that copy's anchor files; every file must exist."""
    from pathlib import Path
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else (paths or []))]
    miss = [str(p) for p in paths if not p.exists()]
    if miss:
        raise SystemExit(f"QSO anchor file(s) missing: {miss}")
    want = model_anchor_files()
    if want is not None and sorted(p.resolve() for p in paths) != sorted(p.resolve() for p in want):
        raise SystemExit(f"QSO anchors {[p.name for p in paths]} are not the model copy's own {[p.name for p in want]}")


def anchor_domain_ids() -> "set | None":
    """source_ids inside the calibration domain (column v3_domain of the model copies), or None when the copies have no such
    column.  Anchors outside it have an extrapolated noise model and are not injected (user 2026-10-29)."""
    import pandas as pd
    if model_copy() is None:
        return None
    ids = set()
    for p in override_files():
        cols = pd.read_csv(p, nrows=0).columns
        if 'v3_domain' not in cols:
            return None
        d = pd.read_csv(p, usecols=['source_id', 'v3_domain'], dtype={'source_id': 'int64'})
        ids |= set(d.source_id[d.v3_domain.astype(bool)].astype(int))
    return ids


# 11-11 (user: "Drop them" -- Gaia reference stars outside the kernel's calibration domain, as the QSO anchors since 10-29).
# HST k_pm tests on corrected real4c residuals (LAB 11-11): stars with ipd_frac_multi_peak > 5 % (outside the domain) have PM
# errors under-quoted x1.6-1.9 by the kernel; RUWE > 1.4 / AEN sig > 2 / P_gal > 0.5 rows are also outside its calibration.
# "Drop" = the star keeps its Gaia ROW (id, ra / dec for matching and the initial frame, photometry) but no Gaia ASTROMETRY enters
# any likelihood: PM, parallax, pseudocolour, their errors / correlations and the position errors are blanked, so every
# consumer sees it as a source without a Gaia solution (diffuse prior, like an HST-only star).  Cross-matching (which reads the
# Gaia files itself) is unchanged.
DOMAIN_BLANK_COLS = ('pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'parallax', 'parallax_error', 'pseudocolour',
                     'ra_error', 'dec_error', 'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr',
                     'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr',
                     'pmra_pmdec_corr')


def apply_reference_domain(df, what: str = 'Gaia reference stars'):
    """Blank the Gaia astrometry of 5p / 6p rows outside the calibration domain (column v3_domain of the model copies); adds the
    bool column gaia_astrometry_dropped.  No-op (column all False) when no model copy is in use (canonical tables have no
    kernel domain).  A model copy without v3_domain is a hard error (no fallback).  2p rows are not touched (the kernel's domain
    is defined for 5p / 6p solutions; 2p positions carry BP3M's own block_2p model)."""
    import numpy as np
    import numpy as np
    # 12-03 (user): Gaia DR4 = the pop_fit quality rule q0 (bp3m.gaia_quality): a row that is not q0_ref_ok (failed star rule,
    # 2p_flagged, non-AGIS) keeps its ROW (id, ra / dec for matching, photometry) but no Gaia astrometry enters any likelihood --
    # the same "drop" as the DR3 domain cut, now also for positions-only rows.  No RUWE.
    from . import gaia_release as _gr_rd
    if 'q0_ref_ok' in df.columns or _gr_rd.current().name == 'dr4':
        from .gaia_quality import ref_ok as _q0_ref_ok
        drop = ~_q0_ref_ok(df, what) if len(df) else np.zeros(0, bool)
        # 12-09: d4k -- 6p rows the model may not be used on (corrupt G / not main AGIS, input unavailable in the archive, outside the
        # calibration domain with the default policy) carry no Gaia astrometry either; a d4k run on a non-d4k table is a hard error
        if current().is_d4k:
            if 'd4k_status' not in df.columns:
                raise SystemExit(f"{what}: Gaia DR4 model d4k but the table is not a d4k copy (no d4k_status column)")
            # pandas >= 3 keeps missing values missing under astype(str): map them to 'nan' explicitly (2p_flagged rows)
            _st = np.array([v if isinstance(v, str) else 'nan' for v in df['d4k_status'].to_numpy(object)], dtype=str)
            _d4x = np.char.startswith(_st, 'excluded')
            _sol0 = df['q0_sol'].astype(str).to_numpy() if 'q0_sol' in df.columns else np.full(len(df), '')
            _bad = ~np.isin(_st, ('d4k', '2p', 'nan')) & ~_d4x
            if _bad.any():
                raise SystemExit(f"{what}: unknown d4k_status values {sorted(set(_st[_bad]))[:5]}")
            _miss = (_st == 'nan') & (_sol0 != '2p_flagged')
            if _miss.any():
                raise SystemExit(f"{what}: {int(_miss.sum())} rows without a d4k_status that are not 2p_flagged rows")
            print(f"    Gaia DR4 d4k ({what}): {int((_st == 'd4k').sum())} d4k rows, {int((_d4x & ~drop).sum())} more rows dropped "
                  f"by d4k ({ {k: int(v) for k, v in zip(*np.unique(_st[_d4x], return_counts=True))} })")
            drop = drop | _d4x
        df['gaia_astrometry_dropped'] = drop
        if drop.any():
            cols = [c for c in DOMAIN_BLANK_COLS if c in df.columns]
            df.loc[drop, cols] = np.nan
        _sol = df['q0_sol'].astype(str).to_numpy() if 'q0_sol' in df.columns else np.array([], str)
        print(f"    Gaia DR4 quality q0 ({what}): {int(drop.sum())} of {len(df)} rows not ref_ok "
              f"({int(((_sol == '2p_flagged') & drop).sum()) if len(_sol) else 0} 2p_flagged) -> Gaia astrometry not used (row kept for matching)")
        return df
    if model_copy() is None:
        df['gaia_astrometry_dropped'] = False
        return df
    if 'v3_domain' not in df.columns:
        raise SystemExit(f"{what}: Gaia model copy {model_copy()} in use but the table has no v3_domain column "
                         f"(rebuild the corrected copies)")
    v = df['v3_domain']
    if v.dtype != bool:
        s = v.astype(str).str.strip().str.lower()
        bad = ~s.isin(['true', 'false'])
        if bad.any():
            raise SystemExit(f"{what}: {int(bad.sum())} rows with a non-boolean v3_domain value (first {list(v[bad][:3])})")
        v = s.eq('true')
    full = np.ones(len(df), bool)
    for c in ('pmra', 'pmdec', 'parallax'):
        full &= np.isfinite(df[c].to_numpy(float)) if c in df.columns else False
    drop = full & ~v.to_numpy(bool)
    df['gaia_astrometry_dropped'] = drop
    if drop.any():
        cols = [c for c in DOMAIN_BLANK_COLS if c in df.columns]
        df.loc[drop, cols] = np.nan
    print(f"    reference domain ({what}): {int(drop.sum())} of {int(full.sum())} 5p/6p rows outside the {model_copy()} "
          f"calibration domain -> Gaia astrometry not used (row kept for matching)")
    return df


def apply_anchor_domain(df, what: str):
    """Keep the anchors inside the calibration domain (see anchor_domain_ids); print the cut."""
    dom = anchor_domain_ids()
    if dom is None:
        return df
    keep = df['source_id'].astype('int64').isin(dom)
    print(f"    v3_domain cut ({what}): {int(keep.sum())} of {len(df)} anchors inside the calibration domain")
    return df[keep]


def write_anchors_used(out_dir, ids, stage: str, anchor_paths=None):
    """Record the QSO source_ids injected as anchors (handoff C5: the field-mode conditioning must exclude every one), and
    check them against the field-mode file when modes are on."""
    import pandas as pd
    from pathlib import Path
    ids = [int(i) for i in ids]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    src = ';'.join(str(Path(p).name) for p in (anchor_paths or []))
    pd.DataFrame({'source_id': pd.Series(ids, dtype='int64'), 'stage': stage, 'anchors_file': src}).to_csv(
        Path(out_dir) / 'qso_anchors_used.csv', index=False)
    fm = field_modes()
    if fm is not None:
        fm.check_anchors(ids)
