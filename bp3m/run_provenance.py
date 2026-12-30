"""Settings provenance of a BP3M stage (11-28 settings-propagation audit, Phase 1, fix 3: A14, A15, E1, E3, E4, F3, F12, F13).

The rule (user 11-28): a result-affecting setting is recorded at the stage that sets it and inherited downstream; a downstream
value that DIFFERS from the record is a hard error.  Old run_configs without the key keep today's behaviour with a WARNING.

This module covers the two kinds of setting that had no record before:

* BP3M_* environment variables.  env_record() (written as run_config 'bp3m_env') lists EVERY BP3M_* variable in effect,
  split into
    result_affecting : change the ALIGNMENT result (ALIGN_ENV).  Any stage that reuses an alignment (v2, cross-match, pop
                       fit, standalone CTE / rotation) must run with the same values: check_env() hard-errors on a
                       difference (a variable set on one side only is a difference).  Many are read at import time, so the
                       downstream stage cannot "inherit" them by setting the environment: it must be started with them.
    managed          : have their own recorded key and resolver (Gaia model / files / package, HST noise / prior / sibling,
                       telescopes, Gaia-only stars): recorded here for provenance, compared by their own resolver.
    stage            : result-affecting only in the stage that reads them (pop-fit membership switches, the LVD directory):
                       recorded in that stage's run_config, never compared with the alignment's.
    other            : known not to change results (memory / speed switches, caches, log paths), recorded only.
    unknown          : BP3M_* names this module does not know: recorded, and a difference downstream is a WARNING (add the
                       name to one of the lists).
* Model files.  model_files() (run_config 'model_file_sha256': {role: {path: sha256}}) hashes the HST noise model, the HST
  prior model, every file of the learned GDC correction (basis / MLP / normalization / gauge reference), the Euclid store
  sidecars / calibration and the QSO anchor files.  check_files() hard-errors when a recorded file changed or vanished.
"""
from __future__ import annotations

import glob
import hashlib
import os
from pathlib import Path

ALIGN_ENV = frozenset((
    'BP3M_EUCLID_ALLQUADS', 'BP3M_EUCLID_ALLUNITS', 'BP3M_EUCLID_ANCHOR', 'BP3M_EUCLID_ANCHOR_LABEL',
    'BP3M_EUCLID_ANCHOR_PMTOL', 'BP3M_EUCLID_ANCHOR_RESCUE', 'BP3M_EUCLID_CLASSMATCH', 'BP3M_EUCLID_EXPFRAME',
    'BP3M_EUCLID_EXTRA_DIR', 'BP3M_EUCLID_FLOOR_MAS', 'BP3M_EUCLID_GAIA2P', 'BP3M_EUCLID_GAIA_LIST',
    'BP3M_EUCLID_GROUP_SIGMA', 'BP3M_EUCLID_MAGGATE', 'BP3M_EUCLID_MAGGATE_HSTCOLOUR', 'BP3M_EUCLID_ONLY',
    'BP3M_EUCLID_QUAD_LIST', 'BP3M_EUCLID_SATFRAG', 'BP3M_EUCLID_TEST3', 'BP3M_EUCLID_TEST3_CLASSES',
    'BP3M_EUCLID_TEST3_PT', 'BP3M_EUCLID_V2', 'BP3M_EV2_GATE_PMAX', 'BP3M_EV2_NO_PREFILTER', 'BP3M_EV2_RECOVERED_META',
    'BP3M_EV2_SEED_MAXERR_AS', 'BP3M_EV2_SEED_NDET2', 'BP3M_EV2_SEED_TRUTH', 'BP3M_GAIA_MAGGATE', 'BP3M_GAIA_POSGATE',
    'BP3M_GAIA_POSGATE_LABEL', 'BP3M_GAIA_POSGATE_N', 'BP3M_LEGACY_GROUND_PRIOR',
    'BP3M_EUCLID_PROVISIONAL_CAL',  # 12-03: explicit opt-in to a provisional Euclid calibration on Gaia DR4 (euclid_store)
    'BP3M_EUCLID_CORRNOISE', 'BP3M_EUCLID_MODES', 'BP3M_EUCLID_ALLOW_LEGACY_FP',  # 12-05: correlated-noise factor / mode latents (data_loader_ground)
))
MANAGED_ENV = frozenset((
    'BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES', 'BP3M_GAIA_PACKAGE', 'BP3M_GAIA_KPOS', 'BP3M_HST_NOISE_MODEL',
    'BP3M_HST_NOISE_UNCOVERED_FLOOR', 'BP3M_HST_PRIOR_MODEL', 'BP3M_HST_SIBLING_PRIOR', 'BP3M_TELESCOPES',
    'BP3M_GAIA_ONLY_STARS', 'BP3M_GAIA_ONLY_CENTRE', 'BP3M_GAIA_ONLY_RADIUS_DEG', 'BP3M_GAIA_ONLY_VETO_MISSING',
    'BP3M_ACK_LEGACY_REFERENCE_DOMAIN',
    'GAIA_DR4_ROOT',                # 12-02: local Gaia DR4 Parquet copy instead of TAP (bp3m_run --gaia_dr4_local)
    'BP3M_GAIA_RELEASE',            # 12-02: recorded as run_config gaia_release; downstream stages adopt it (gaia_release.adopt_upstream)
    'BP3M_NO_GAIA_FIELD_MODES',     # 11-30: explicit opt-out of the required Gaia field modes (gaia_model.require_field_modes)
    # 11-29 (decision 9): the cross-match file selection (bp3m.match_files; recorded as run_config 'match_files')
    'BP3M_XMATCH_PARAMS', 'BP3M_XMATCH_PARAMS_FIELD', 'BP3M_MATCH_RECORD', 'BP3M_LEGACY_MATCH_FILES',
    'BP3M_XMATCH_PARAMS_BY_TEL',    # 12-27: the same selection per image telescope (recorded as match_files params_by_telescope)
))
STAGE_ENV = frozenset((
    'BP3M_MEMBER_COND_PLX', 'BP3M_MEMBER_MAX_RELL_RH', 'BP3M_MEMBER_RELL_KEY', 'BP3M_MEMBER_RELL_SHAPE',
    'BP3M_POPFIT_NO_MEMBER_FALLBACK', 'BP3M_LVD_DIR',
))
OTHER_ENV = frozenset((
    'BP3M_HOME', 'BP3M_KALL_CHUNK_GB', 'BP3M_MEMOPT', 'BP3M_MEMOPT_CHOL', 'BP3M_MEMOPT_LU', 'BP3M_POST_PERSTAR',
    'BP3M_SCHUR_PAIR_MAJOR', 'BP3M_REQUIRE_CACHED', 'BP3M_GAIA_SYNC', 'BP3M_GAIA_SYNC_TIMEOUT', 'BP3M_XMATCH_RETRY_FAILED',
    'BP3M_POPFIT_OUT_TAG', 'BP3M_PERSPECTIVE_CHECK', 'BP3M_EUCLID_SATFRAG_LOG', 'BP3M_EV2_FARLINK_DIAG',
    'BP3M_GAIAHUB_ROOT', 'BP3M_GAIA_KPOS_NONE_TEST',
    'BP3M_INDV_ALLOWED',            # 12-29: file of the images a run may fit one by one (a lock; changes no result)
    'BP3M_READMIT_DOMAIN',          # 11-28 (E2): the re-admitted-row domain cut is unconditional; the switch is a no-op now
))
# 12-24 (Kevin, items 1 and 2 of the audit list): solver switches with a DEFAULT that matters.  The defaults live here, in
# one place, and every run_config records the EFFECTIVE value (env_record()['effective']), so a result can always be traced
# to the rule that made it.  An explicit environment value always wins; SWITCH_LEGACY restores the behaviour before 12-24.
#   BP3M_ADMIT_RETRIAL          1: a star with no admitted detection is judged on a trial solution (audit LV-1)
#   BP3M_ADMIT_RETRIAL_IMGCOV   follows BP3M_ADMIT_RETRIAL unless set: image term X C_r X^T in that trial
#   BP3M_ASTROM_IMGCOV          noalign: astrometry-only detections of an image with no alignment detection carry the
#                               image's own uncertainty (audit POP-05; v1 / v2)
#   BP3M_POP_ASTROM_IMGCOV      noalign: the same in the population / rotation / CTE fits
#   BP3M_GAIA_TEST_STAT         sum ('sub' is NOT a rejection rule: it failed the image-stability mark, audit review 22)
SWITCH_DEFAULTS = {'BP3M_ADMIT_RETRIAL': '1', 'BP3M_ADMIT_RETRIAL_IMGCOV': None, 'BP3M_ASTROM_IMGCOV': 'noalign',
                   'BP3M_POP_ASTROM_IMGCOV': 'noalign', 'BP3M_GAIA_TEST_STAT': 'sum'}
SWITCH_LEGACY = {'BP3M_ADMIT_RETRIAL': '0', 'BP3M_ADMIT_RETRIAL_IMGCOV': '0', 'BP3M_ASTROM_IMGCOV': 'off',
                 'BP3M_POP_ASTROM_IMGCOV': 'off', 'BP3M_GAIA_TEST_STAT': 'sum'}
SWITCH_VALUES = {'BP3M_ADMIT_RETRIAL': ('0', '1'), 'BP3M_ADMIT_RETRIAL_IMGCOV': ('0', '1'),
                 'BP3M_ASTROM_IMGCOV': ('off', 'noalign'), 'BP3M_POP_ASTROM_IMGCOV': ('off', 'noalign', 'all'),
                 'BP3M_GAIA_TEST_STAT': ('sum', 'sub')}
# the switches that change an ALIGNMENT (v1 / v2 star and image solutions); a stage that reuses one must run with the same
ALIGN_SWITCHES = ('BP3M_ADMIT_RETRIAL', 'BP3M_ADMIT_RETRIAL_IMGCOV', 'BP3M_ASTROM_IMGCOV', 'BP3M_GAIA_TEST_STAT')
SWITCH_ENV = frozenset(SWITCH_DEFAULTS)
# stages that SOLVE the alignment again from an upstream alignment (they call solver.fit): their alignment switches must
# equal the upstream's.  bp3m-cte: run_alignment_cte calls solver.fit in every CTE iteration and at the end (audit review 38).
# The population / rotation fits, bp3m-joint-cte and the catalogue cross-match do not: they only print a difference.
# Matched by the EXACT stage name.
STAGES_RESOLVING_ALIGNMENT = ('bp3m-v2', 'bp3m-cte')
# 12-24 (audit review 37, gap 2): single-image fits (--fit_indv_images_only) keep the values from before 12-24 until the new
# ones are tested on them (they feed the GDC labels and the joint fits' warm starts).  BP3M_INDV_SWITCH_TEST=1 lifts the pin
# for such a test.
INDV_SWITCHES = {k: SWITCH_LEGACY[k] for k in ALIGN_SWITCHES}
INDV_OTHER = {'BP3M_PARAM_SETTLE': 'off'}      # 12-25: the stopping rule became the default for v1 and v2 only; single-image fits stay without it


def switch(name: str, environ=None) -> str:
    """Effective value of one of the SWITCH_DEFAULTS switches: the environment value if set (validated), else the default.
    BP3M_ADMIT_RETRIAL_IMGCOV follows BP3M_ADMIT_RETRIAL when unset.  Lower case."""
    env = os.environ if environ is None else environ
    v = str(env.get(name, '') or '').strip().lower()
    if v == '':
        v = SWITCH_DEFAULTS[name]
        if v is None:                                  # BP3M_ADMIT_RETRIAL_IMGCOV
            v = switch('BP3M_ADMIT_RETRIAL', env)
    if v not in SWITCH_VALUES[name]:
        raise ValueError(f"{name}={v!r}: use one of {SWITCH_VALUES[name]}")
    return v


def recorded_align_switches(cfg) -> dict:
    """The alignment switches a run_config was made with.  No 'bp3m_env' (before 11-28), or no 'effective' in it (before
    12-24): the old values, unless the run had set a switch itself (then listed under 'unknown')."""
    rec = (cfg or {}).get('bp3m_env') or {}
    eff = rec.get('effective')
    if eff is not None:
        return {k: str(eff.get(k, SWITCH_LEGACY[k])) for k in ALIGN_SWITCHES}
    old = {k: str(v).strip().lower() for k, v in (rec.get('unknown') or {}).items() if k in SWITCH_ENV}
    return {k: old.get(k, SWITCH_LEGACY[k]) for k in ALIGN_SWITCHES}


def pin_indv_switches(environ=None) -> dict:
    """Single-image fits: set every alignment switch that is not set to INDV_SWITCHES (in the environment, so the worker
    processes and the run_config record see it); an explicit other value is an error unless BP3M_INDV_SWITCH_TEST=1."""
    env = os.environ if environ is None else environ
    test = str(env.get('BP3M_INDV_SWITCH_TEST', '')).strip() == '1'
    if not test:
        for k, v in INDV_SWITCHES.items():
            cur = str(env.get(k, '') or '').strip().lower()
            if cur not in ('', v):
                raise SystemExit(f"single-image fits run with {k}={v} (the value before 12-24) until the new default is tested "
                                 f"on them; {k}={cur} is set.  Unset it, or set BP3M_INDV_SWITCH_TEST=1 for a test run "
                                 f"under a new --indv_results_name.")
            env[k] = v
        for k, v in INDV_OTHER.items():
            cur = str(env.get(k, '') or '').strip().lower()
            if cur not in ('', v):
                raise SystemExit(f"single-image fits run with {k}={v} (the stopping rule is the default for the joint alignment and "
                                 f"v2 only, Kevin 12-25); {k}={cur} is set.  Unset it, or set BP3M_INDV_SWITCH_TEST=1 for a test "
                                 f"run under a new --indv_results_name.")
            env[k] = v
    eff = {k: effective_switches(env)[k] for k in ALIGN_SWITCHES}
    print("  single-image fits: " + ' '.join(f"{k}={OTHER_EFFECTIVE[k](env)}" for k in INDV_OTHER))
    print("  single-image fits: alignment switches " + ' '.join(f"{k}={v}" for k, v in eff.items())
          + (" (BP3M_INDV_SWITCH_TEST=1: NOT the pinned values)" if test and eff != INDV_SWITCHES else " (pinned, audit 12-24)"))
    return eff


def effective_switches(environ=None) -> dict:
    """{name: effective value} of every SWITCH_DEFAULTS switch; the combinations that make no sense are errors."""
    out = {k: switch(k, environ) for k in sorted(SWITCH_DEFAULTS)}
    if out['BP3M_ADMIT_RETRIAL'] == '0' and out['BP3M_ADMIT_RETRIAL_IMGCOV'] == '1':
        raise ValueError("BP3M_ADMIT_RETRIAL_IMGCOV=1 needs BP3M_ADMIT_RETRIAL=1")
    if out['BP3M_ADMIT_RETRIAL'] == '0' and out['BP3M_GAIA_TEST_STAT'] == 'sub':
        raise ValueError("BP3M_GAIA_TEST_STAT=sub needs BP3M_ADMIT_RETRIAL=1")
    return out


# 12-25 (audit review 59): switches of the MATCHING step and of the alignment's STOPPING rule.  They change results, were
# recorded only under 'unknown' when set and not at all when unset.  Now: classified ('match_and_stop': the raw values that
# were set) and env_record()['effective_other'] holds the value IN EFFECT for every one of them, set or not.  check_env
# compares the effective values: a stage that solves the alignment again must run with the alignment's values.
#   BP3M_MATCH_TRUST            record | on          (bp3m.pipeline.trust_table)
#   BP3M_ABS_BRIGHTNESS_GATE    on (default since 12-25) | record   (bp3m.abs_brightness)
#   BP3M_ABS_BRIGHTNESS_REF     'default' (the frozen table of the package) or the path given
#   BP3M_XMATCH_DRIFT           0 | 1                (bp3m.pipeline.xmatch_drift)
#   BP3M_XMATCH_PEAK_SEED       off | the seed radius in px of the second round of the widest search (bp3m.pipeline.cross_match, 12-27)
#   BP3M_XMATCH_LOCAL_FILL      off | on             (gaia_cross_match.local_fill, 12-28)
#   BP3M_XMATCH_HST_ERR_MAX     off | px, BP3M_XMATCH_TIGHT_GATE off | on, BP3M_XMATCH_NEXT_TIER off | on   (gaia_cross_match.match_rules, 12-28)
#   BP3M_PARAM_SETTLE           'off' or the tolerance (unset = solver.PARAM_SETTLE_DEFAULT, 0.05, since 12-25; before: off)
#   BP3M_MIN_PHASE_B            the number (default 1).  A TEST TOOL: the reference every stopping-rule mark was judged against
#   (BP3M_ALPHA_SETTLE was removed on 12-25; a run that sets it is stopped: solver.refuse_removed_switches)
def _num_or_unset(v) -> str:
    return 'off' if v is None else format(float(v), 'g')      # 'off' can be set (BP3M_PARAM_SETTLE=off); 'unset' could not


def _eff_match_trust(env) -> str:
    v = str(env.get('BP3M_MATCH_TRUST', '') or '').strip().lower() or 'record'
    if v not in ('record', 'on'):
        raise ValueError(f"BP3M_MATCH_TRUST={v!r}: 'record' or 'on'")
    return v


def _eff_gate(env) -> str:
    from bp3m import abs_brightness as _ab
    return _ab.gate_mode(env)


def _eff_local_fill(env) -> str:
    from gaia_cross_match import local_fill as _lf
    return _lf.mode(env)


def _eff_rule(name):
    return lambda env: __import__('gaia_cross_match.match_rules', fromlist=['effective']).effective(name)(env)


def _eff_solver(name):
    def f(env):
        from bp3m import solver as _s
        return {'BP3M_PARAM_SETTLE': lambda: _num_or_unset(_s.param_settle_tol(env)),
                'BP3M_MIN_PHASE_B': lambda: str(int(_s.min_phase_b(env)))}[name]()
    return f


OTHER_EFFECTIVE = {
    'BP3M_MATCH_TRUST': _eff_match_trust,
    'BP3M_ABS_BRIGHTNESS_GATE': _eff_gate,
    'BP3M_ABS_BRIGHTNESS_REF': lambda env: str(env.get('BP3M_ABS_BRIGHTNESS_REF') or '') or 'default',
    'BP3M_XMATCH_DRIFT': lambda env: '1' if env.get('BP3M_XMATCH_DRIFT') == '1' else '0',
    'BP3M_XMATCH_PEAK_SEED': lambda env: (lambda v: 'off' if v in ('', '0', 'off') else v)(str(env.get('BP3M_XMATCH_PEAK_SEED') or '').strip()),
    'BP3M_XMATCH_LOCAL_FILL': _eff_local_fill,
    'BP3M_XMATCH_HST_ERR_MAX': _eff_rule('BP3M_XMATCH_HST_ERR_MAX'),
    'BP3M_XMATCH_TIGHT_GATE': _eff_rule('BP3M_XMATCH_TIGHT_GATE'),
    'BP3M_XMATCH_NEXT_TIER': _eff_rule('BP3M_XMATCH_NEXT_TIER'),
    'BP3M_PARAM_SETTLE': _eff_solver('BP3M_PARAM_SETTLE'),
    'BP3M_MIN_PHASE_B': _eff_solver('BP3M_MIN_PHASE_B'),
}
# what a record made before 12-25 was run with, unless it had set the name itself (then it is listed under 'unknown')
OTHER_LEGACY = {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'record', 'BP3M_ABS_BRIGHTNESS_REF': 'default',
                'BP3M_XMATCH_DRIFT': '0', 'BP3M_XMATCH_PEAK_SEED': 'off', 'BP3M_XMATCH_LOCAL_FILL': 'off',
                'BP3M_XMATCH_HST_ERR_MAX': 'off', 'BP3M_XMATCH_TIGHT_GATE': 'off', 'BP3M_XMATCH_NEXT_TIER': 'off', 'BP3M_PARAM_SETTLE': 'off', 'BP3M_MIN_PHASE_B': '1'}
MATCH_STOP_ENV = frozenset(OTHER_EFFECTIVE)
# Which of them stop a stage that solves the alignment again (audit review 60).  The stopping switches and the trust
# switch always.  The three that act only while HST images are MATCHED to Gaia (brightness gate, its table, the drift
# search) stop only a stage that does such matching itself: none does today (v2, CTE, pop fit and rotation reuse the v1
# matches by key and checksum), so for them a difference is printed, not refused.
MATCHING_ONLY = ('BP3M_ABS_BRIGHTNESS_GATE', 'BP3M_ABS_BRIGHTNESS_REF', 'BP3M_XMATCH_DRIFT', 'BP3M_XMATCH_PEAK_SEED', 'BP3M_XMATCH_LOCAL_FILL',
                 'BP3M_XMATCH_HST_ERR_MAX', 'BP3M_XMATCH_TIGHT_GATE', 'BP3M_XMATCH_NEXT_TIER')
STAGES_MATCHING_HST = ()


def _how_to_set(k, v) -> str:
    return f'unset {k}' if (k == 'BP3M_ABS_BRIGHTNESS_REF' and v == 'default') else f'{k}={v}'


def effective_other(environ=None) -> dict:
    env = os.environ if environ is None else environ
    __import__('bp3m.solver', fromlist=['refuse_removed_switches']).refuse_removed_switches(env)
    return {k: f(env) for k, f in OTHER_EFFECTIVE.items()}


def recorded_other(cfg) -> dict:
    """The values of OTHER_EFFECTIVE a run_config was made with.  No 'effective_other' (before 12-25): the old values,
    unless the run had set a name itself (listed under 'unknown' then; read with today's parser)."""
    rec = (cfg or {}).get('bp3m_env') or {}
    eff = rec.get('effective_other')
    if eff is not None:
        return {k: ('off' if str(eff.get(k, OTHER_LEGACY[k])) == 'unset' else str(eff.get(k, OTHER_LEGACY[k]))) for k in OTHER_EFFECTIVE}   # 'unset': records of 15e7cd7
    old = {k: str(v) for k, v in (rec.get('unknown') or {}).items() if k in MATCH_STOP_ENV}
    return {k: (OTHER_EFFECTIVE[k](old) if k in old else OTHER_LEGACY[k]) for k in OTHER_EFFECTIVE}


_CLASSES = (('result_affecting', ALIGN_ENV), ('managed', MANAGED_ENV), ('stage', STAGE_ENV), ('other', OTHER_ENV),
            ('match_and_stop', MATCH_STOP_ENV))


def matches_read_only(environ=None) -> bool:
    """True in a run with BP3M_INDV_ALLOWED: the matching step reads the existing matches and writes none (no match, no visit-group
    pass, no drift search, no finalized status, no trust table); an image that would need matching stops the run."""
    env = os.environ if environ is None else environ
    return bool(str(env.get('BP3M_INDV_ALLOWED', '') or '').strip())


def check_indv_allowed(names, environ=None) -> None:
    """BP3M_INDV_ALLOWED=<file, one image name per line>: stop with an error, before the first single-image fit, when an image
    that is not in the file is about to be fitted (a refit of named images must not touch the other fits of the field).
    Unset: no check.  A missing or empty file is an error."""
    env = os.environ if environ is None else environ
    path = str(env.get('BP3M_INDV_ALLOWED', '') or '').strip()
    if not path:
        return
    try:
        with open(path) as f:
            allowed = {ln.strip() for ln in f if ln.strip()}
    except OSError as exc:
        raise SystemExit(f"BP3M_INDV_ALLOWED: {path} cannot be read ({exc}); no fit was started")
    if not allowed:
        raise SystemExit(f"BP3M_INDV_ALLOWED: {path} holds no image name; no fit was started")
    extra = sorted(set(names) - allowed)
    if extra:
        raise SystemExit(f"BP3M_INDV_ALLOWED: {len(extra)} of the {len(set(names))} image(s) to be fitted are not in {path}: "
                         f"{', '.join(extra[:10])}{' ...' if len(extra) > 10 else ''}; no fit was started")
    print(f"  BP3M_INDV_ALLOWED: all {len(set(names))} image(s) to be fitted are among the {len(allowed)} allowed")


def env_record(environ=None) -> dict:
    """Every BP3M_* variable in effect, by class (see the module docstring).  Unknown names are listed under 'unknown'."""
    env = os.environ if environ is None else environ
    allv = {k: str(v) for k, v in env.items() if k.startswith('BP3M_')}
    out = {name: {k: allv[k] for k in sorted(allv) if k in names} for name, names in _CLASSES}
    out['unknown'] = {k: allv[k] for k in sorted(allv) if not any(k in names for _, names in _CLASSES) and k not in SWITCH_ENV}
    out['effective'] = effective_switches(env)       # 12-24: defaults included, so the record never depends on what was set
    out['effective_other'] = effective_other(env)    # 12-25: the matching-step and stopping-rule switches, value in effect
    if out['unknown']:
        print(f"  WARNING: BP3M_* environment variable(s) not classified in bp3m.run_provenance (recorded under 'unknown', "
              f"not enforced downstream): {sorted(out['unknown'])}")
    return out


def check_env(cfg, stage: str, upstream: str, environ=None) -> list:
    """Hard error unless the result-affecting BP3M_* environment equals the one the upstream stage recorded ('bp3m_env').
    A run_config without the record (before 11-28): WARNING (not verifiable).  Returns the list of differing UNKNOWN names
    (a WARNING, not an error)."""
    env = os.environ if environ is None else environ
    rec = (cfg or {}).get('bp3m_env')
    cur = {k: str(env[k]) for k in ALIGN_ENV if k in env}
    # 12-24: the alignment switches, by EFFECTIVE value, checked FIRST and also when the record is missing (every v1 result
    # made before 11-28 has none: it ran with the old values).  Hard error for a stage that solves the alignment again
    # (v2); the other stages never use these switches and only say so.
    re_ = recorded_align_switches(cfg)
    ce_ = effective_switches(env)
    sdiff = [(k, re_.get(k), ce_[k]) for k in ALIGN_SWITCHES if re_.get(k) != ce_[k]]
    if sdiff:
        msg = (f"{stage}: solver switch(es) differ from the {upstream} alignment's record"
               + (" (no record: made before 12-24, old values)" if (rec is None or rec.get('effective') is None) else "") + ": "
               + '; '.join(f"{k}: alignment {a!r}, now {b!r}" for k, a, b in sdiff))
        if stage in STAGES_RESOLVING_ALIGNMENT:
            raise SystemExit(msg + ".  This stage solves the alignment again and must run with the alignment's values; set "
                             + ' '.join(f"{k}={a}" for k, a, _ in sdiff)
                             + " for this stage, or make a new alignment with the current defaults.")
        print("  NOTE: " + msg + " -- not used by this stage (it does not solve the alignment again); the alignment it "
              "reuses was made with the recorded values.")
    # 12-25 (audit review 59): the matching-step and stopping-rule switches, by EFFECTIVE value, same rule as above
    ro_, co_ = recorded_other(cfg), effective_other(env)
    odiff = [(k, ro_[k], co_[k]) for k in OTHER_EFFECTIVE if ro_[k] != co_[k]]
    if odiff:
        msg = (f"{stage}: matching / stopping-rule switch(es) differ from the {upstream} alignment's record"
               + (" (no record: made before 12-25, old values)" if (rec is None or rec.get('effective_other') is None) else "") + ": "
               + '; '.join(f"{k}: alignment {a!r}, now {b!r}" for k, a, b in odiff))
        hard = [(k, a, b) for k, a, b in odiff if stage in STAGES_RESOLVING_ALIGNMENT and (k not in MATCHING_ONLY or stage in STAGES_MATCHING_HST)]
        if hard:
            raise SystemExit(msg + ".  This stage solves the alignment again and must run with the alignment's values; set "
                             + ', '.join(_how_to_set(k, a) for k, a, _ in hard)
                             + " for this stage, or make a new alignment with the current values.")
        print("  NOTE: " + msg + " -- not acted on by this stage (it does not match HST images to Gaia"
              + ("" if stage in STAGES_RESOLVING_ALIGNMENT else " and does not solve the alignment again")
              + "); the alignment it reuses was made with the recorded values.")
    if rec is None:
        print(f"  WARNING: {stage}: the {upstream} run_config.json records no bp3m_env (run before 11-28): the result-affecting "
              f"BP3M_* environment could NOT be verified against it (in effect now: "
              f"{', '.join(f'{k}={v}' for k, v in sorted(cur.items())) or 'none'})")
        return []
    r = {k: str(v) for k, v in (rec.get('result_affecting') or {}).items()}
    diff = [(k, r.get(k), cur.get(k)) for k in sorted(set(r) | set(cur)) if r.get(k) != cur.get(k)]
    if diff:
        raise SystemExit(f"{stage}: result-affecting BP3M_* environment differs from the {upstream} alignment's record "
                         + '; '.join(f"{k}: recorded {a!r}, now {b!r}" for k, a, b in diff)
                         + " (unset = None).  Run this stage with exactly the alignment's environment.")
    ru = {k: str(v) for k, v in (rec.get('unknown') or {}).items() if k not in SWITCH_ENV and k not in MATCH_STOP_ENV}   # 12-25: compared above by effective value
    cu = {k: str(v) for k, v in env.items() if k.startswith('BP3M_') and not any(k in n for _, n in _CLASSES) and k not in SWITCH_ENV}
    udiff = [k for k in sorted(set(ru) | set(cu)) if ru.get(k) != cu.get(k)]
    if udiff:
        print(f"  WARNING: {stage}: unclassified BP3M_* variable(s) differ from the {upstream} record: {udiff} "
              f"(classify them in bp3m.run_provenance)")
    return udiff


def sha256(path) -> str:
    from bp3m.file_hash import sha256 as _fh      # 12-16 ramfix: memoised per (path, size, mtime, inode) with BP3M_RAMFIX=1 (same digest)
    return _fh(path)


def _hash_paths(paths) -> dict:
    out = {}
    for p in paths:
        if p and os.path.isfile(str(p)):
            rp = os.path.realpath(str(p))
            out[rp] = sha256(rp)
    return out


def gdc_model_files(spec) -> list:
    """Every file the learned GDC correction spec reads: 'DIR[:TAG[:noorbit]][+mlp:MLPDIR][#gauge=...,gauge_ref=REF]'.
    REF = 'prior:PATH' (prior-centre model; its own base_ref is followed) or another correction spec."""
    if not spec or str(spec).strip().lower() == 'none':
        return []
    from bp3m.pos_corr_gauge import split_spec
    base, _mode, ref = split_spec(str(spec), with_ref=True)
    base, _, mlp = str(base).partition('+mlp:')
    parts = base.split(':'); d = parts[0]; tag = parts[1] if len(parts) > 1 else ''
    files = []
    if glob.glob(os.path.join(d, 'basis_*.json')):
        for jf in sorted(glob.glob(os.path.join(d, f'basis_*_{tag or "*"}.json'))):
            files += [jf, jf[:-5] + '.npz']
        files.append(os.path.join(d, 'normalization.json'))
    else:                                                   # MLP / other model dir: everything at its top level
        files += sorted(glob.glob(os.path.join(d, '*.json')) + glob.glob(os.path.join(d, '*.npz')))
    if mlp:
        files += sorted(glob.glob(os.path.join(mlp, 'mlp_*.json')) + glob.glob(os.path.join(mlp, 'mlp_*.npz')))
    if ref:
        if ref.startswith('prior:'):
            pth = ref[len('prior:'):]
            files.append(pth)
            try:
                import json
                bref = json.load(open(pth)).get('base_ref')
            except Exception:
                bref = None
            if bref:
                files += gdc_model_files(bref)
        else:
            files += gdc_model_files(ref)
    return [f for f in files if os.path.isfile(f)]


def store_files(root) -> list:
    """Euclid / ground store sidecars and calibration files at the store root (units.csv + every top-level *.json)."""
    if not root or not os.path.isdir(str(root)):
        return []
    r = str(root)
    return sorted([os.path.join(r, 'units.csv')] + glob.glob(os.path.join(r, '*.json')))


def model_files(pos_corr_model=None, ground_roots=(), qso_anchor_files=(), extra=None) -> dict:
    """{role: {realpath: sha256}} of the model files in force (empty roles omitted)."""
    from bp3m import hst_noise, hst_prior
    roles = {
        'hst_noise_model': _hash_paths([hst_noise.model_path()]),
        'hst_prior_model': _hash_paths([hst_prior.model_path()]),
        'gdc_model': _hash_paths(gdc_model_files(pos_corr_model)),
        'ground_stores': _hash_paths([f for r in (ground_roots or ()) for f in store_files(r)]),
        'qso_anchors': _hash_paths([str(p) for p in (qso_anchor_files or ())]),
    }
    for k, v in (extra or {}).items():
        roles[k] = _hash_paths(v)
    return {k: v for k, v in roles.items() if v}


def check_files(cfg, stage: str, upstream: str, roles=None) -> None:
    """Hard error when a model file recorded by the upstream stage changed (sha256) or no longer exists.  roles: restrict to
    these roles (None = all).  No record (before 11-28): WARNING."""
    rec = (cfg or {}).get('model_file_sha256')
    if rec is None:
        print(f"  WARNING: {stage}: the {upstream} run_config.json records no model_file_sha256 (run before 11-28): the model "
              f"files (HST noise / prior, GDC, stores, anchors) could NOT be verified by content")
        return
    bad = []
    for role, files in rec.items():
        if roles is not None and role not in roles:
            continue
        for p, h in files.items():
            if not os.path.isfile(p):
                bad.append(f'{role}: {p} missing')
            elif sha256(p) != h:
                bad.append(f'{role}: {p} changed (sha256)')
    # 12-30 (audit review 500 item 3): the model's orbit table grows with every new visit, so its hash decides nothing; the values of
    # the images of this alignment must be those it used
    if roles is None or 'gdc_model' in roles:
        from bp3m.orbit_table import recorded_reason
        why = recorded_reason(cfg, cfg.get('pos_corr_model'))
        if why: bad.append(f'gdc_model: {why}')
    if bad:
        raise SystemExit(f"{stage}: model file(s) recorded by the {upstream} alignment changed since it ran: " + '; '.join(bad[:10])
                         + (f' (+{len(bad) - 10} more)' if len(bad) > 10 else '') + ' -- re-align instead')


def check_upstream(cfg, stage: str, upstream: str, roles=None) -> None:
    """check_env + check_files (the usual pair for a stage that reuses an alignment)."""
    from bp3m import synthetic_field as _synf           # 12-23 (audit YS-02): a synthetic alignment needs consent; real ones refuse it
    _synf.check_record(cfg, stage, upstream)
    check_env(cfg, stage, upstream)
    check_files(cfg, stage, upstream, roles=roles)


def announce_gaia_env(stage: str) -> None:
    """F18 (11-28): say when the Gaia model / Gaia files come from the ENVIRONMENT (not a CLI flag): they silently changed every
    Gaia-reading call of the process before."""
    for k in ('BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES'):
        if os.environ.get(k):
            print(f"  {stage}: {k} is set in the environment: {os.environ[k]}")


def setting_from_record(cfg, key, cli_value, stage: str, upstream: str, legacy, same=None):
    """Generic inheritance of one recorded setting (the 11-28 rule).
      recorded + CLI given + differs -> SystemExit;  recorded -> the recorded value;
      not recorded -> the CLI value if given, else `legacy` (the stage's pre-11-28 value) with a WARNING.
    same(a, b): equality (default ==)."""
    eq = same or (lambda a, b: a == b)
    if key in (cfg or {}):
        rec = cfg[key]
        if cli_value is not None and not eq(cli_value, rec):
            raise SystemExit(f"{stage}: {key} = {cli_value!r} (CLI) differs from the {upstream} alignment's recorded {rec!r}")
        return rec
    val = cli_value if cli_value is not None else legacy
    print(f"  WARNING: {stage}: the {upstream} run_config.json records no {key} (run before 11-28): using {val!r} "
          f"({'CLI' if cli_value is not None else 'pre-11-28 behaviour of this stage'}; not verifiable)")
    return val


# ---------------------------------------------------------------------------
# 12-23 (audit T1 / AUD-02): which code produced a result.
# ---------------------------------------------------------------------------
CODE_PACKAGES = ('bp3m', 'gaia_cross_match', 'ground_to_gaia_xmatch', 'pypass')
CODE_TOP_FILES = ('bp3m_run.py', 'v2_match.py', 'run_joint_cte.py', 'direct_match_tag.py')
_CODE_CACHE = {}


def code_files(root) -> list:
    """Relative paths of every .py file under the code packages of `root` (and the top-level scripts), sorted.
    __pycache__ and notebooks/ are skipped."""
    root = Path(root); out = []
    for pkg in CODE_PACKAGES:
        for dp, dn, fn in os.walk(root / pkg):
            dn[:] = sorted(d for d in dn if d not in ('__pycache__', 'notebooks'))
            out += [os.path.relpath(os.path.join(dp, f), root) for f in fn if f.endswith('.py')]
    out += [f for f in CODE_TOP_FILES if (root / f).is_file()]
    return sorted(set(out))


def code_tree_sha256(root) -> tuple:
    """(digest, n_files): sha256 over the sorted list of 'relative/path\0<sha256 of the file bytes>\n'.  Two source
    trees have the same digest exactly when they hold the same .py files with the same bytes, wherever they are."""
    h = hashlib.sha256(); files = code_files(root)
    for rel in files:
        h.update(rel.replace(os.sep, '/').encode() + b'\0' + hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest().encode() + b'\n')
    return h.hexdigest(), len(files)


def _git(root, *args):
    import subprocess
    try:
        r = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=60)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def code_record(root=None) -> dict:
    """The code this process imported bp3m from (run_config / xmatch status key 'code'):
      source_root      folder that holds the bp3m package
      code_sha256      code_tree_sha256(source_root): identifies the exact files, git or not
      n_code_files
      git_commit       HEAD of source_root when it is a git checkout, else None
      git_dirty        True when a tracked code file differs from HEAD or an untracked .py sits in a code package
                       (None when not a git checkout)
      declared_commit  first token of SNAPSHOT_COMMIT / COMMIT.txt in source_root, when present (a private copy's own
                       statement; NOT verified here -- compare code_sha256 with the commit's export to verify)
    Never raises: a field that cannot be determined is None and 'errors' says why."""
    if root is None:
        import bp3m as _b
        root = Path(_b.__file__).resolve().parent.parent
    root = Path(root).resolve(); key = str(root)
    if key in _CODE_CACHE:
        return dict(_CODE_CACHE[key])
    rec = {'source_root': key, 'code_sha256': None, 'n_code_files': None, 'git_commit': None, 'git_dirty': None,
           'declared_commit': None, 'errors': []}
    try:
        rec['code_sha256'], rec['n_code_files'] = code_tree_sha256(root)
    except Exception as e:
        rec['errors'].append(f'code_sha256: {type(e).__name__}: {e}')
    if (root / '.git').exists():
        head = _git(root, 'rev-parse', 'HEAD')
        st = _git(root, 'status', '--porcelain', '--untracked-files=all', '--', *CODE_PACKAGES, *CODE_TOP_FILES)
        if head is None or st is None:
            rec['errors'].append('git: rev-parse or status failed')
        else:
            rec['git_commit'] = head.strip()
            rec['git_dirty'] = any(l[3:].strip().endswith('.py') and '/notebooks/' not in l for l in st.splitlines())
    for f in ('SNAPSHOT_COMMIT', 'COMMIT.txt'):
        try:
            t = (root / f).read_text().split()
            if t:
                rec['declared_commit'] = t[0]; break
        except OSError:
            pass
    if not rec['errors']:
        del rec['errors']
    _CODE_CACHE[key] = rec
    return dict(rec)


def note_fit_stop(stages, solver, label):
    """12-25 (audit review 67): how one BP3MSolver.fit call ended, for the stage's run_config.json.  Appends
    {'stage': label, 'fit_stop': solver.fit_stop} to ``stages`` (one entry per fit call of this process, in order) and
    returns the run_config entries: 'fit_stop' = this (the latest) call, 'fit_stop_stages' = all calls so far.
    fit_stop is None when no stopping rule (BP3M_PARAM_SETTLE) was in effect; the stage is listed all the same."""
    import copy
    fs = copy.deepcopy(getattr(solver, 'fit_stop', None))
    stages.append({'stage': str(label), 'fit_stop': fs})
    return {'fit_stop': fs, 'fit_stop_stages': copy.deepcopy(stages)}
