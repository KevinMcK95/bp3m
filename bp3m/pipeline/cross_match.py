"""
Step 4: Cross-match HST PSF catalogs against Gaia using gaia_cross_match.

For each image directory that contains {obs_id}_flc_catalog.fits, calls
gaia_cross_match.cross_match.process_single_image and writes:
    matched_gaia.csv        — HST↔Gaia matched pairs
    transformation.csv      — affine transformation parameters
    diagnostic_plots.png    — 8-panel diagnostic figure
    offset_histogram.png    — 2D offset histogram from discovery step

Gaia data is loaded from {output_dir}/{field}/Gaia/*.csv.

Extension note
--------------
JWST cross-matching will use the same gaia_cross_match code once it handles
JWST-specific pixel scales and FITS header conventions. Pass telescope='JWST'
once that support is in place.
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from bp3m.instrument_config import (
    XMATCH_SIGMA_ROT_DEG   as _DEFAULT_SIGMA_ROT_DEG,
    XMATCH_SIGMA_SCALE     as _DEFAULT_SIGMA_SCALE,
    XMATCH_SIGMA_SKEW      as _DEFAULT_SIGMA_SKEW,
)


def _find_image_folders(output_dir: Path, field_name: str,
                         telescope: str = 'HST', im_type: str | None = None) -> list[dict]:
    """
    Return list of dicts with keys {root, catalog, flc} for each image that
    has both a science FITS file and a matching _catalog.fits.  The key is named
    'flc' for every telescope (JWST: the _cal.fits file).
    """
    if im_type is None:
        im_type = '_cal' if telescope.upper() == 'JWST' else '_flc'
    root = (Path(output_dir) / field_name / telescope.upper()
            / "mastDownload" / telescope.upper())
    folders = []
    if not root.exists():
        return folders
    for obs_dir in sorted(root.iterdir()):
        if not obs_dir.is_dir():
            continue
        name   = obs_dir.name
        suffix = f"{im_type}.fits"
        flc    = obs_dir / f"{name}{suffix}"
        cat    = obs_dir / f"{name}{suffix.replace('.fits', '_catalog.fits')}"
        if flc.exists() and cat.exists():
            folders.append({'root': str(obs_dir), 'catalog': str(cat), 'flc': str(flc)})
    return folders


def _code_and_env() -> dict:
    """12-23 (audit T1): {'code': run_provenance.code_record(), 'bp3m_env_all': every BP3M_* variable in effect} for a match
    status file, so a match can be traced to the code copy and switches (drift search, seed list, ...) that wrote it."""
    from bp3m import run_provenance as _prov
    return {'code': _prov.code_record(), 'bp3m_env_all': {k: str(v) for k, v in sorted(os.environ.items()) if k.startswith('BP3M_')},
            'bp3m_effective_other': _prov.effective_other()}      # 12-25 (audit review 60): the gate / drift / trust / stop switches IN EFFECT, set or not


def _write_xmatch_status(root: Path, status: str, params_meta: dict,
                          reason: str = '', n_matched: int = 0, abs_brightness: "dict | None" = None,
                          rejected_candidate: "dict | None" = None, origin: "dict | None" = None,
                          search_refusals: "list | None" = None, mark_copy: "dict | None" = None, work=None) -> None:
    """Write xmatch_status_<key>.json recording the outcome of a cross-match attempt (11-29, decision 9: keyed by the full
    params incl. gdc_id; the legacy xmatch_status.json is never written)."""
    import datetime
    from bp3m import match_files as _mf
    if status == 'success':                                # 12-24 (Kevin's decision 3): no success without the brightness verdict
        from bp3m import marked as _mk                     # 12-25 (audit review 95 item 1): never for a marked image
        _mk.refuse_success(root, 'cross-match status')
        from bp3m import abs_brightness as _ab
        _ab.require_kept(abs_brightness, f'{Path(root).name} cross-match status')
        from bp3m import match_trust as _mt                # 12-25 (trust wiring step 1): no success without its origin
        _mt.check_origin(origin, f'{Path(root).name} cross-match status')
    sp = _mf.keyed_target(root, params_meta)['status']
    from bp3m import marked as _mkw                        # 12-25 (audit review 97): a 'match' mark of this key
    _mm = _mkw.match_mark_of_status(sp)
    if _mm is not None and status != 'success' and _mkw.status_is_match_mark(sp):
        print(f"  {Path(root).name}: new attempt for this key did not succeed ({status}: {str(reason)[:120]}); "
              f"its mark ({_mm['marked_by']}; {sp.name}) is kept as it is")
        return
    _mf.guard_write(sp, 'cross-match status')
    _mf.mark_created(sp); _mf.invalidate()
    sp.write_text(json.dumps({
        'status':    status,
        'reason':    reason,
        'n_matched': n_matched,
        **({'abs_brightness': abs_brightness} if abs_brightness is not None else {}),
        **({'rejected_candidate': rejected_candidate} if rejected_candidate is not None else {}),
        **({'search_refusals': search_refusals} if search_refusals else {}),
        **({'marked_by': mark_copy['marked_by'], 'mark_copied_from': mark_copy['mark_copied_from']}
           if (mark_copy and status == 'failed') else {}),
        **({'origin': origin} if (origin is not None and status == 'success') else {}),
        **__import__('gaia_cross_match.match_rules', fromlist=['record']).record(params_meta, work),      # 12-28: the motion and the opt-in rules this attempt used
        **({'superseded_mark': _mm} if _mm is not None else {}),      # kept through later successes AND failures (review 98)
        'params':    params_meta,
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        **_code_and_env(),                                 # 12-23 (audit T1): code + every BP3M_* switch in effect
    }, indent=2))


def _annotate_image_quality(folders, flagged: dict, params_meta: "dict | None" = None) -> None:
    """Record the image-quality flag (possible trailing) in each flagged image's (keyed) status file,
    after matching and the group pass, so downstream steps can see it."""
    if not flagged:
        return
    from bp3m import match_files as _mf
    for f in folders:
        name = Path(f['root']).name
        if name not in flagged:
            continue
        p = (_mf.keyed_target(Path(f['root']), dict(params_meta, gdc_id=catalog_gdc_id(f['catalog'])))['status']
             if params_meta is not None else Path(f['root']) / 'xmatch_status.json')
        if p.name == 'xmatch_status.json' or not p.exists():
            continue                     # legacy status files are read-only (11-29)
        try:
            st = json.loads(p.read_text())
            st['image_quality'] = flagged[name]
            tmp = p.with_name('.xmatch_status.json.tmp'); tmp.write_text(json.dumps(st, indent=2, default=str))
            import os as _os; _os.replace(tmp, p)
            print(f"  {name}: possibly trailed (axis ratio {flagged[name]['axis_ratio']:.2f}, coherence "
                  f"{flagged[name]['pa_coherence']:.2f}) -> {st.get('status')} with {st.get('n_matched', 0)} matches")
        except Exception as e:
            print(f"  WARNING: could not record image quality for {name}: {e}")


def _detach_hardlinked_outputs(roots) -> int:
    """Private copies of hard-linked cross-match outputs before they are rewritten in place
    (Leo_I shares matched_gaia.csv with its *_fs_* copies, nlink 10).  Non-FITS files in each
    image dir and in the HST dir above it; pypass products (*.fits, psf_*) stay shared."""
    from bp3m.hardlinks import detach_tree
    keep = lambda name: name.endswith('.fits') or name.startswith('psf_')
    dirs = {Path(r) for r in roots} | {Path(r).parent.parent.parent for r in roots}
    return sum(detach_tree(d, recursive=False, keep_shared=keep) for d in dirs)


PEAK_SEED_ENV = 'BP3M_XMATCH_PEAK_SEED'   # 12-27 (audit review 188 item 2): radius in px of the SECOND ROUND of the widest search; unset / 0 / off = no round
# What to know before using it (audit review 190 items 2, 3):
#  * Reach: with ~1,000 Gaia rows and 9 true pairs the round keeps the place up to a header roll error of 0.03 deg and mostly
#    not at 0.06 deg (the 1 px offset histogram loses the peak first; the seed radius does not change this).  Measured roll
#    errors: ACS largest 0.026 deg; WFC3/UVIS a few per cent of images beyond 0.03 deg, which the round does not reach.
#  * The switch is NOT part of the match key: a run with it on and one with it off write under the same key.  Whoever
#    compares two runs reads it from the status ('peak_seed_px', origin 'second_round') or from the provenance record.
#  * A failed image with a cached status is not tried again merely because the switch is turned on (the cache decides).
#  * No production run with the switch on before its wrong-acceptance count (scratch) is in.


def peak_seed_px() -> float:
    """Seed radius (px) of the second round; 0 = off (default).  Read at call time."""
    v = os.environ.get(PEAK_SEED_ENV, '').strip()
    if v in ('', '0', 'off'):
        return 0.0
    try:
        r = float(v)
    except ValueError:
        r = float('nan')
    if not (0.5 <= r <= 20.0):
        raise ValueError(f'{PEAK_SEED_ENV}={v!r}: a radius in px between 0.5 and 20, or unset / 0 / off')
    return r


def peak_seed_round_wanted(file_updated, very_wide_ran, px) -> bool:
    """The second round runs only when the present search has failed in ALL its windows, the widest one included (so it was
    allowed for this image), and the switch is on.  An image that succeeds today never enters it."""
    return bool((not file_updated) and very_wide_ran and px > 0)


PEAK_ROUND_TRIALS = 2      # the round is a second look at the same window: its look-elsewhere probability counts twice


def round_fa_prob(fap_global, pk_px) -> float:
    """The probability a result of the widest search is judged on: as computed for the first pass (pk_px None), times
    PEAK_ROUND_TRIALS for a result of the second round (audit review 189 item 3b)."""
    return float(fap_global) if pk_px is None else min(1.0, float(fap_global) * PEAK_ROUND_TRIALS)


def rejected_candidate_name(key, what, pk_px) -> str:
    """File name of a kept rejected candidate; the second round's has its own, so it never overwrites the first pass's."""
    return f"rejected_candidate_{key}_{what}.csv" if pk_px is None else f"rejected_candidate_{key}_round2_{what}.csv"


def better_rejected(first, second):
    """Of the rejected candidates of the two passes, the one with the smaller judged probability; a tie keeps the first."""
    if first is None or second is None:
        return first if second is None else second
    return second if float(second['fa_prob_judged']) < float(first['fa_prob_judged']) else first


def drop_rejected_files(folder, rejcand) -> None:
    """Remove the files of a kept rejected candidate (the round succeeded: the first pass's candidate is no longer open)."""
    for _n in ((rejcand or {}).get('files') or {}).values():
        if not str(_n).startswith('rejected_candidate_'):
            raise ValueError(f'not a rejected-candidate file: {_n!r}')
        _p = Path(folder) / str(_n)
        if _p.exists():
            _p.unlink()


WIDE_DISCOVERY_OFFSET = 150   # px; second attempt for images that fail at discovery_max_offset
# JWST (2026-10-07): the FGS guide-star headers are good to ~0.1" (Draco: 5-50 mas), so the 4P offset search is
# capped at 10 px (SW 0.31", LW 0.63") and the wide / very-wide retries are skipped.  With the 50 px window the
# diffraction-spike / wing detections of the SATURATED Gaia stars (G < 19 saturates in 300 s NIRCam frames)
# reproduced the Gaia pattern at a 0.3-1.5" offset and passed with 6-11 'matches' (Draco program 4513, module B).
JWST_DISCOVERY_MAX_OFFSET = 10
MARGINAL_FA_PROB = 1e-6       # a first success less significant than this also gets the wide attempt
# Third attempt (2026-10-06) for images whose header WCS is NOT Gaia-aligned: short (2.5 s) SMC/LMC
# Cepheid snapshots (programs 14648/15146/17097, WCSNAME IDC_2731450pi) carry header pointing errors
# of 7-75" (median 27", i.e. 200-1900 px), beyond the 150 px wide window.  Accepted only when the
# chance-coincidence test is decisive (false-alarm P < VERY_WIDE_FA_PROB).
VERY_WIDE_DISCOVERY_OFFSET = 1000   # px (40" UVIS, 50" WFC)
VERY_WIDE_FA_PROB = 1e-6


def very_wide_verdict(fap_global, n_counted, brightness):
    """(accepted, reason, rejected_by) for a result of the +-1000 px search (audit review 53, rules 1-3).  Pure.
    rejected_by: 'chance' for rules 1 and 2 (the only rejections bp3m.sibling_way_back admits), 'brightness' for rule 3.
    1. look-elsewhere probability (lam from >= 1000 shifted copies) < VERY_WIDE_FA_PROB;
    2. at least LOOK_ELSEWHERE_MIN_COUNTED counted matches;
    3. with fewer than LOOK_ELSEWHERE_BRIGHT_BELOW counted matches: absolute brightness verdict 'pass' and within
       LOOK_ELSEWHERE_BRIGHT_MAG of the filter reference, whatever BP3M_ABS_BRIGHTNESS_GATE says; not judged = not accepted.
       A verdict 'reject' refuses at ANY number of counted matches, whatever the switch (audit review 54); 'not judged'
       or 'label' with LOOK_ELSEWHERE_BRIGHT_BELOW or more counted stays accepted.
    The chance test guards against chance, the brightness against structure (spikes): 103 of the 296 false matches have 5 or
    more matches."""
    from gaia_cross_match import cross_match as _cm
    if not (float(fap_global) < VERY_WIDE_FA_PROB):
        return False, f"chance false-alarm P over the whole search = {float(fap_global):.2e} >= {VERY_WIDE_FA_PROB:g}", 'chance'
    if n_counted is None or not np.isfinite(float(n_counted)):
        raise RuntimeError('very_wide_verdict: no counted-match number (chance_n_win)')
    n = int(float(n_counted))
    if n < _cm.LOOK_ELSEWHERE_MIN_COUNTED:
        return False, f"{n} counted matches < {_cm.LOOK_ELSEWHERE_MIN_COUNTED} (P = {float(fap_global):.2e})", 'chance'
    v = brightness.get('verdict') if isinstance(brightness, dict) else None
    d = brightness.get('diff') if isinstance(brightness, dict) else None
    if v == 'reject':                              # at ANY number of counted matches (audit review 54; 3 of the 296 have >= 10)
        return False, (f"absolute brightness verdict 'reject' ({n} counted matches, "
                       f"{'no difference' if d is None else format(float(d), '+.2f') + ' mag'} from the filter reference)"), 'brightness'
    if n < _cm.LOOK_ELSEWHERE_BRIGHT_BELOW:
        if v != 'pass' or d is None or not (abs(float(d)) <= _cm.LOOK_ELSEWHERE_BRIGHT_MAG):
            return False, (f"{n} counted matches (< {_cm.LOOK_ELSEWHERE_BRIGHT_BELOW}) need normal brightness: verdict {v!r}, "
                           f"{'no difference' if d is None else format(float(d), '+.2f') + ' mag'} from the filter reference "
                           f"(limit {_cm.LOOK_ELSEWHERE_BRIGHT_MAG} mag)"), 'brightness'
    return True, 'accepted', None


def _test_vwide_gaia_header() -> bool:
    """TEST TOOL (audit review 93 item 4), never set in production: BP3M_TEST_VWIDE_GAIA_HEADER=1 lets the +-1000 px
    attempt run also for an exposure whose header says it is aligned to Gaia, under the same rules.  Unset / empty: as
    before (the attempt is skipped).  Any other value is refused."""
    v = os.environ.get('BP3M_TEST_VWIDE_GAIA_HEADER', '')
    if v == '':
        return False
    if v != '1':
        raise ValueError(f"BP3M_TEST_VWIDE_GAIA_HEADER={v!r}: only '1' (or unset) is allowed")
    return True


def _fail_reason(rejcand, refusals) -> str:
    """Reason of a failed cross-match: the very-wide candidate's refusal if there was one, else the matcher's own refusals
    per search (12-25, audit review 93 item 4: before, 'no matches found' also when a gate refused candidates), else
    'no matches found'."""
    if rejcand is not None:
        return f"very-wide candidate rejected ({rejcand['rejected_by']}): {rejcand['reason']}"
    if refusals:
        return 'no match accepted: ' + '; '.join(f"+-{r['search_px']} px search: {r['reason']}" for r in refusals)
    return 'no matches found (gaia_cross_match produced no output)'


def _header_wcs_gaia_aligned(flc_path) -> bool:
    """True if the exposure's active WCS is an a-posteriori Gaia solution (WCSNAME contains 'GAIA')."""
    try:
        from astropy.io import fits as _fits
        return 'GAIA' in str(_fits.getval(str(flc_path), 'WCSNAME', ext=1) or '').upper()
    except Exception:
        return False

# Current matching-algorithm version (see params_meta note in run_cross_match).
#   (2026-10-06) very-wide (1000 px) third attempt for non-Gaia header WCS, chance-test gated: deliberately NOT a
#   version bump (user 2026-10-06) -- it only changes the outcome of images that FAIL at v4, and those are re-run with
#   --retry_failed_xmatch (BP3M_XMATCH_RETRY_FAILED=1) instead of a full archive rematch.
XMATCH_ALGO_VERSION = 4
JWST_XMATCH_VERSION = 1   # JWST-only logic (gaia_cross_match.jwst_saturation); a params_meta key only for JWST


def catalog_gdc_changed(catalog_path) -> bool:
    """True if the catalogue was re-corrected onto an OFFICIAL_JFRAME table (ACS/WFC)."""
    try:
        from astropy.io import fits as _fits
        return 'OFFICIAL' in str(_fits.getheader(str(catalog_path), 1).get('GDC_FILE') or '')
    except Exception:
        return False


def catalog_gdc_id(catalog_path) -> str | None:
    """GDC_ID recorded in a pypass catalogue (table header), or None for
    catalogues written before provenance was added (2026-09-24)."""
    try:
        from astropy.io import fits as _fits
        v = _fits.getheader(str(catalog_path), 1).get('GDC_ID')
        return str(v) if v else None
    except Exception:
        return None


def _params_match(saved: dict | None, current: dict) -> bool:
    """Cache-key comparison.  'gdc_id' (the distortion table the catalogue's
    x_gdc/y_gdc came from) is part of the key, so a swapped table forces a
    rematch.  A sidecar written before the tag existed is accepted (compared
    without it) ONLY when the catalogue's table never changed: current key
    'gdc_changed' is True for catalogues moved to an OFFICIAL_JFRAME table.
    (bp3m-fix-gdc removed cross-match products in only ONE directory of each
    hard-linked catalogue, so the other field copies kept VINTAGE_2005 matches,
    e.g. 590 images in 47Tuc -- found 2026-09-27.)"""
    saved = dict(saved or {})
    cur = dict(current)
    changed = cur.pop('gdc_changed', False)
    if 'gdc_id' not in saved:
        if changed:
            return False
        cur.pop('gdc_id', None)
    return saved == cur


def _xmatch_cache_status(hst_root: Path, params_meta: dict
                          ) -> tuple[str, str]:
    """Return (action, reason) where action is 'skip' or 'run'.

    Reads xmatch_status.json to determine if a previous attempt (success,
    failure, or deliberate skip) still applies for the current params.
    Falls back to the old matched_gaia.csv + xmatch_params.json pair for
    directories that pre-date xmatch_status.json.
    """
    # 11-29 (decision 9): the KEYED status of this params set first; else the legacy xmatch_status.json when its recorded
    # params are this key (adopted read-only); a legacy status of OTHER params is not this run's: 'run' (new keyed files)
    from bp3m import match_files as _mf
    _kt = _mf.keyed_target(hst_root, params_meta)
    status_path, _mpath = _kt['status'], _kt['matched']
    if not status_path.exists():
        status_path, _mpath = hst_root / 'xmatch_status.json', hst_root / 'matched_gaia.csv'
        if status_path.exists():
            try:
                _sv = json.loads(status_path.read_text())
            except Exception:
                _sv = {}
            if not _params_match(_sv.get('params'), params_meta):
                return 'run', 'no files for this key (the legacy files have other params)'
    if status_path.exists():
        try:
            saved = json.loads(status_path.read_text())
        except Exception:
            return 'run', f'could not read {status_path.name}'
        if not _params_match(saved.get('params'), params_meta):
            return 'run', 'params changed'
        from bp3m import marked as _mk                    # 12-25 (audit review 96 item 1)
        if _mk.lifted_copy(hst_root, saved):
            return 'run', f"its status was the copy of a mark ({saved.get('mark_copied_from')}) that has been lifted"
        st = saved.get('status', 'unknown')
        if st == 'success':
            if _mpath.exists():
                return 'skip', f"previously matched ({saved.get('n_matched', '?')} stars; {status_path.name})"
            return 'run', f'status=success but {_mpath.name} missing'
        if st == 'skipped' and 'trailed exposure' in str(saved.get('reason', '')):
            # trailed images are matched since 2026-10-02 (flag only); re-judge old skips
            return 'run', 'previously skipped as trailed (now flag-only)'
        if st == 'failed' and hst_root.name in __import__('bp3m.pipeline.xmatch_seed_retry', fromlist=['seed_list']).seed_list():
            # 12-15 seeded retry (BP3M_XMATCH_SEED_LIST): re-run a listed failed image seeded with its own old solution
            return 'run', 'previously failed; seeded retry from its old solution (BP3M_XMATCH_SEED_LIST)'
        if st == 'failed' and os.environ.get('BP3M_XMATCH_RETRY_FAILED') == '1':
            # --retry_failed_xmatch (2026-10-06): re-run only failed images (very-wide third attempt)
            return 'run', 'previously failed; retry requested'
        if st in ('failed', 'skipped'):
            return 'skip', f"previously {st}: {saved.get('reason', '')}"
        return 'run', f'unknown status: {st}'

    # ── Legacy fallback: directories without xmatch_status.json ─────────────
    out         = hst_root / 'matched_gaia.csv'
    params_path = hst_root / 'xmatch_params.json'
    if out.exists():
        # 11-29 (decision 9): a pre-xmatch_status result cannot be adopted as a keyed file (no recorded status): the image
        # is matched into new keyed files (the old file stays untouched)
        return 'run', 'legacy result without xmatch_status.json (not adoptable as a keyed file)'
    if not out.exists():
        return 'run', 'no previous result'
    if not params_path.exists():
        return 'run', 'results exist but no params sidecar'
    try:
        saved = json.loads(params_path.read_text())
    except Exception:
        return 'run', 'could not read xmatch_params.json'
    _chg = params_meta.get('gdc_changed', False)
    if _chg and 'gdc_id' not in saved:
        return 'run', 'legacy sidecar on a re-corrected catalogue'
    diffs = [k for k, v in params_meta.items() if k != 'gdc_changed' and saved.get(k) != v
             and not (k == 'gdc_id' and 'gdc_id' not in saved)]
    if diffs:
        return 'run', f'params changed: {diffs}'
    return 'skip', 'matched_gaia.csv + matching xmatch_params.json (legacy cache)'


def _has_mag_calibration(catalog_path: Path) -> bool:
    """Return True if the catalog contains at least one finite magnitude value."""
    try:
        import numpy as np
        from astropy.table import Table
        t = Table.read(str(catalog_path), columns=['mag'])
        return bool(np.any(np.isfinite(t['mag'])))
    except Exception:
        return True   # if we can't tell, don't skip


# The Gaia catalogue is shipped to each worker ONCE via the pool
# initializer.  Passing it inside every task pickled/unpickled a ~10^5-row
# DataFrame per image, which fragments the worker heaps — glibc never
# returns those arenas, so RSS grows monotonically through the image list
# (looks exactly like a leak at --n_processes 32 on a big field).
_WORKER_GAIA_DF = None
_WORKER_GAIA_PATH = None



GAIA_SUBSET_MARGIN_ARCSEC = 90.0   # beyond the image half-diagonal: header errors (GSC-era HST ~1", early JWST 2.6"),
                                    # the very-wide 300 px offset search (~15-20") and Gaia PM propagation (<0.3")


def gaia_unit_tree(gaia_df):
    """cKDTree on the unit vectors of the catalogue positions (for _gaia_subset_for_image)."""
    from scipy.spatial import cKDTree
    ra = np.radians(gaia_df['ra'].to_numpy(float)); de = np.radians(gaia_df['dec'].to_numpy(float))
    return cKDTree(np.column_stack([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]))


def _gaia_subset_for_image(image_path, gaia_df, margin_arcsec: float = GAIA_SUBSET_MARGIN_ARCSEC, tree=None):
    """Rows of *gaia_df* within (image half-diagonal + margin) of the image centre, from the SCI header WCS
    keywords only (no catalogue read).  Workers used to load the WHOLE field catalogue each (12 workers x a
    7e6-row bulge catalogue = tens of GB, user 2026-10-07); a 63" NIRCam or 3.4' ACS frame needs a few hundred
    rows.  Falls back to the full table if the header cannot be parsed."""
    try:
        # 12-18 ps3fp (user-approved GOODSS fix): the same disc from bp3m.gaia_store._disc_base (verbatim header arithmetic,
        # _disc_base_from_hdul; per-image cache written by the footprint pass, fadvise read otherwise) instead of a second / third
        # serial memmap walk of every FLC.  An unparsable header still raises -> the whole table, as before.
        from bp3m import gaia_store as _gst
        ra_m, dec_m, rad = _gst._disc_base(image_path)
        r_deg = rad + margin_arcsec / 3600.0
        if tree is not None:          # unit-vector KD-tree built once per field: ms per image instead of 0.3-0.7 s on 1.8e6 rows
            c = np.array([np.cos(np.radians(dec_m)) * np.cos(np.radians(ra_m)), np.cos(np.radians(dec_m)) * np.sin(np.radians(ra_m)), np.sin(np.radians(dec_m))])
            idx = tree.query_ball_point(c, 2.0 * np.sin(np.radians(r_deg) / 2.0))
            return gaia_df.iloc[np.sort(np.asarray(idx, int))]
        ra = gaia_df['ra'].to_numpy(float); de = gaia_df['dec'].to_numpy(float)
        dra = (ra - ra_m + 180.0) % 360.0 - 180.0
        sep = np.hypot(dra * np.cos(np.radians(dec_m)), de - dec_m)
        sub = gaia_df[sep <= r_deg]
        return sub if len(sub) else gaia_df.iloc[0:0]
    except Exception:
        return gaia_df

def _test_order(items, what: str, key, salt: int = 0, quiet: bool = False):
    """TEST TOOL (audit TW-2, 12-25): BP3M_TEST_XMATCH_ORDER = 'reverse' | 'shuffle:<integer seed>' returns `items` in another
    order, to test that no matching product depends on the order of images or groups.  Unset or empty: `items` itself.
    The shuffle works on the list sorted by `key` first (the result does not depend on the order it arrived in); `salt`
    (e.g. the group's index) is added to the seed.  Prints a WARNING line with the order used.  Never set in production."""
    v = (os.environ.get('BP3M_TEST_XMATCH_ORDER') or '').strip()
    if not v:
        return items
    if v == 'reverse':
        out = list(reversed(items))
    elif v.startswith('shuffle:') and v[8:].lstrip('-').isdigit():
        import random
        out = sorted(items, key=key); random.Random(int(v[8:]) * 100003 + int(salt)).shuffle(out)
    else:
        raise ValueError(f"BP3M_TEST_XMATCH_ORDER={v!r}: use 'reverse' or 'shuffle:<integer seed>' (a test tool; unset in production)")
    if not quiet:
        import hashlib
        names = [Path(str(key(x))).name for x in out]
        print(f"  WARNING: test switch BP3M_TEST_XMATCH_ORDER={v}: matching order changed ({what}: {len(out)} items; first "
              f"{' '.join(names[:5])}; order digest {hashlib.md5(chr(10).join(names).encode()).hexdigest()[:12]} )")
    return out


def _ramfix_on() -> bool:
    return os.environ.get('BP3M_RAMFIX') == '1'


def bounded_as_completed(ex, items, submit, n_inflight):
    """12-16 ramfix2 (fix 4c): submit(ex, item) -> future for each item, at most n_inflight pending at a time; yields
    (item, future) as they complete.  The per-image Gaia subset is built at submission, so only n_inflight subsets
    exist at once (the old path built every image's subset up front and held them all until the batch ended)."""
    from concurrent.futures import wait, FIRST_COMPLETED
    it = iter(items); pend = {}
    for item in it:
        pend[submit(ex, item)] = item
        if len(pend) >= n_inflight:
            break
    while pend:
        done, _ = wait(list(pend), return_when=FIRST_COMPLETED)
        for f in done:
            item = pend.pop(f)
            yield item, f
            nxt = next(it, None)
            if nxt is not None:
                pend[submit(ex, nxt)] = nxt


def _pool_init(gaia_path):
    # Workers receive a PATH, not the DataFrame: shipping the ~10^5-row
    # catalogue through the pool pipes deadlocked at worker-respawn waves
    # (n_workers x max_tasks_per_child tasks — e.g. exactly 400 images at
    # 16 workers).  Each worker loads the file once, lazily.
    global _WORKER_GAIA_PATH
    _WORKER_GAIA_PATH = gaia_path


def _get_worker_gaia():
    global _WORKER_GAIA_DF
    if _WORKER_GAIA_DF is None:
        _WORKER_GAIA_DF = pd.read_pickle(_WORKER_GAIA_PATH)
    return _WORKER_GAIA_DF


def _match_one(args):
    """Worker: cross-match one image. Returns (image_name, n_matched, error)."""
    if len(args) == 3:          # the df (now the per-image Gaia subset) is passed directly
        hst_dict, gaia_df, kwargs = args
        if gaia_df is None or len(gaia_df) == 0:
            gaia_df = _get_worker_gaia() if _WORKER_GAIA_PATH else gaia_df
    else:
        hst_dict, kwargs = args
        gaia_df = _get_worker_gaia()
    from gaia_cross_match.cross_match import process_single_image

    root        = Path(hst_dict['root'])
    name        = root.name
    params_meta = kwargs.get('params_meta', {})
    # 11-29 (decision 9): GaiaHub writes its products into a per-key scratch dir; on success they are installed under the
    # KEYED names (matched_gaia_<key>.csv, transformation_<key>.csv, plots / log with the key) -- never over another key's
    # files, never over the legacy unkeyed files (the old xmatch_params.json sidecar is no longer touched)
    from bp3m import match_files as _mf
    _kt = _mf.keyed_target(root, params_meta)
    # 12-25 (audit review 95 item 1): an image MARKED failed (any key) is not matched: no own search, no retry, no seed.
    # Its mark stays; a run with another key records a 'failed' status that copies the mark.  Only the restore tool lifts it.
    from bp3m import marked as _mk
    _mrec, _munread = _mk.marked_record(root)
    if _munread:
        print(f"  WARNING {name}: unreadable status file(s) {' '.join(_munread)} (not read as a mark)")
    if _mrec is not None:
        _how = 'its mark is of this key'
        if _kt['status'].name != _mrec['status_file']:
            _cur = _mk._read(_kt['status']) if _kt['status'].exists() else None
            if _cur is not None and _cur.get('status') == 'success':
                _how = f"this key holds an earlier success ({_kt['status'].name}), left as it is"
            elif _cur is not None and _cur.get('mark_copied_from') == _mrec['status_file']:
                _how = 'the copy of its mark for this key exists'
            else:
                _c = _mk.copy_fields(_mrec)
                _write_xmatch_status(root, 'failed', params_meta, reason=_c['reason'], mark_copy=_c)
                _how = f"a failed status that copies the mark was written for this key ({_kt['status'].name})"
        print(f"  {name}: marked failed ({_mrec['marked_by']}; {_mrec['status_file']}): NOT matched; {_how}")
        return name, 0, None
    work = root / f".xmatch_work_{_kt['key']}"
    import shutil as _shw
    _shw.rmtree(work, ignore_errors=True); work.mkdir(parents=True, exist_ok=True)
    hst_dict = dict(hst_dict, root=str(work))
    root_final = root
    root = work

    try:
        out = root / 'matched_gaia.csv'
        pre_mtime = out.stat().st_mtime if out.exists() else None
        _psi_kw = dict(
            raise_errors=True,
            hst_pix_floor=kwargs.get('hst_pix_floor', 0.5),
            min_matches=kwargs.get('min_matches', 3),
            zero_pm=kwargs.get('zero_pm', False),
            max_mag_diff=kwargs.get('max_mag_diff', 3.0),
            scale_sweep=kwargs.get('scale_sweep', False),
            use_resid_floor=kwargs.get('use_resid_floor', True),
            sigma_rot_deg=kwargs.get('prior_sigma_rot_deg', None),
            sigma_scale=kwargs.get('prior_sigma_scale', None),
            sigma_skew=kwargs.get('prior_sigma_skew', None),
            init_resid_max=kwargs.get('init_resid_max', 5.0),
            pos_corr_model=kwargs.get('pos_corr_model', None),
            field_fill=kwargs.get('field_fill', None),
        )
        _off = kwargs.get('discovery_max_offset', 50); _rejcand = None; _peak_seed_used = None; _peak_first_rejected = None
        _is_jwst = str(kwargs.get('telescope', 'HST')).upper() == 'JWST'   # no wide retries: header is Gaia-tied
        for _w in ('matched', 'transformation'):      # a kept candidate of an EARLIER attempt with this key is not this attempt's
            for _old in (root_final / rejected_candidate_name(_kt['key'], _w, None), root_final / rejected_candidate_name(_kt['key'], _w, 1.0)):
                if _old.exists():
                    _old.unlink()
        from bp3m.pipeline import xmatch_seed_retry as _sr
        from bp3m import abs_brightness as _ab
        from bp3m import match_trust as _mt
        _origin_px = _off                              # 12-25: the width of the search whose result is kept (origin record)
        if _sr.is_seeded(name) and _kt['status'].exists() and json.loads(_kt['status'].read_text()).get('status') == 'failed':
            # 12-15 seeded retry: ONE attempt seeded with the image's own old solution, production gates unchanged; the failed
            # attempt's keyed status / log are copied to *.pre_seedretry_1215 first (this key's files are then rewritten)
            _bk = _sr.backup_failed(root_final, _kt)
            for _w in ('status', 'matched', 'transformation'):
                _mf.mark_created(_kt[_w])          # BP3M_REQUIRE_CACHED: this process owns this image's keyed files now
            _ok, _note = _sr.run_seeded(hst_dict, gaia_df, _psi_kw, root, name)
            _note['backups'] = _bk
            _abr = _ab.judge_files(out, hst_dict['flc']) if _ok else None      # 12-24: absolute brightness gate
            if _ok and _ab.enforced(_abr):
                _ok = False; _note['result'] = f"absolute brightness: {_abr['reason']}"
            _nm = _mk.refuse_new_solution(_kt['status'], out.parent / 'transformation.csv') if _ok else None      # 12-25 (review 97)
            if _nm:
                _ok = False; _note['result'] = _nm; print(f"  {name}: {_nm}")
            if _ok:
                _install_keyed(work, root_final, _kt)
                _write_xmatch_status(root_final, 'success', params_meta, work=work, n_matched=_note['n_matched'], abs_brightness=_abr, origin=_mt.make_origin('seeded_retry', guess_from=[f'{name} (its own older solution)']))
            else:
                _write_xmatch_status(root_final, 'failed', params_meta, work=work,
                                     reason=f"seeded retry (12-15) failed: {_note.get('result')}", abs_brightness=_abr)
                _keep_log(work, root_final, _kt)
            _st = json.loads(_kt['status'].read_text()); _st['seed_retry'] = _note
            _kt['status'].write_text(json.dumps(_st, indent=2, default=str))
            print(f"  seed retry {name}: {_note.get('result')} (agree {_note.get('agree_px')} px, n={_note.get('n_matched', 0)})")
            return name, (_note['n_matched'] if _ok else 0), None
        from gaia_cross_match import cross_match as _gcm
        _refs = []                              # 12-25: the matcher's own refusals, one per search that had candidates refused
        def _note_refusal():
            _r = getattr(_gcm, 'LAST_REFUSAL', {}).pop(_gcm.refusal_key(hst_dict['flc']), None)
            if _r:
                _refs.append(dict(_r))
        process_single_image(hst_dict, gaia_df, discovery_max_offset=_off, **_psi_kw); _note_refusal()
        post_mtime = out.stat().st_mtime if out.exists() else None
        file_updated = post_mtime is not None and post_mtime != pre_mtime
        # Wide-window retry (2026-10-01): a header more than ~50 px off (47 Tuc j8c051t9q, a
        # FIT_IMG_GSC242 solution) cannot be found inside the default offset search.  The
        # chance-coincidence test guards the wider search against spurious solutions.
        def _fap_of():
            try:
                _t = pd.read_csv(root / 'transformation.csv').set_index('parameter')['value']
                return float(_t.get('chance_fa_prob', 0.0))
            except Exception:
                return 1.0
        _marginal = file_updated and _fap_of() > MARGINAL_FA_PROB
        # JWST: the wide retry stays available (early-mission headers can be 2" off: M92 ERS 1334, 2022-06);
        # the chance-coincidence test and the Step-4c sibling-consistency gate guard against spurious solutions
        if (not file_updated or _marginal) and _off < WIDE_DISCOVERY_OFFSET:
            # a marginal first success (e.g. 7 pairs vs 1.3 by chance) can hide the real solution
            # outside the default window: run the wide attempt and keep the more significant one
            import shutil as _sh
            _keep = ('matched_gaia.csv', 'transformation.csv', 'diagnostic_plots.png', 'offset_histogram.png')
            _bak = root / '.xmatch_first_attempt'
            if _marginal:
                _bak.mkdir(exist_ok=True)
                for _f in _keep:
                    if (root / _f).exists():
                        _sh.copy2(root / _f, _bak / _f)
                _fap1 = _fap_of()
            _pre2 = out.stat().st_mtime if out.exists() else None
            process_single_image(hst_dict, gaia_df, discovery_max_offset=WIDE_DISCOVERY_OFFSET,
                                 log_mode='a', **_psi_kw); _note_refusal()
            _post2 = out.stat().st_mtime if out.exists() else None
            _wide_new = _post2 is not None and _post2 != _pre2
            if _wide_new and (not _marginal or _fap_of() < _fap1):       # the wide result is the one kept below
                _origin_px = WIDE_DISCOVERY_OFFSET
            if _marginal:
                if not (_wide_new and _fap_of() < _fap1):
                    for _f in _keep:          # the first attempt stays
                        if (_bak / _f).exists():
                            _sh.copy2(_bak / _f, root / _f)
                _sh.rmtree(_bak, ignore_errors=True)
                file_updated = True
            else:
                file_updated = _wide_new
            post_mtime = out.stat().st_mtime if out.exists() else None
        if (not file_updated and not _is_jwst and max(_off, WIDE_DISCOVERY_OFFSET) < VERY_WIDE_DISCOVERY_OFFSET
                and kwargs.get('very_wide_retry', True)
                and (not _header_wcs_gaia_aligned(hst_dict['flc']) or _test_vwide_gaia_header())):
            if _header_wcs_gaia_aligned(hst_dict['flc']):
                print(f"WARNING: test switch BP3M_TEST_VWIDE_GAIA_HEADER=1: +-{VERY_WIDE_DISCOVERY_OFFSET} px attempt for {name} "
                      f"although its header says it is aligned to Gaia")
            # 12-27 (audit review 188 item 2): the widest search, and with BP3M_XMATCH_PEAK_SEED=<px> a SECOND ROUND of it whose seed
            # pairs are taken within <px> of the histogram's peak instead of 40 / 100 px.  The round runs only when the first
            # found nothing that was accepted (peak_seed_round_wanted); both are judged by the same rule below.
            for _pk_px in (None,) + ((peak_seed_px(),) if peak_seed_px() > 0 else ()):
                if _pk_px is not None:
                    if not peak_seed_round_wanted(file_updated, True, _pk_px):
                        break
                    print(f"  {name}: second round of the +-{VERY_WIDE_DISCOVERY_OFFSET} px search, seed pairs within {_pk_px:g} px of the peak")
                _pre3 = out.stat().st_mtime if out.exists() else None
                process_single_image(hst_dict, gaia_df, discovery_max_offset=VERY_WIDE_DISCOVERY_OFFSET,
                                     log_mode='a', **_psi_kw, **({} if _pk_px is None else {'seed_radii': [_pk_px]})); _note_refusal()
                _post3 = out.stat().st_mtime if out.exists() else None
                if _post3 is not None and _post3 != _pre3:
                    # 12-24 (Kevin's decision 5): judged on the look-elsewhere probability of the +-1000 px search
                    # (gaia_cross_match.chance_significance_global); a result of this attempt without it is a code error
                    _t3 = pd.read_csv(root / 'transformation.csv').set_index('parameter')['value']
                    if 'chance_fa_prob_global' not in _t3.index:
                        raise RuntimeError(f'{name}: very-wide attempt wrote no chance_fa_prob_global')
                    _fap3 = float(_t3['chance_fa_prob_global'])
                    _abr3 = _ab.judge_files(out, hst_dict['flc'])
                    _ok3, _why3, _by3 = very_wide_verdict(round_fa_prob(_fap3, _pk_px), _t3.get('chance_n_win'), _abr3)
                    if _ok3:
                        file_updated = True
                        _origin_px = VERY_WIDE_DISCOVERY_OFFSET; _peak_seed_used = _pk_px
                        if _pk_px is not None:       # the first pass's rejected candidate is no longer open (review 189 item 3a)
                            _peak_first_rejected = None if _rejcand is None else {k: v for k, v in _rejcand.items() if k != 'files'}
                            drop_rejected_files(root_final, _rejcand); _rejcand = None
                    else:   # not decisive at this window size: discard.  12-24 evening: the candidate is KEPT beside the status
                        # (rejected_candidate_<key>_*.csv; names no matched_gaia_* reader picks up) for bp3m.sibling_way_back
                        import shutil as _sh3
                        _rc_new = {'rejected_by': _by3, 'reason': _why3, 'n_counted': int(float(_t3['chance_n_win'])),
                                   'chance_fa_prob_global': _fap3, 'n_rows': int(len(pd.read_csv(str(out)))),
                                   'abs_brightness': _abr3, 'files': {}}
                        if _pk_px is not None or peak_seed_px() > 0:     # keys only with the switch on: a status without it is as before
                            _rc_new['fa_prob_judged'] = round_fa_prob(_fap3, _pk_px); _rc_new['round'] = 1 if _pk_px is None else 2
                        if _pk_px is not None:
                            _rc_new['seed_px'] = float(_pk_px)
                        for _f, _w in (('matched_gaia.csv', 'matched'), ('transformation.csv', 'transformation')):
                            if (root / _f).exists():
                                _dst = root_final / rejected_candidate_name(_kt['key'], _w, _pk_px)
                                _sh3.copy2(root / _f, str(_dst) + '.tmp'); os.replace(str(_dst) + '.tmp', _dst)
                                _rc_new['files'][_w] = _dst.name
                                (root / _f).unlink()
                        _rc_keep = better_rejected(_rejcand, _rc_new)      # both passes rejected: the better one is the status's, the other is named
                        if _rejcand is not None and _rc_keep is not None:
                            _rc_other = _rc_new if _rc_keep is _rejcand else _rejcand
                            _rc_keep = dict(_rc_keep); _rc_keep['other_pass'] = _rc_other
                        _rejcand = _rc_keep
                        with open(root / 'processing_log.txt', 'a') as _lf:
                            _lf.write(f"  very-wide attempt{'' if _pk_px is None else f' (second round, seed pairs within {_pk_px:g} px of the peak)'} rejected: {_why3}\n")
        n = len(pd.read_csv(str(out))) if file_updated else 0
        _abr = _ab.judge_files(out, hst_dict['flc']) if (file_updated and n > 0) else None   # 12-24: absolute brightness gate
        if _ab.enforced(_abr):
            # the candidate is NOT installed; a stale keyed result of this key is removed as for any failed attempt
            for _w in ('matched', 'transformation'):
                if _kt[_w].exists():
                    _mf.guard_write(_kt[_w]); _kt[_w].unlink()
            with open(root / 'processing_log.txt', 'a') as _lf:
                _lf.write(f"  match of {n} star(s) rejected: absolute brightness: {_abr['reason']}\n")
            _write_xmatch_status(root_final, 'failed', params_meta, work=work, abs_brightness=_abr,
                                 reason=f"absolute brightness: {_abr['reason']}")
            _keep_log(work, root_final, _kt)
            n = 0
        elif file_updated and n > 0 and _mk.refuse_new_solution(_kt['status'], out.parent / 'transformation.csv'):
            # 12-25 (audit review 97): a 'match' mark of this key stores the false shift; the same place is not taken again
            _nm = _mk.refuse_new_solution(_kt['status'], out.parent / 'transformation.csv')
            print(f"  {name}: {_nm}")
            with open(root / 'processing_log.txt', 'a') as _lf:
                _lf.write(f"  match of {n} star(s) rejected: {_nm}\n")
            _write_xmatch_status(root_final, 'failed', params_meta, work=work, reason=_nm)
            _keep_log(work, root_final, _kt)
            n = 0
        elif file_updated and n > 0:
            _install_keyed(work, root_final, _kt)
            _write_xmatch_status(root_final, 'success', params_meta, work=work, n_matched=n, abs_brightness=_abr, origin=(_mt.make_origin('own_search', search_px=_origin_px) if _peak_seed_used is None else _mt.make_origin('second_round', search_px=_origin_px, seed_px=_peak_seed_used)))
            if _peak_seed_used is not None:          # the success came from the second round: said in the status
                _st = json.loads(_kt['status'].read_text()); _st['peak_seed_px'] = float(_peak_seed_used)
                _st['peak_round'] = {'trials': PEAK_ROUND_TRIALS, 'first_pass_rejected': _peak_first_rejected}
                _kt['status'].write_text(json.dumps(_st, indent=2, default=str))
        else:
            # No new output (process_single_image returned early or found no matches): a stale KEYED result of this key
            # (retry of a failed image) is removed so it is not mistaken for a success; nothing else is touched.
            for _w in ('matched', 'transformation'):
                if _kt[_w].exists():
                    _mf.guard_write(_kt[_w]); _kt[_w].unlink()
            _write_xmatch_status(root_final, 'failed', params_meta, work=work, rejected_candidate=_rejcand, search_refusals=_refs,
                                 reason=_fail_reason(_rejcand, _refs))
            _keep_log(work, root_final, _kt)
        return name, n, None
    except Exception as exc:
        # 12-04: a code error is status 'error' (re-run next time; never cached as a failed match) and stops the field below
        _write_xmatch_status(root_final, 'error', params_meta, reason=f'{type(exc).__name__}: {exc}')
        return name, 0, f'{type(exc).__name__}: {exc}'
    finally:
        _shw.rmtree(work, ignore_errors=True)


def _install_keyed(work: Path, root: Path, kt: dict) -> None:
    """Move a scratch cross-match result to the image dir under its key's names (11-29)."""
    import os as _o
    from bp3m import match_files as _mf
    k = kt['key']
    for src, dst in (('matched_gaia.csv', kt['matched']), ('transformation.csv', kt['transformation']),
                     ('diagnostic_plots.png', root / f'diagnostic_plots_{k}.png'),
                     ('offset_histogram.png', root / f'offset_histogram_{k}.png')):
        if (work / src).exists():
            _mf.guard_write(dst)
            _o.replace(work / src, dst); _mf.mark_created(dst)
    _keep_log(work, root, kt)
    _mf.invalidate()


def _keep_log(work: Path, root: Path, kt: dict) -> None:
    if (work / 'processing_log.txt').exists():
        with open(root / f"processing_log_xmatch_{kt['key']}.txt", 'a') as f:
            f.write((work / 'processing_log.txt').read_text())


def _matched_for(folder: dict, params_meta: dict) -> Path:
    """The matched file of this image for the run's params (keyed, or the adopted legacy file)."""
    from bp3m import match_files as _mf
    r = _mf.resolve(Path(folder['root']), params_meta)
    return r['matched']




_VALIDATION = {'enabled': True}


def set_validation(enabled: bool) -> bool:
    """--no_xmatch_validation: disable the cross-image validation (explicit, recorded by the caller)."""
    _VALIDATION['enabled'] = bool(enabled)
    return _VALIDATION['enabled']


def _validate_catalog_if_needed(field_name: str, output_dir,
                                force: bool = False) -> None:
    """Run validate_target if cross_match_catalog.csv is missing, stale, or forced.

    force=True is passed whenever any images were newly (re-)matched, so the
    catalog always reflects the current state of the matched_gaia.csv files.
    """
    from bp3m import match_files as _mf
    cat_path = _mf.field_path(Path(output_dir) / field_name, 'cross_match_catalog')     # 11-29: keyed by the run key
    _new_phot_cols = ('gaia_gmag_error', 'gaia_bpmag', 'gaia_bpmag_error',
                      'gaia_rpmag', 'gaia_rpmag_error')

    needs_validate = force
    if not needs_validate:
        if not cat_path.exists():
            print("  cross_match_catalog.csv not found — running validator...")
            needs_validate = True
        else:
            header = pd.read_csv(cat_path, nrows=0)
            if not all(c in header.columns for c in _new_phot_cols):
                print("  cross_match_catalog.csv is missing photometry columns — "
                      "re-running validator to update it...")
                needs_validate = True

    if needs_validate:
        # 11-29c (audit rule: silent fallbacks become hard errors): a validation failure stops the run (it was printed and
        # the run went on with a missing / stale cross_match_catalog).  Skipped only when disabled explicitly
        # (--no_xmatch_validation -> set_validation(False)), which bp3m_run records in run_config ('xmatch_validation').
        if not _VALIDATION['enabled']:
            print(f"  WARNING: cross-image validation DISABLED (--no_xmatch_validation): {cat_path.name} not (re)built")
            return
        from gaia_cross_match.validator import validate_target
        validate_target(field_name, str(Path(output_dir)))


def xmatch_params(hst_pix_floor=0.5, min_matches=3, zero_pm=False, max_mag_diff=3.0, scale_sweep=False,
                  discovery_max_offset=50, use_resid_floor=True, prior_sigma_rot_deg=None, prior_sigma_scale=None,
                  prior_sigma_skew=None, init_resid_max=5.0, pos_corr_model=None, verbose=True):
    """The cross-match cache key (params_meta, without the per-image gdc_id) of a run_cross_match call with these
    arguments, and the resolved plate-prior widths.  Factored out of run_cross_match (11-28) so a --skip_crossmatch run
    can compare the matches it reuses with the ones it WOULD have made (skip_crossmatch_audit)."""
    params_meta = {
        # Matching-algorithm version: bump on any change to the matching
        # LOGIC (not just parameters) so every cached result in the archive
        # self-invalidates on the next touch.  Policy (2026-09-02): ANY
        # algorithm change bumps this, no equivalence arguments.
        #   v1/absent = legacy 0-PM propagation, 100 mas/yr 2p fill
        #   v2 = mode-centred 2p propagation + dispersion window
        #   v3 = + zero-PM coverage term in the 2p window; API pix-floor
        #        default aligned to the CLI (0.5 px)
        #   v4 = (2026-10-01) multi-candidate discovery evaluation, chance-
        #        coincidence test, sigma-aware low-N plausibility gate, CR-like
        #        seeding, GDC-frame orientation, wide/marginal retry,
        #        trailed-exposure skip, Step 4c visit-group completion
        'xmatch_algo_version':  XMATCH_ALGO_VERSION,
        'hst_pix_floor':        hst_pix_floor,
        'min_matches':          min_matches,
        'zero_pm':              zero_pm,
        'max_mag_diff':         max_mag_diff,
        'scale_sweep':          scale_sweep,
        'discovery_max_offset': discovery_max_offset,
        'use_resid_floor':      use_resid_floor,
        'sigma_rot_deg':        prior_sigma_rot_deg if prior_sigma_rot_deg is not None else _DEFAULT_SIGMA_ROT_DEG,
        'sigma_scale':          prior_sigma_scale   if prior_sigma_scale   is not None else _DEFAULT_SIGMA_SCALE,
        'sigma_skew':           prior_sigma_skew    if prior_sigma_skew    is not None else _DEFAULT_SIGMA_SKEW,
        'init_resid_max':       init_resid_max,
        'pos_corr_model':       (str(pos_corr_model) if pos_corr_model else None),
    }
    # 12-02: the Gaia release is part of the key for DR4 (DR3 keys and file names unchanged), so DR4 matches get their own keyed
    # files next to the DR3 ones and a legacy (DR3) xmatch_status.json -- recorded params without the key -- is never adopted.
    from bp3m import gaia_release as _gr
    if _gr.current().name != 'dr3':
        params_meta['gaia_release'] = _gr.current().name
        # 12-02 fix: until then gaia_cross_match read <field>/Gaia (DR3) even on DR4, so files keyed with gaia_release=dr4 alone
        # (Leo I key 3b33aaaf5561417b) hold DR3 matches.  The catalogue folder in the key keeps them from ever being reused.
        params_meta['gaia_catalog_dir'] = _gr.subdir()
        # 12-02 second fix (user: DR4 systematics everywhere): gaia_cross_match applied the DR3 Fabricius multipliers + VB21 floors
        # and the raw parallax to DR4 tables; it now uses the DR4 interim model (parallax - tpb, errors x 1.165).  Matches made
        # before (Leo I key 77da3c348e61b03c) are never reused.
        from bp3m.gaia_model import current as _gm_cur, GaiaModel as _GMd, DR4_INTERIM as _DR4M
        # 12-09: d4k (or the explicit interim, keyed by its 12-02 string so existing interim match files keep their key)
        params_meta['gaia_xmatch_model'] = (_DR4M if _gm_cur() == _GMd.parse(_DR4M) else _gm_cur().spec.split(';modes=')[0])
        if _gm_cur().is_d4k:
            from bp3m import gaia_d4k as _d4k
            params_meta['gaia_d4k'] = _d4k.load().key()
        # 12-03: the q0 quality rule picks the seed / calibrator stars and the matched tables carry its columns
        # (gaia_quality.MATCH_CARRY_COLS), so DR4 matches made before q0 (RUWE clean_label seeds, no q0 columns) or under another
        # q0 package version are never reused.
        from bp3m import gaia_quality as _gq
        params_meta['gaia_quality_rule'] = f"{_gq.RULE_ID}:{_gq.rule_record()['gaia_quality_version']}:carry=" + ','.join(_gq.MATCH_CARRY_COLS)
        params_meta['gaia_quality_rule'] += ':chance=no2pf:fit=no2pf:zc=no2pf:grpzp=no2pf:pf10px_mmd:fix1205=fill_field,mask1st,no2pf_seed_min,chance3,rms1px,grp_rms5x'      # 12-04 (user): 2p_flagged matched but not counted by the chance test
    # With a learned GDC correction the catalog frame is the corrected one, so the plate
    # priors are the (tight, data-driven) solver priors; without it the raw header frame
    # keeps the loose XMATCH_* widths (uncorrected ACS TDD skew etc.).  CLI values win.
    if pos_corr_model:
        from bp3m.instrument_config import SIGMA_ROT_DEG, SIGMA_SCALE, SIGMA_SKEW_CORRECTED
        if prior_sigma_rot_deg is None: prior_sigma_rot_deg = SIGMA_ROT_DEG
        if prior_sigma_scale   is None: prior_sigma_scale   = SIGMA_SCALE
        if prior_sigma_skew    is None: prior_sigma_skew    = SIGMA_SKEW_CORRECTED
        params_meta.update(sigma_rot_deg=prior_sigma_rot_deg, sigma_scale=prior_sigma_scale, sigma_skew=prior_sigma_skew)
        if verbose: print(f"  cross-match with learned GDC correction {pos_corr_model}: priors rot {prior_sigma_rot_deg} deg, scale {prior_sigma_scale}, skew {prior_sigma_skew}")

    return params_meta, prior_sigma_rot_deg, prior_sigma_scale, prior_sigma_skew


def skip_crossmatch_audit(output_dir, field_name, params_meta, restrict_to_obsids=None, telescope='HST', im_type='_flc'):
    """11-28 (A1 A/B finding): a --skip_crossmatch run silently reuses matched_gaia.csv made with OTHER cross-match settings
    (columba_1: matches made with the v4 C_r2 GDC and sigma_scale 2e-5, the r4c runs aligned with v7dX+MLP).  Compare each
    image's xmatch_status.json params with the key this run WOULD use (params_meta + the catalogue's gdc_id; the same rule
    as the cache check, _params_match).  Not an error (reusing matches is a legitimate test recipe): returns the record
    {n_checked, n_mismatch, n_no_status, keys: {key: n}, images: {image: {key: [saved, would_be]}}} and prints a loud
    WARNING when anything differs."""
    folders = _find_image_folders(output_dir, field_name, telescope=telescope, im_type=im_type)
    if restrict_to_obsids is not None:
        keep = set(restrict_to_obsids)
        folders = [f for f in folders if Path(f['root']).name in keep]
    out = {'n_checked': 0, 'n_mismatch': 0, 'n_no_status': 0, 'keys': {}, 'images': {},
           'would_be': {k: v for k, v in params_meta.items()}}
    for f in folders:
        root = Path(f['root'])
        if not (root / 'matched_gaia.csv').exists():
            continue
        out['n_checked'] += 1
        try:
            saved = json.loads((root / 'xmatch_status.json').read_text()).get('params')
        except (FileNotFoundError, ValueError):
            saved = None
        if saved is None:
            out['n_no_status'] += 1
            continue
        cur = dict(params_meta, gdc_id=catalog_gdc_id(f['catalog']), gdc_changed=catalog_gdc_changed(f['catalog']))
        if _params_match(saved, cur):
            continue
        cur.pop('gdc_changed', None)
        diff = {k: [saved.get(k), cur.get(k)] for k in sorted(set(saved) | set(cur)) if saved.get(k) != cur.get(k)}
        out['n_mismatch'] += 1
        out['images'][root.name] = diff
        for k in diff:
            out['keys'][k] = out['keys'].get(k, 0) + 1
    if out['n_mismatch'] or out['n_no_status']:
        bar = '!' * 100
        print(f"\n{bar}\n  WARNING --skip_crossmatch: {out['n_mismatch']} of {out['n_checked']} images reuse Gaia matches made with "
              f"OTHER cross-match settings than this run would use ({out['n_no_status']} without xmatch_status.json); "
              f"differing keys (images): {out['keys']}")
        for im, d in list(out['images'].items())[:5]:
            print(f"    {im}: " + '; '.join(f'{k}: matches {a!r} vs run {b!r}' for k, (a, b) in d.items()))
        print(f"  (recorded in run_config.json 'skip_crossmatch_audit'; rerun without --skip_crossmatch to rematch)\n{bar}\n")
    return out


def telescope_params(telescope, *, hst_pix_floor=0.5, min_matches=3, zero_pm=False, max_mag_diff=3.0, scale_sweep=False,
                     discovery_max_offset=50, use_resid_floor=True, prior_sigma_rot_deg=None, prior_sigma_scale=None,
                     prior_sigma_skew=None, init_resid_max=5.0, pos_corr_model=None, verbose=True):
    """12-27 (job 1386zu): the cross-match cache key (common params) of ONE telescope's matching step, with the changes the
    JWST step makes to the run's arguments, in one place: (params_meta, sigma_rot_deg, sigma_scale, sigma_skew,
    pos_corr_model, discovery_max_offset).  HST: xmatch_params of the arguments, unchanged.  Moved out of run_cross_match
    so the run's key selection (bp3m_run._mf_select_run_key) builds the same set for every image telescope."""
    _jw = str(telescope).upper() == 'JWST'
    if _jw and pos_corr_model:
        # the learned GDC correction is an HST model: the BP3M loaders never apply it to JWST positions, so the JWST
        # cross-match neither applies it nor swaps in the tight solver plate priors it implies (2026-10-12)
        if verbose:
            print(f"  JWST: learned GDC correction {pos_corr_model} is HST-only — not applied; plate priors stay at the "
                  f"no-model widths")
        pos_corr_model = None
    if _jw and discovery_max_offset > JWST_DISCOVERY_MAX_OFFSET:
        if verbose:
            print(f"  JWST: 4P offset search capped at +-{JWST_DISCOVERY_MAX_OFFSET} px (Gaia-tied FGS headers; was {discovery_max_offset})")
        discovery_max_offset = JWST_DISCOVERY_MAX_OFFSET
    params_meta, prior_sigma_rot_deg, prior_sigma_scale, prior_sigma_skew = xmatch_params(
        hst_pix_floor=hst_pix_floor, min_matches=min_matches, zero_pm=zero_pm, max_mag_diff=max_mag_diff,
        scale_sweep=scale_sweep, discovery_max_offset=discovery_max_offset, use_resid_floor=use_resid_floor,
        prior_sigma_rot_deg=prior_sigma_rot_deg, prior_sigma_scale=prior_sigma_scale, prior_sigma_skew=prior_sigma_skew,
        init_resid_max=init_resid_max, pos_corr_model=pos_corr_model, verbose=verbose)
    if _jw:
        # JWST-only matching version (HST keys unaffected).  1 = (2026-10-12) saturated-core anchors, spike / wing
        # sources near saturated clusters dropped, AB - G gate, MIRI chance window, non-science frames skipped
        params_meta['jwst_xmatch_version'] = JWST_XMATCH_VERSION
    return params_meta, prior_sigma_rot_deg, prior_sigma_scale, prior_sigma_skew, pos_corr_model, discovery_max_offset


def run_cross_match(
    output_dir: Path,
    field_name: str,
    telescope: str = 'HST',
    im_type: str = '_flc',
    n_processes: int = 4,
    hst_pix_floor: float = 0.5,   # match the bp3m CLI default (--cross_match_pix_floor)
    min_matches: int = 3,
    zero_pm: bool = False,
    max_mag_diff: float = 3.0,
    scale_sweep: bool = False,
    discovery_max_offset: int = 50,
    use_resid_floor: bool = True,
    force_rematch: bool = False,
    image_id: str | None = None,
    restrict_to_obsids: list[str] | None = None,
    lib_dir: "Path | None" = None,
    run_qso_vetting: bool = False,
    force_validate: bool = False,
    prior_sigma_rot_deg: float | None = None,
    prior_sigma_scale: float | None = None,
    prior_sigma_skew: float | None = None,
    pos_corr_model: str | None = None,
    init_resid_max: float = 5.0,
    group_pass: bool = True,
    force_group_pass: bool = False,
    exposure_pass: bool = True,
) -> list[Path]:
    """
    Cross-match all PSF-fit HST catalogs in a field against Gaia.

    Cached results are always reused when the saved cross-match parameters match
    the current call.  Pass ``force_rematch=True`` to re-match regardless.

    Parameters
    ----------
    output_dir           : pipeline root directory
    field_name           : field subdirectory name
    telescope            : 'HST' (JWST planned)
    n_processes          : parallel workers
    hst_pix_floor        : minimum positional uncertainty floor (pixels)
    min_matches          : minimum seed matches required for 4P discovery
    zero_pm              : set all Gaia PMs to 0 (debugging)
    max_mag_diff         : maximum allowed magnitude difference for matching
    scale_sweep          : sweep over pixel scale during 4P discovery (slower)
    discovery_max_offset : half-width of the offset histogram search during 4P
                           discovery (pixels); default 50
    use_resid_floor      : if False, zero out the per-iteration empirical residual
                           covariance added to C_total during affine refinement
    force_rematch        : re-match even if matched_gaia.csv and matching params exist
    image_id             : process only this single observation ID
    group_pass           : Step 4c visit-group completion (bp3m.pipeline.xmatch_groups): failed and
                           sibling-inconsistent images are rematched from the header error their
                           visit siblings measured; complete members are left alone.  Groups whose
                           members and matches are unchanged since their last pass are skipped.
    force_group_pass     : redo Step 4c for every group even if unchanged

    Returns
    -------
    List of matched_gaia.csv paths
    """
    if telescope.upper() not in ('HST', 'JWST'):
        raise NotImplementedError(
            f"Cross-matching for telescope '{telescope}' is not implemented (HST, JWST).")
    if im_type is None:
        im_type = '_cal' if telescope.upper() == 'JWST' else '_flc'

    from gaia_cross_match.cross_match import load_gaia_data

    print("\n" + "─"*50)
    print(f"Step 4: Cross-matching {telescope.upper()} ↔ Gaia")
    print("─"*50)

    from bp3m import gaia_store as _gstore
    from . import trust_table as _tt
    _tt.mode()                 # 12-25 (audit review 59): BP3M_MATCH_TRUST is checked before any work or write
    _store_fp = None
    if _gstore.enabled():
        # 12-16 store1 (BP3M_GAIA_STORE=1): only the Gaia rows inside the matched images' subset discs (_gaia_subset_for_image)
        _f0 = _find_image_folders(output_dir, field_name, telescope=telescope, im_type=im_type)
        if image_id:
            _f0 = [f for f in _f0 if Path(f['root']).name == image_id]
        if restrict_to_obsids is not None:
            _f0 = [f for f in _f0 if Path(f['root']).name in set(restrict_to_obsids)]
        _store_fp = _gstore.images_footprint([f['flc'] for f in _f0], GAIA_SUBSET_MARGIN_ARCSEC) if _f0 else None
        if _store_fp is not None:
            print(f"  Gaia store footprint: {_store_fp.describe()} ({len(_f0)} images)")
    # The field Gaia table is loaded lazily (2026-10-12): a fully cached rerun only needs it if Step 4c
    # finds a changed visit group (47Tuc_JWST_dev: ~1 min of CSV parsing for nothing otherwise).
    _gaia_box: dict = {}

    def _gaia():
        if 'df' not in _gaia_box:
            _gaia_box['df'] = load_gaia_data(field_name, str(Path(output_dir)), store_footprint=_store_fp)
        if _gaia_box['df'] is None:
            raise RuntimeError("could not load Gaia catalogue")
        return _gaia_box['df']

    # d4k-jwst merge: loaded up front as on the d4k line (the DR4 2p field fill below needs the whole table)
    try:
        gaia_df = _gaia()
    except RuntimeError:
        print("  ERROR: could not load Gaia catalogue.")
        return []

    folders = _find_image_folders(output_dir, field_name,
                                   telescope=telescope, im_type=im_type)
    _tt_all = list(folders)    # every image of the field, before any selection (trust table: a part is not a field)
    if image_id:
        folders = [f for f in folders if Path(f['root']).name == image_id]

    if restrict_to_obsids is not None:
        keep = set(restrict_to_obsids)
        folders = [f for f in folders if Path(f['root']).name in keep]
        if not folders:
            print(f"  No image folders match the provided selection of {len(keep)} obs_ids.")
            return []
    folders = _test_order(folders, 'images', lambda f: f['root'])     # test tool (TW-2); unset: unchanged

    if not folders:
        print("  No image catalogs found to cross-match.")
        return []

    _n_det = _detach_hardlinked_outputs([Path(f['root']) for f in folders])
    if _n_det:
        print(f"  Detached {_n_det} hard-linked cross-match output file(s) (shared with a field copy) before rewriting")

    # 12-27: the telescope's common params come from ONE place (telescope_params), which the run's key selection uses too
    params_meta, prior_sigma_rot_deg, prior_sigma_scale, prior_sigma_skew, pos_corr_model, discovery_max_offset = telescope_params(
        telescope, hst_pix_floor=hst_pix_floor, min_matches=min_matches, zero_pm=zero_pm, max_mag_diff=max_mag_diff,
        scale_sweep=scale_sweep, discovery_max_offset=discovery_max_offset, use_resid_floor=use_resid_floor,
        prior_sigma_rot_deg=prior_sigma_rot_deg, prior_sigma_scale=prior_sigma_scale, prior_sigma_skew=prior_sigma_skew,
        init_resid_max=init_resid_max, pos_corr_model=pos_corr_model)
    # 11-29 (decision 9): this process reads / writes the files of THIS params set (keyed); the group pass and the
    # cross-image validation below follow the same selection
    from bp3m import match_files as _mfs
    if _mfs.mode() != 'params' or _mfs.params_common() != json.loads(json.dumps(params_meta, sort_keys=True, default=str)):
        _mfs.set_params(params_meta)
    _bt = _mfs.params_by_telescope()      # 12-27: a per-telescope selection of the run stays in step with this step's set
    if _bt is not None and _bt.get(telescope.upper()) != json.loads(json.dumps(params_meta, sort_keys=True, default=str)):
        _bt[telescope.upper()] = params_meta
        _mfs.set_params_by_telescope(_bt)
    _mfs.set_field_mode(_mfs.run_key(params_meta))

    # 12-05 fix 2 (DR4): the 2p propagation fill is computed ONCE from the whole field's q0_ref_ok rows (not per image subset)
    from gaia_cross_match.cross_match import field_fill_from_table, audit_fixes_on
    from gaia_cross_match import local_fill as _lf
    _lf_on = _lf.mode() == 'on'             # 12-28 BP3M_XMATCH_LOCAL_FILL: also the motions' errors are read, of the whole field
    _fill_df = gaia_df
    if _store_fp is not None and audit_fixes_on():
        # 12-16 store1: the fill is a WHOLE-field quantity: the columns it reads, from every row of the field (cheap)
        _fill_df = load_gaia_data(field_name, str(Path(output_dir)), store_columns=(
            'source_id', 'ra', 'dec', 'gmag', 'pmra', 'pmdec', 'parallax', 'q0_ref_ok', 'd4k_status')
            + (('pmra_error', 'pmdec_error') if _lf_on else ()))
        _field_fill = field_fill_from_table(_fill_df)
    else:
        _field_fill = field_fill_from_table(gaia_df) if audit_fixes_on() else None
    if _field_fill is not None:
        print(f"  2p propagation fill ({_field_fill['source']}, {_field_fill['method']}, n={_field_fill['n']}): "
              f"pm=({_field_fill['pmra']:+.2f},{_field_fill['pmdec']:+.2f}) +-{_field_fill.get('pm_sig', float('nan')):.2f} mas/yr  "
              f"plx={_field_fill['plx']:+.3f} +-{_field_fill.get('plx_sig', float('nan')):.2f} mas")
    if _lf_on:
        if _field_fill is None:
            raise RuntimeError(f"{_lf.ENV}=on needs a DR4 Gaia table with q0 columns (it replaces the whole-field value)")
        _field_fill = _lf.add_cells(_field_fill, _fill_df, [f['flc'] for f in folders])
        print(f"  local motion ({_lf.ENV}=on): {len(_field_fill['cells'])} of {_field_fill['n_cells']} sky cells near the images have a proven value of their own (cells by disc: {_lf.discs_used(_field_fill['cells'])})")
    del _fill_df

    def _group_pass():
        # HST: visit / guide-star / WCSNAME header keys.  JWST (2026-10-07): PROGRAM / OBSERVTN / VISIT /
        # GDSTARID — every detector of every dither of a visit is a sibling (bp3m.visit_groups), so the
        # NIRCam SW frames that see 0-3 Gaia stars are seeded from the LW / NIRISS frames of the same visit.
        if not group_pass:
            return 0
        from .xmatch_groups import run_group_pass
        _kw = {'hst_pix_floor': hst_pix_floor, 'min_matches': min_matches, 'zero_pm': zero_pm,
               'max_mag_diff': max_mag_diff, 'scale_sweep': scale_sweep,
               'discovery_max_offset': discovery_max_offset, 'use_resid_floor': use_resid_floor,
               'prior_sigma_rot_deg': prior_sigma_rot_deg, 'prior_sigma_scale': prior_sigma_scale,
               'prior_sigma_skew': prior_sigma_skew, 'init_resid_max': init_resid_max,
               'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None), 'field_fill': _field_fill,
               **({'telescope': 'JWST'} if telescope.upper() == 'JWST' else {})}      # d4k-jwst merge: HST kwargs unchanged
        print("\n  Step 4c: visit-group completion (sibling-seeded rematch of failed / inconsistent images)")
        # 11-29b: a failure is a HARD error (it was printed and the run went on without group completion: a silent
        # fallback).  The pass is skipped only when disabled explicitly (--no_xmatch_group_pass), which is recorded
        # (keyed status 'group_pass_enabled', run_config 'xmatch_group_pass').
        from . import xmatch_drift as _xd
        _n_drift = 0
        # merge 12-26: no drift pass for JWST (as on d4k-jwst-1213; HST condition unchanged) -- needs decision
        if _xd.enabled() and telescope.upper() != 'JWST':          # 12-22 (opt-in BP3M_XMATCH_DRIFT=1): images whose pointing drifted from the header position
            _n_drift = _xd.run_drift_pass(folders, gaia_df, _kw, lambda m: dict(params_meta, gdc_id=catalog_gdc_id(m.catalog)),
                                          n_processes=n_processes)[1]
        _n_changed = _n_drift + run_group_pass(
            folders, gaia_df, _kw,
            lambda m: dict(params_meta, gdc_id=catalog_gdc_id(m.catalog)), _lf.group_key(dict(params_meta), _field_fill),
            n_processes=n_processes, force=force_group_pass,
            cache_path=Path(output_dir) / field_name / telescope.upper() / 'visit_groups_cache.json')
        if telescope.upper() == 'JWST':
            # frames with no (or a demoted) Gaia solution: sibling-predicted transformation_prealign.csv so the
            # loader admits them with zero stars and the solver link prior determines their geometry
            from .xmatch_groups import write_jwst_sibling_prealign
            write_jwst_sibling_prealign(folders, log=print)
            if exposure_pass:
                # Step 4d (2026-10-23): exposure-level NIRCam alignment -- all SCAs of an exposure on the calibrated
                # focal plane (bp3m/data/nircam_sca_layout.csv), one pooled Gaia fit, written back per SCA in the
                # per-image schema (frames with a trusted >= 8-star solution keep it).
                from .xmatch_exposure import run_exposure_pass
                print("\n  Step 4d: exposure-level NIRCam alignment (calibrated SCA layout, pooled Gaia fit)")
                run_exposure_pass(folders, gaia_df, dict(params_meta), log=print, force=force_group_pass)
        return _n_changed

    def _trust_table(changed: bool):
        # 12-25 (trust wiring step 2, audit reviews 58, 59): the field's trust table.  BP3M_MATCH_TRUST=record (default):
        # NOTHING reads it, so a failure here is reported and does not stop the field.
        if telescope.upper() != 'HST':
            return
        from bp3m import match_files as _mft
        try:
            _r = _tt.refresh(Path(output_dir) / field_name / telescope.upper(), folders, params_meta, _mft.run_key(params_meta),
                             changed=changed, all_folders=_tt_all)
            print("  trust table (record only, nothing reads it): " + {
                'written': 'written', 'kept': 'present and current', 'absent': 'none, and none built on this all-cached run',
                'partial': 'NOT written: this run matched a part of the field'}[_r])
        except Exception as _te:
            print(f"  WARNING: trust table NOT written ({type(_te).__name__}: {_te}); BP3M_MATCH_TRUST=record, nothing reads it")

    def _finalize():
        # 11-29b: the cross-match step of this key is complete for every image: finalize its keyed status files
        from bp3m import match_files as _mff
        n = sum(_mff.finalize(Path(f['root']), dict(params_meta, gdc_id=catalog_gdc_id(f['catalog'])), group_pass)
                for f in folders)
        if n:
            print(f"  {n} keyed cross-match status file(s) finalized (group pass {'on' if group_pass else 'OFF (disabled)'})")
        if not group_pass:
            print("  WARNING: visit-group completion DISABLED (--no_xmatch_group_pass): recorded in the keyed status files")

    from tqdm import tqdm
    # 12-29 (audit review 384 item 1): a run that may only refit named images (BP3M_INDV_ALLOWED) reads the matches; it makes none
    from bp3m.run_provenance import matches_read_only as _mro
    _read_only = _mro()
    work = []; _xm_errors = []
    skipped = []
    skipped_nophot = []
    skipped_nonsci = []
    flagged_trailed: dict = {}
    _lf_redo, _lf_special = [], []
    for hst in tqdm(folders, desc="  Checking cross-match cache", unit="img",
                    dynamic_ncols=True):
        root = Path(hst['root'])
        name = root.name
        # per-image key: which distortion table produced this catalogue
        params_meta_img = dict(params_meta, gdc_id=catalog_gdc_id(hst['catalog']))

        if not force_rematch:
            action, reason = _xmatch_cache_status(
                root, dict(params_meta_img, gdc_changed=catalog_gdc_changed(hst['catalog'])))
            if action == 'skip' and _lf_on:          # 12-28: a cached match made with the field's motion where a local one is proven
                from bp3m import match_files as _mfl, marked as _mkl
                _what, _txt = _lf.redo_reason(_mfl.resolve(root, params_meta_img)['status_rec'], hst['flc'], _field_fill, _mkl.is_marked(root))
                if _what == 'redo':
                    action, reason = 'run', _txt; _lf_redo.append(name)
                elif _what == 'special':
                    _lf_special.append(name)
            if action == 'skip':
                skipped.append(name)
                continue
            # BP3M_REQUIRE_CACHED=1 (2026-10-28): never silently rewrite an existing match during a re-alignment.
            # 11-29 (decision 9): matching into NEW keyed files is allowed; only an existing file OF THIS KEY would be
            # rewritten in place (failed-retry / unreadable status)
            from bp3m import match_files as _mf
            _kt = _mf.keyed_target(root, params_meta_img)
            _seeded = __import__('bp3m.pipeline.xmatch_seed_retry', fromlist=['is_seeded']).is_seeded(name) and 'seeded retry' in reason
            if os.environ.get('BP3M_REQUIRE_CACHED') == '1' and (_kt['matched'].exists() or _kt['status'].exists()) and not _seeded:
                raise RuntimeError(f"BP3M_REQUIRE_CACHED: {name} would be re-matched ({reason}) -- refusing to rewrite "
                                   f"{_kt['matched'].name}")

        if _read_only:                    # reached only by an image whose match is not simply reused; nothing is written yet
            raise SystemExit(f"BP3M_INDV_ALLOWED: {name} would be matched in this run ({reason if not force_rematch else 'force_rematch'}), "
                             f"which may only refit named images from the existing matches; nothing was matched")

        # JWST non-science exposures (target acquisition, coronagraph / weak-lens / grism pupils): recorded as
        # skipped with the reason, as the download step's failed-observation manifest does
        if telescope.upper() == 'JWST':
            try:
                from astropy.io import fits as _fits
                from .download_hst import _nonscience_reason_jwst
                _ns = _nonscience_reason_jwst(_fits.getheader(hst['flc'], 0))
            except Exception:
                _ns = None
            if _ns:      # d4k-jwst merge: keyed status only; earlier (legacy) files are never deleted
                _write_xmatch_status(root, 'skipped', params_meta_img, reason=_ns)
                skipped_nonsci.append(f"{name} ({_ns})")
                continue

        # Skip images without photometric calibration — their mag column is all
        # NaN so they cannot contribute to magnitude-based cross-matching.
        if not _has_mag_calibration(Path(hst['catalog'])):
            _write_xmatch_status(root, 'skipped', params_meta_img,
                                  reason='no photometric calibration (PHOTFLAM/EXPTIME missing)')
            skipped_nophot.append(name)
            continue

        # Possibly trailed exposures are FLAGGED, not skipped (user 2026-10-02): the metric also fires on
        # catalogues dominated by streaks / cosmic rays (NGC_288 j9l929e0q, whose v3 match was real),
        # and the chance-coincidence test already rejects the chance-pair solutions trailing produces.
        from .image_quality import image_quality as _iq
        _q = _iq(hst['flc'], hst['catalog'])
        if _q.get('trailed'):
            flagged_trailed[name] = {k: _q.get(k) for k in ('trailed', 'axis_ratio', 'pa_coherence', 'pa_deg', 'n_sources')}

        work.append((hst, None, {     # Gaia table filled in below (lazy load)
            'hst_pix_floor':        hst_pix_floor,
            'min_matches':          min_matches,
            'zero_pm':              zero_pm,
            'max_mag_diff':         max_mag_diff,
            'scale_sweep':          scale_sweep,
            'discovery_max_offset': discovery_max_offset,
            'use_resid_floor':      use_resid_floor,
            'params_meta':          params_meta_img,
            'prior_sigma_rot_deg':  prior_sigma_rot_deg,
            'prior_sigma_scale':    prior_sigma_scale,
            'prior_sigma_skew':     prior_sigma_skew,
            'init_resid_max':       init_resid_max,
            'pos_corr_model':       (str(pos_corr_model) if pos_corr_model else None),
            'field_fill':           _field_fill,
            **({'telescope': 'JWST'} if telescope.upper() == 'JWST' else {}),   # d4k-jwst merge: HST kwargs unchanged
        }))

    if _lf_redo:
        print(f"  local motion: {len(_lf_redo)} image(s) matched with the field motion are matched again: {' '.join(_lf_redo[:20])}{' ...' if len(_lf_redo) > 20 else ''}")
    if _lf_special:
        print(f"  WARNING: local motion: {len(_lf_special)} image(s) placed by a special search keep their match made with the field motion: {' '.join(_lf_special)}")
    if skipped:
        print(f"  {len(skipped)} image(s) already matched — skipping.")
    if skipped_nophot:
        print(f"  {len(skipped_nophot)} image(s) skipped — no photometric calibration (PHOTFLAM missing): "
              f"{', '.join(skipped_nophot)}")
    if skipped_nonsci:
        print(f"  {len(skipped_nonsci)} JWST non-science image(s) skipped: {', '.join(skipped_nonsci)}")
    if flagged_trailed:
        print(f"  {len(flagged_trailed)} image(s) look trailed (image_quality.json) — matched anyway, flagged in "
              f"xmatch_status.json: {', '.join(flagged_trailed)}")
    if not work:
        print("  All cross-matches up to date.")
        if _read_only:
            print("  BP3M_INDV_ALLOWED: matches are only read: no visit-group pass, no drift search, no status file finalized, "
                  "no trust table")
        _n_grp = 0 if _read_only else _group_pass()
        if not _read_only:
            _finalize()
        # 12-25: on this all-cached path the group pass and the drift search can still change status files (audit review
        # 59): the table is rebuilt when they did, or when an existing table is stale by content.  Without a table and
        # without a change none is built (it would read every header, and every matched file of status files older than
        # 12-24, on each run); tables of existing fields are built once by a job.
        if not _read_only:
            _trust_table(changed=_n_grp > 0)
        _validate_catalog_if_needed(field_name, output_dir,
                                    force=force_rematch or force_validate or _n_grp > 0)
        existing = [_matched_for(f, params_meta) for f in folders]
        # Still run QSO vetting if the anchors file is missing
        if run_qso_vetting:
            _anchor = Path(output_dir) / field_name / _gaia_subdir() / f"{field_name}_qso_anchors{__import__('bp3m.pipeline.qso_vetting', fromlist=['anchors_tag']).anchors_tag()}.csv"
            if not _anchor.exists():
                try:
                    from .qso_vetting import vet_qso_candidates
                    print("\n" + "─" * 50)
                    print("Step 4b: QSO anchor vetting")
                    print("─" * 50)
                    vet_qso_candidates(
                        field_name=field_name,
                        output_dir=output_dir,
                        lib_dir=lib_dir,
                    )
                except Exception as _qexc:
                    print(f"  WARNING: QSO vetting failed — {_qexc}")
        return [p for p in existing if p.exists()]

    try:
        gaia_df = _gaia()
    except RuntimeError:
        print("  ERROR: could not load Gaia catalogue.")
        return []
    work = [(w[0], gaia_df, w[2]) for w in work]
    print(f"  Gaia stars:  {len(gaia_df)}")
    print(f"  Images to process: {len(work)}")
    _cmd = (
        f"gaia_cross_match --target {field_name} --data-dir {output_dir}"
        f" --hst-pix-floor {hst_pix_floor}"
        f" --min-matches {min_matches}"
        f" --max-mag-diff {max_mag_diff}"
        + (" --zero-gaia-pm" if zero_pm else "")
        + (" --scale-sweep"  if scale_sweep else "")
    )
    print(f"  gaia_cross_match command (per image):\n    {_cmd}")

    results = []
    if n_processes > 1 and len(work) > 1:
        import multiprocessing as _mp
        # Each task carries only the Gaia rows near its image (user 2026-10-07): the per-worker copy of the
        # full field catalogue (7e6 rows for the bulge / M22 fields) was the memory hog of the lanes.
        _tree = gaia_unit_tree(gaia_df)
        if _ramfix_on():          # 12-16 ramfix2 (fix 4c): only the counts now; each subset is rebuilt at its submission
            _subs = None
            _ns = np.array([len(_gaia_subset_for_image(w[0]['flc'], gaia_df, tree=_tree)) for w in work])
        else:
            _subs = [_gaia_subset_for_image(w[0]['flc'], gaia_df, tree=_tree) for w in work]
            _ns = np.array([len(x) for x in _subs])
        print(f"  Gaia rows per image task: median {int(np.median(_ns))}, max {int(_ns.max())} (of {len(gaia_df)})")
        _gaia_cache = (Path(output_dir) / field_name / _gaia_subdir()
                       / ".xmatch_gaia_worker_cache.pkl")
        gaia_df.to_pickle(_gaia_cache)      # fallback only (empty-subset tasks reload the full table)
        try:
            # NOTE: no max_tasks_per_child — mid-pool worker respawn under
            # forkserver deadlocks at exactly n_workers x 25 tasks (observed
            # at image 400 with 16 processes, repeatedly).  Memory is
            # recycled by rebuilding the whole pool every _BATCH images
            # instead; worker turnover only happens at executor construction.
            _BATCH = 300
            for _b0 in range(0, len(work), _BATCH):
                _batch = work[_b0:_b0 + _BATCH]
                with ProcessPoolExecutor(
                        max_workers=min(n_processes, len(_batch)),
                        mp_context=_mp.get_context("forkserver"),
                        initializer=_pool_init,
                        initargs=(str(_gaia_cache),)) as ex:
                    if _subs is None:
                        _pairs = bounded_as_completed(
                            ex, _batch, lambda e, w: e.submit(_match_one, (w[0], _gaia_subset_for_image(w[0]['flc'], gaia_df, tree=_tree), w[2])),
                            2 * min(n_processes, len(_batch)))
                    else:
                        futures = {ex.submit(_match_one, (w[0], _subs[_b0 + _k], w[2])): w
                                   for _k, w in enumerate(_batch)}
                        _pairs = ((futures[f], f) for f in as_completed(futures))
                    for _wk, fut in _pairs:
                        name, n, err = fut.result()
                        # 11-29b: the worker wrote this image's keyed files: they are THIS run's (rewritable later in it)
                        from bp3m import match_files as _mfc
                        _mfc.mark_image_created(Path(_wk[0]['root']), _wk[2]['params_meta'])
                        if err:
                            print(f"  ERROR {name}: {err}"); _xm_errors.append((name, err))
                        else:
                            print(f"  {name}: {n} matches")
                            results.append(_matched_for(next(f for f in folders if Path(f['root']).name == name),
                                                        params_meta))
        finally:
            try:
                _gaia_cache.unlink()
            except OSError:
                pass
    else:
        for w in tqdm(work, desc="  Cross-matching", unit="img",
                      dynamic_ncols=True):
            name, n, err = _match_one(w)
            if err:
                print(f"  ERROR {name}: {err}"); _xm_errors.append((name, err))
            else:
                print(f"  {name}: {n} matches")
                results.append(_matched_for(next(f for f in folders if Path(f['root']).name == name), params_meta))

    _group_pass()
    _annotate_image_quality(folders, flagged_trailed, params_meta)
    _finalize()
    if _xm_errors:   # 12-04: code errors stop the field (the other images' results are kept; errored ones re-run next time)
        raise RuntimeError(f"cross-match code error in {len(_xm_errors)} image(s): "
                           + '; '.join(f'{n}: {e}' for n, e in _xm_errors[:5]))

    _trust_table(changed=True)

    # Run cross-image validation — always forced after any fresh matching.
    print("\n  Running cross-image validation...")
    _validate_catalog_if_needed(field_name, output_dir, force=True)

    # Include previously-cached successful results in the return list.
    # Exclude images flagged as skipped (no photometric calibration) or failed.
    from bp3m import match_files as _mf
    for hst in folders:
        root = Path(hst['root'])
        p = _matched_for(hst, params_meta)
        if p not in results and p.exists():
            # Don't include results from no-photflam skips even if a stale
            # matched_gaia.csv somehow exists from an older run.
            status_path = _mf.resolve(root, params_meta)['status']
            if status_path.exists():
                try:
                    st = json.loads(status_path.read_text()).get('status', 'success')
                    if st == 'skipped':
                        continue
                except Exception:
                    pass
            results.append(p)

    print(f"  Cross-match complete: {len(results)}/{len(folders)} available.")

    # ── QSO anchor vetting (Quaia + MILLIQUAS + astrometric cut) ─────────────
    if run_qso_vetting:
        try:
            from .qso_vetting import vet_qso_candidates
            print("\n" + "─" * 50)
            print("Step 4b: QSO anchor vetting")
            print("─" * 50)
            vet_qso_candidates(
                field_name=field_name,
                output_dir=output_dir,
                lib_dir=lib_dir,
            )
        except Exception as _qexc:
            print(f"  WARNING: QSO vetting failed — {_qexc}")
    else:
        print("  QSO vetting skipped (--no_qso_anchors)")

    return results
