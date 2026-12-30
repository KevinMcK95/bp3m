"""May a stored single-image fit be used again by this run?  (12-29; before, a function inside bp3m_run.py)

stale(cfg, fit_dir, run) returns '' (use it again) or the reason, which names the setting.  Three cases were wrong before:
  * the Gaia model was compared as TEXT with the full path of the field-mode file, so a moved folder, or a fit made with an
    extended copy (<stem>_ext<N>.npz) of the run's file, counted as another model.  Now such a file is accepted when it is the
    same file by name, or one of the same family whose rows for THIS fit's stars are byte-identical (modes_family_equivalent);
  * in a field with a JWST folder the run's position floor is one number per telescope and the stored fit's may be one number (or
    the reverse): every HST fit counted as old.  Now the floor of the image's own telescope is compared;
  * the reason was not printed.
Nothing else is accepted that was refused before."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ID_COLUMNS = ('gaia_source_id', 'source_id', 'Gaia_id')


_NOTED = set()


def _note(text):
    if text not in _NOTED:
        _NOTED.add(text); print(text, flush=True)


def _model_reason(cfg, fit_dir, run_spec):
    from bp3m.gaia_model import parse_recorded
    a = parse_recorded(cfg.get('gaia_model')).spec
    if a == run_spec:
        return ''
    ra, rb = re.fullmatch(r'(.*;modes=)(.+)', a), re.fullmatch(r'(.*;modes=)(.+)', run_spec)
    if not ra or not rb or ra[1] != rb[1]:
        return 'gaia_model'
    fa, fb = Path(ra[2]), Path(rb[2])
    if fa.name == fb.name:                     # the name holds the key of package, tables, centre and footprints; an extended copy's
        if re.search(r'_ext\d+$', fa.stem):                                                                         # does not
            return 'gaia_model (extended mode file in another folder)'
        if fa.exists():                        # audit review 404 item 3b: both there: the recorded hashes of the content decide
            ha, hb = (json.loads(Path(str(f) + '.json').read_text()).get('sha256') for f in (fa, fb))
            return '' if ha and ha == hb else 'gaia_model (same name, other content)'
        _note(f'  stored fits: Gaia mode file accepted by its name, the recorded path is gone: {fa}')
        return ''
    from bp3m.gaia_d4k import modes_family_equivalent
    p = Path(fit_dir) / 'stellar_astrometry.csv'
    with open(p, newline='') as f:
        r = csv.reader(f); h = next(r); k = [c for c in ID_COLUMNS if c in h]
        if not k:
            return 'gaia_model (no star ids in the stored fit)'
        i = h.index(k[0]); raw = [x[i] for x in r]
    if not all(re.fullmatch(r'-?\d+', x) for x in raw):      # audit review 404 item 3a: never compare only a part of the stars
        return 'gaia_model (a star id of the stored fit is not a whole number)'
    ids = [int(x) for x in raw]
    if not ids:
        return 'gaia_model (no star ids in the stored fit)'
    ok, why, _ = modes_family_equivalent(fb.parent / fa.name, fb, ids)      # both beside the run's file
    return '' if ok else f'gaia_model ({why})'


def _floor_of(rec, cfg):
    """The floor(s) of the stored fit's own telescope(s) in `rec` (one number, or one per telescope); None when one is missing."""
    from bp3m.hst_noise import floor_of_telescope
    from bp3m.pipeline.run_alignment import telescopes_of_image_names
    v = [floor_of_telescope(rec, t) for t in (sorted(telescopes_of_image_names(cfg.get('image_names') or [])) or ['HST'])]
    return None if any(x is None for x in v) else v


def _kw_reason(cfg, run_kw, run_sha):
    if cfg['indv_run_kw_sha'] == run_sha:
        return ''
    old = cfg.get('indv_run_kw')
    if not isinstance(old, dict) or hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != cfg['indv_run_kw_sha']:
        return 'indv_run_kw_sha (settings not recorded)'
    d = [k for k in sorted(set(old) | set(run_kw)) if k not in old or k not in run_kw or old[k] != run_kw[k]]
    if 'pos_err_floor' in d and _floor_of(old.get('pos_err_floor'), cfg) is not None \
            and _floor_of(old['pos_err_floor'], cfg) == _floor_of(run_kw.get('pos_err_floor'), cfg):
        d.remove('pos_err_floor')
    return ', '.join(d)


def stale(cfg, fit_dir, run):
    """run: release, matched_gaia_md5, gdc_id, gdc_file, gaia_spec, gaia_csv_md5, gaia_package_key, align_switches, kw, kw_sha, params,
    and cli (pos_corr_table, exclude_2p_from_alignment, prior widths) for fits stored before 11-28, which hold no kw_sha."""
    from bp3m.gaia_release import recorded
    from bp3m.run_provenance import recorded_align_switches
    if recorded(cfg) != run['release']:
        return 'gaia_release'                  # 12-02: a fit on another Gaia release is never reused
    if run['matched_gaia_md5'] is None or cfg.get('matched_gaia_md5') != run['matched_gaia_md5']:
        return 'matched_gaia_md5'
    # GDC table changed under the catalogue (bp3m-fix-gdc) -> refit.  A record from before the tag existed is accepted only when the
    # catalogue was NOT re-corrected (a new cross-match can give a byte-identical matched_gaia.csv, so the md5 does not catch it).
    if 'gdc_id' in cfg:
        if cfg['gdc_id'] != run['gdc_id']:
            return 'gdc_id'
    elif 'OFFICIAL' in str(run['gdc_file'] or ''):
        return 'gdc_id'
    why = _model_reason(cfg, fit_dir, run['gaia_spec'])
    if why:
        return why
    if cfg.get('gaia_csv_md5') is not None and cfg['gaia_csv_md5'] != run['gaia_csv_md5']:
        return 'gaia_csv_md5'
    if cfg.get('gaia_package_key') != run['gaia_package_key']:
        return 'gaia_package_key'
    if recorded_align_switches(cfg) != run['align_switches']:
        return 'align_switches'                # 12-24 (audit review 37); no record = the old values
    from bp3m.orbit_table import recorded_reason
    if recorded_reason(cfg, cfg.get('pos_corr_model')):
        return 'orbit values of the distortion model'      # 12-30 (audit review 500 item 4)
    if 'indv_run_kw_sha' in cfg:
        why = _kw_reason(cfg, run['kw'], run['kw_sha'])
        if why:
            return why
    else:
        cli = run['cli']; h = cfg.get('prior_hyperparams_cli')
        if cli['pos_corr_table'] or cli['exclude_2p_from_alignment']:
            return 'pos_corr_table / exclude_2p_from_alignment'
        for k in ('sigma_rot_deg', 'sigma_scale', 'sigma_pointing_mas', 'sigma_chip_px', 'sigma_skew'):
            if cli[k] is not None and (h is None or h.get(k) != cli[k]):
                return k
    for k, v in run['params'].items():         # 11-28: a fit written before 'hst_sibling_prior' was recorded ran without it
        rec = cfg.get(k, False if k == 'hst_sibling_prior' else None)
        if k == 'pos_err_floor' and rec is not None:
            f = _floor_of(rec, cfg)
            if f is None or f != _floor_of(v, cfg):
                return k
        elif rec != v:
            return k
    return ''


def cached(names, root, run_of, log=print):
    """The images of `names` whose stored fit below `root` can be used again; the reasons of the others are printed, counted."""
    out, no = [], Counter()
    for n in names:
        d = Path(root) / n
        if not ((d / 'run_config.json').exists() and (d / 'stellar_astrometry.csv').exists()):
            no['no stored fit'] += 1; continue
        try:
            cfg = json.loads((d / 'run_config.json').read_text())
        except Exception:
            no['run_config.json not readable'] += 1; continue
        try:
            why = stale(cfg, d, run_of(n))
        except Exception as e:                 # audit review 404 item 3c: a damaged file = not usable, with the reason
            why = f'could not be compared ({type(e).__name__}: {str(e)[:80]})'
        if why:
            no[why] += 1
        else:
            out.append(n)
    if no:
        log('  stored fits not used again: ' + '; '.join(f'{k}: {v}' for k, v in no.most_common()))
    return out
