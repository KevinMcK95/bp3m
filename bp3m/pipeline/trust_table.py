"""Per-field trust table of the accepted HST-Gaia matches (12-25; trust wiring step 2, audit reviews 58 and R183).

After the matching step of a field (group pass and finalisation done) the inputs of bp3m.match_trust.judge_field are
collected for EVERY accepted image of the field and the table is written whole:

    <field>/HST/match_trust_<run key>.json     {'meta': {...}, 'images': {image: {...inputs..., ...result...}}}

It is never updated image by image, holds no time stamp and is written with sorted keys, so it is the same bit for bit
whatever order the images were processed in.  Nothing here changes a match, a status file or a fit.

Switch BP3M_MATCH_TRUST: 'record' (DEFAULT) = the table is written and NOTHING reads it; 'on' = consumers use it
(not built yet: asking for it is an error, so that nobody believes it is in force).

Staleness is judged by CONTENT (meta.digest = sha256 over the sorted (image, sha256 of its status file) pairs and the
run key), not by file times: read_table(..., check=True) recomputes it and raises on a missing table, another run key,
or any status file changed, added or removed.

Inputs (definitions fixed here so that they equal the offline tables the audit checked, TRUST/dmarks_trust2.py):
  visit   = first 6 characters of the exposure name;  camera = its first character
  wcs     = WCSNAME of extension 1;  t = EXPSTART
  sx, sy  = displacement of the image centre by the match, px: A dx + B dy + xt_o - x_cen (dx = x_cen - xs_o), same in y
  n       = n_matched of the status;  brightness / n_gaia_pm / br_offset = the abs_brightness record of the status
            (verdict, n_gaia_pm, diff); a status written before 12-24 has none and is judged now from its matched file
  placed  = from the status's 'origin' record (12-25).  Older status files have none; then DERIVED: group-pass note with
            result 'accepted', or a seeded-retry note -> True; 12-28: a later round that only confirms the match overwrites that note, so the match log is read
            too: an attempt 'failed / suspect: seeded from N sibling(s)' -> True; log missing -> None; a group-pass note
            otherwise -> False; no note -> None (unknown, which match_trust treats as placed).  'placed_source' says which:
            'origin' | 'derived' | 'log' | 'unknown'."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ENV = 'BP3M_MATCH_TRUST'
TABLE_VERSION = 2          # 2 (12-28): 'placed' of older matches read from the match log


def mode() -> str:
    v = (os.environ.get(ENV) or 'record').strip().lower()
    if v not in ('record', 'on'):
        raise ValueError(f"{ENV}={v!r}: 'record' or 'on'")
    if v == 'on':
        raise NotImplementedError(f"{ENV}=on: the consumers of the trust table are not built yet (trust wiring step 3)")
    return v


def table_path(hst_dir, run_key: str) -> Path:
    return Path(hst_dir) / f'match_trust_{run_key}.json'


# header line of a group-pass attempt in the match log (pipeline/xmatch_groups.py, 'reason')
_SEEDED = re.compile(r'visit-group completion[^\n]*\((?:failed|suspect): seeded from \d+ sibling')


def placed_of(status: dict, log=None):
    """(placed, source) from a status record and, for a record without 'origin', the image's match log; see the module text."""
    from bp3m import match_trust as MT
    if isinstance(status.get('origin'), dict):
        return bool(MT.origin_placed(status['origin'])), 'origin'
    gp = status.get('group_pass')
    if (isinstance(gp, dict) and str(gp.get('result', '')) == 'accepted') or status.get('seed_retry'):
        return True, 'derived'
    if log is not None:
        try:
            text = Path(log).read_text(errors='replace')
        except OSError:
            return None, 'unknown'
        if _SEEDED.search(text):
            return True, 'log'
    if isinstance(gp, dict):
        return False, 'derived'
    return None, 'unknown'


def shift_of(transformation_csv):
    """(sx, sy) px from a transformation file; (nan, nan) if it cannot be read or lacks a value."""
    try:
        import pandas as pd
        t = pd.read_csv(str(transformation_csv)).set_index('parameter')['value'].astype(float)
        dx, dy = t['x_cen'] - t['xs_o'], t['y_cen'] - t['ys_o']
        return float(t['A'] * dx + t['B'] * dy + t['xt_o'] - t['x_cen']), float(t['C'] * dx + t['D'] * dy + t['yt_o'] - t['y_cen'])
    except Exception:
        return float('nan'), float('nan')


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest_of(pairs, run_key: str) -> str:
    """sha256 over the run key and the sorted (image, status sha) pairs."""
    return hashlib.sha256(json.dumps([str(run_key), sorted((str(a), str(b)) for a, b in pairs)]).encode()).hexdigest()


def _header(flc):
    from astropy.io import fits
    with fits.open(str(flc), memmap=True) as h:
        return str(h[1].header.get('WCSNAME', '') or ''), float(h[0].header.get('EXPSTART', np.nan))


def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def collect(folders, params_meta) -> tuple:
    """(rows, pairs): one input row per ACCEPTED image of the field for this run's key, and (image, status sha) of every
    image that has a status file for the key (accepted or not: a failure that becomes a success must change the digest)."""
    from bp3m import match_files as _mf, abs_brightness as _ab
    rows, pairs = [], []
    _mf.invalidate()                       # the status files are read fresh, once
    for f in sorted(folders, key=lambda q: Path(q['root']).name):
        root = Path(f['root']); name = root.name
        r = _mf.resolve(root, params_meta)
        st = r.get('status_rec')
        if st is None or not Path(r['status']).exists():
            continue
        pairs.append((name, _sha(r['status'])))
        if st.get('status') != 'success':
            continue
        sx, sy = shift_of(r['transformation'])
        herr = None
        try:
            wcs, t = _header(f['flc'])
        except Exception as e:      # audit review 59: no text that two images could share; the rule gives 'unchecked'
            wcs, t, herr = None, float('nan'), type(e).__name__
        if herr is None and not str(wcs).strip():      # an empty name is no name: two such images must not vouch for each other
            wcs, herr = None, 'empty WCSNAME'       # (0 of 67,230 accepted images on 12-25)
        ab = st.get('abs_brightness'); ab_src = 'status'
        if not isinstance(ab, dict):
            ab = _ab.judge_files(r['matched'], f['flc']); ab_src = 'judged now'
        placed, psrc = placed_of(st, root / f"processing_log_xmatch_{r['key']}.txt")
        rows.append(dict(image=name, visit=name[:6], camera=name[:1], wcs=wcs, sx=_num(sx), sy=_num(sy), n=int(st.get('n_matched') or 0),
                         n_gaia_pm=int(ab.get('n_gaia_pm') or 0), brightness=str(ab.get('verdict')), br_offset=_num(ab.get('diff')),
                         t=_num(t), placed=placed, placed_source=psrc, brightness_source=ab_src, status_key=str(r['key']),
                         origin=st.get('origin'), header_error=herr))
    return rows, pairs


def judge_rows(rows) -> dict:
    """{image: row + result}; the rule's own inputs get NaN where the table stores null."""
    from bp3m import match_trust as MT
    def _in(r):
        q = dict(r)
        for k in ('sx', 'sy', 't', 'br_offset'):
            q[k] = float('nan') if q.get(k) is None else float(q[k])
        return q
    res = MT.judge_field([_in(r) for r in rows])
    out = {}
    for r in rows:
        j = res[r['image']]; u = MT.usable(j)
        out[r['image']] = dict(r, state=j['state'], basis=j['basis'], label=j['label'], why=j['why'], n_ref=int(j['n_ref']),
                               d_ref=_num(j['d_ref']), shift=_num(j['shift']), usable=u)
    return out


def brightness_table_in_effect() -> dict:
    """The brightness reference table a 'judged now' verdict would use: the frozen table of the package, or the file
    BP3M_ABS_BRIGHTNESS_REF names (audit review 61: then its path and checksum, never the frozen version's name)."""
    from bp3m import abs_brightness as _ab
    p = os.environ.get('BP3M_ABS_BRIGHTNESS_REF')
    if not p:
        return {'version': _ab.TABLE_VERSION, 'path': 'default', 'sha256': _ab.TABLE_SHA256}
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return {'version': (_ab.TABLE_VERSION if h == _ab.TABLE_SHA256 else 'not the frozen table'), 'path': str(p), 'sha256': h}


def build(folders, params_meta, run_key: str) -> dict:
    from bp3m import match_trust as MT
    rows, pairs = collect(folders, params_meta)
    images = judge_rows(rows)
    states = {}
    for v in images.values():
        states[v['state']] = states.get(v['state'], 0) + 1
    meta = dict(table_version=TABLE_VERSION, run_key=str(run_key), brightness_table=brightness_table_in_effect(), digest=digest_of(pairs, run_key), n_status=len(pairs),
                n_accepted=len(rows), states=states, mode='record',
                constants={k: getattr(MT, k) for k in ('GAIA_HEADER_PX', 'MANY_STARS', 'SIBLING_PX', 'REF_MIN_PM', 'MANY_MATCHES',
                                                       'LINE_MIN_REF', 'LINE_MIN_SPAN', 'LINE_PERP_PX', 'LINE_STEP_FACTOR',
                                                       'REL_BRIGHT_MAG', 'REL_BRIGHT_MIN_REF')})
    return {'meta': meta, 'images': images}


def accepted_outside(all_folders, folders, params_meta) -> list:
    """Names of the images of the field that are NOT in `folders` but have an accepted match for this key.  Not empty:
    `folders` is a part of the field (an image list, a tile) and a table from it would lack reference images."""
    from bp3m import match_files as _mf
    inside = {Path(f['root']).name for f in folders}; out = []; _mf.invalidate()
    for f in all_folders:
        root = Path(f['root'])
        if root.name in inside:
            continue
        st = _mf.resolve(root, params_meta).get('status_rec')
        if st is not None and st.get('status') == 'success':
            out.append(root.name)
    return sorted(out)


def refresh(hst_dir, folders, params_meta, run_key: str, changed: bool, all_folders=None) -> str:
    """After a matching step.  'partial': `folders` is a part of the field, nothing written (the field's table, if any,
    is left as it is and is then stale by content).  'written': the step changed something, or the existing table was
    stale.  'kept': table present and current.  'absent': nothing changed and there is no table (tables of existing
    fields are built once by a job, not on every run)."""
    if all_folders is not None and accepted_outside(all_folders, folders, params_meta):
        return 'partial'
    p = table_path(hst_dir, run_key)
    if not changed:
        if not p.exists():
            return 'absent'
        try:
            read_table(hst_dir, folders, params_meta, run_key, check=True)
            return 'kept'
        except Exception:          # stale, or a damaged file (audit review 60): rebuilt
            pass
    write(hst_dir, folders, params_meta, run_key)
    return 'written'


def write(hst_dir, folders, params_meta, run_key: str, all_folders=None) -> Path:
    """Build and write the table (temporary name, then rename).  Returns its path.  all_folders given: refuses a part
    of the field."""
    if all_folders is not None:
        _out = accepted_outside(all_folders, folders, params_meta)
        if _out:
            raise RuntimeError(f'trust table: the selection is a part of the field ({len(_out)} accepted image(s) outside it, '
                               f'e.g. {_out[:3]}); not written')
    tab = build(folders, params_meta, run_key)
    p = table_path(hst_dir, run_key); tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(tab, indent=1, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, p)
    return p


def read_table(hst_dir, folders, params_meta, run_key: str, check: bool = True) -> dict:
    """The table of this run key.  check=True: error if it is missing, belongs to another key, or its digest differs
    from the status files on disk now (one changed, added or removed)."""
    p = table_path(hst_dir, run_key)
    if not p.exists():
        raise RuntimeError(f'trust table missing: {p}')
    tab = json.loads(p.read_text())
    if tab.get('meta', {}).get('run_key') != str(run_key):
        raise RuntimeError(f"trust table {p}: written for run key {tab.get('meta', {}).get('run_key')!r}, not {run_key!r}")
    if check:
        _, pairs = collect_pairs(folders, params_meta)
        d = digest_of(pairs, run_key)
        if d != tab['meta'].get('digest'):
            raise RuntimeError(f"trust table {p} is STALE: the status files of the field changed since it was written "
                               f"({len(pairs)} status files now, {tab['meta'].get('n_status')} then)")
    return tab


def collect_pairs(folders, params_meta) -> tuple:
    """(None, pairs) without reading headers or matched files (the staleness check)."""
    from bp3m import match_files as _mf
    pairs = []; _mf.invalidate()
    for f in folders:
        root = Path(f['root'])
        r = _mf.resolve(root, params_meta)
        if r.get('status_rec') is not None and Path(r['status']).exists():
            pairs.append((root.name, _sha(r['status'])))
    return None, pairs
