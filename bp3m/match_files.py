"""Keyed HST x Gaia cross-match files (user decision 9, 11-29).

The per-image cross-match products are keyed by the FULL cross-match parameter set (the cache key of
bp3m.pipeline.cross_match.xmatch_params + the catalogue's gdc_id; pos_corr_model is part of it):

    matched_gaia_<key>.csv   transformation_<key>.csv   xmatch_status_<key>.json   source_quality_<key>.csv

A cross-match NEVER overwrites a file of another key.  A run reads the files of its own key; if they do not exist it
re-matches into new keyed files (allowed under BP3M_REQUIRE_CACHED=1: nothing existing is rewritten; an in-place
rewrite of an existing file stays a hard error there, guard_write).

Legacy (unkeyed) files: matched_gaia.csv + transformation.csv + xmatch_status.json are treated, READ-ONLY, as the keyed
files of the params recorded in that xmatch_status.json (the cache rule bp3m.pipeline.cross_match._params_match, which
accepts a status written before gdc_id existed only when the catalogue was never re-corrected).  They are never renamed,
moved or rewritten; a write for that key goes to new keyed files (materialize).

Field-level products of the cross-image validation (cross_match_catalog.csv, magnitude_zp_offsets.csv) are keyed by the
RUN key (the common params without gdc_id): cross_match_catalog_<runkey>.csv ...  A legacy field file is adopted only when
every image of the run resolved to its legacy files.

Which files a process uses (the "selection"), in order:
  BP3M_MATCH_RECORD = path of a run_config.json: the files RECORDED by that alignment ('match_files'): every downstream
                      stage (v2 cross-match, pop fit, CTE, rotation, egsf, ...) uses exactly those (sha256-checked);
  BP3M_XMATCH_PARAMS = json of the run's common cross-match params: resolve per image (bp3m_run, the alignment);
  BP3M_LEGACY_MATCH_FILES = 1: the unkeyed files whatever their params (pre-11-29 behaviour; bp3m --legacy_match_files);
  none of them: the unkeyed names (tools outside the pipeline; unchanged behaviour).
The environment carries the selection to worker processes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ENV_PARAMS = 'BP3M_XMATCH_PARAMS'
ENV_RECORD = 'BP3M_MATCH_RECORD'
ENV_LEGACY = 'BP3M_LEGACY_MATCH_FILES'
ENV_BYTEL = ENV_PARAMS + '_BY_TEL'      # 12-27: {'HST': params, 'JWST': params} of a run with more than one image telescope
ENV_KEYS = (ENV_PARAMS, ENV_PARAMS + '_FIELD', ENV_BYTEL, ENV_RECORD, ENV_LEGACY)     # the selection, for worker processes
WHAT = ('matched', 'transformation', 'status', 'source_quality')
LEGACY = {'matched': 'matched_gaia.csv', 'transformation': 'transformation.csv', 'status': 'xmatch_status.json',
          'source_quality': 'source_quality.csv'}
FIELD_LEGACY = {'cross_match_catalog': 'cross_match_catalog.csv', 'magnitude_zp_offsets': 'magnitude_zp_offsets.csv'}
_CACHE: dict = {}
_RECORD_CACHE: dict = {}
_CREATED: set = set()
_COMPLETED: dict = {}          # (img_dir, key) -> what this run completed of an UNFINALIZED key (recorded at finalize)


# ── keys ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _canon(params: dict) -> str:
    return json.dumps({k: v for k, v in (params or {}).items() if k != 'gdc_changed'}, sort_keys=True, default=str)


def key_for(params_full: dict) -> str:
    """Per-image key: sha256 (16 hex) of the full cross-match params incl. gdc_id (gdc_changed excluded)."""
    return hashlib.sha256(_canon(params_full).encode()).hexdigest()[:16]


def run_key(params_common: dict) -> str:
    """Field-level key: sha256 (16 hex) of the common params (no gdc_id)."""
    c = {k: v for k, v in (params_common or {}).items() if k not in ('gdc_id', 'gdc_changed')}
    return hashlib.sha256(_canon(c).encode()).hexdigest()[:16]


def names(key: str) -> dict:
    return {'matched': f'matched_gaia_{key}.csv', 'transformation': f'transformation_{key}.csv',
            'status': f'xmatch_status_{key}.json', 'source_quality': f'source_quality_{key}.csv'}


def field_name(base: str, rk: "str | None") -> str:
    stem, dot, ext = FIELD_LEGACY[base].rpartition('.')
    return FIELD_LEGACY[base] if rk is None else f'{stem}_{rk}.{ext}'


def sha256(p) -> "str | None":
    p = Path(p)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


# ── selection ──────────────────────────────────────────────────────────────────────────────────────────────────────
def set_params(params_common: "dict | None"):
    """Select by the run's common cross-match params (None: clear)."""
    _CACHE.clear()
    if params_common is None:
        os.environ.pop(ENV_PARAMS, None)
    else:
        os.environ[ENV_PARAMS] = json.dumps(params_common, sort_keys=True, default=str)


def set_params_by_telescope(by_tel: "dict | None"):
    """12-27 (job 1386zu): the common cross-match params of EACH image telescope of the run ({'HST': ..., 'JWST': ...}; None:
    clear).  The JWST matching step keys its files with its own set (cross_match.telescope_params), so one process-wide set
    cannot find the files of both telescopes: resolve() takes the set of the image folder's telescope when it is given here."""
    _CACHE.clear()
    if not by_tel:
        os.environ.pop(ENV_BYTEL, None)
    else:
        os.environ[ENV_BYTEL] = json.dumps({str(k).upper(): v for k, v in by_tel.items()}, sort_keys=True, default=str)


def params_by_telescope() -> "dict | None":
    v = os.environ.get(ENV_BYTEL)
    return json.loads(v) if v else None


def telescope_of_dir(img_dir) -> str:
    """'JWST' for <field>/JWST/mastDownload/JWST/<image>, else 'HST' (the folder decides, never the image name)."""
    return 'JWST' if Path(img_dir).parent.name.upper() == 'JWST' else 'HST'


def params_for(img_dir) -> "dict | None":
    """The common params this image's files are keyed with: its telescope's set when the run gave one, else the one set."""
    bt = params_by_telescope()
    if bt:
        p = bt.get(telescope_of_dir(img_dir))
        if p is not None:
            return p
    return params_common()


def set_legacy(on: bool):
    _CACHE.clear()
    if on:
        os.environ[ENV_LEGACY] = '1'
    else:
        os.environ.pop(ENV_LEGACY, None)


ENV_ALLOW_MARKED = 'BP3M_ALLOW_MARKED_IN_RECORD'


def _image_dir(hst_root, base: str) -> Path:
    """Folder of an image named from the HST root: there when it exists, else under the telescope root that holds it (12-27)."""
    root = Path(hst_root); d = root / base
    if d.is_dir() or root.name != 'HST' or root.parent.name != 'mastDownload':
        return d
    from bp3m.data_loader_flc import find_image_dir
    return find_image_dir(root, base)


def marked_in_alignment(cfg: dict, field_dir) -> dict:
    """{base image: why} for the images an alignment FITTED that are marked now (12-25, audit review 97 item 2): an
    'exposure' mark under any key, or a 'match' mark on the very key the alignment recorded for the image."""
    from bp3m import marked as _mk
    hst = Path(field_dir) / 'HST' / 'mastDownload' / 'HST'
    rec = (cfg.get('match_files') or {}).get('images') or {}
    names = set(rec) | {str(n)[:-3] if str(n).endswith(('_hi', '_lo')) else str(n) for n in (cfg.get('image_names') or [])}
    out = {}
    for b in sorted(names):
        d_b = _image_dir(hst, b)                 # 12-27: a JWST image's marks were never seen (HST folder only)
        ms, _ = _mk.marks(d_b)
        if not ms:
            continue
        ex = next((m for m in ms if m['kind'] == 'exposure'), None)
        if ex is not None:
            out[b] = f"exposure marked failed ({ex['marked_by']})"; continue
        r = rec.get(b) or {}
        used = Path(r['status']).name if r.get('status') else (f"xmatch_status_{r['key']}.json" if r.get('key') else None)
        mm = next((m for m in ms if m['kind'] == 'match' and m['status_file'] == used), None)
        if mm is not None:
            out[b] = f"the match it read was marked false ({mm['marked_by']}; {mm['status_file']})"
            continue
        mk = [m for m in ms if m['kind'] == 'match']
        if mk and used is None:
            # 12-25 (audit review 104 item 4): the alignment records NO key for this image (alignments before 11-29), so the
            # mark cannot be compared with a key.  The unkeyed match it read is judged by brightness; anything but 'pass'
            # (reject, cannot be judged, error, no file) is a stop: silence here was silence where the evidence is worst.
            mg = d_b / LEGACY['matched']
            flc = next((f for f in (d_b / f'{b}_flc.fits', d_b / f'{b}_flt.fits') if f.exists()), None)
            try:
                if not mg.exists():
                    verdict, why = 'no_file', f'{mg.name} is missing'
                else:
                    from bp3m import abs_brightness as _ab
                    v = _ab.judge_files(mg, flc)
                    verdict, why = str(v.get('verdict')), str(v.get('reason', ''))
            except Exception as exc:
                verdict, why = 'cannot_be_judged', f'{type(exc).__name__}: {exc}'
            if verdict != 'pass':
                out[b] = (f"the image has a 'match' mark ({mk[0]['marked_by']}; {mk[0]['status_file']}) and this alignment records no "
                          f"match key; its unkeyed match has brightness verdict {verdict} ({why})")
    return out


def _check_marked_in_alignment(cfg: dict, p: Path, stage: str) -> None:
    bad = marked_in_alignment(cfg, p.parent.parent)
    if not bad:
        return
    lst = '; '.join(f'{k} [{v}]' for k, v in list(bad.items())[:20]) + (f' ... (+{len(bad) - 20} more)' if len(bad) > 20 else '')
    if os.environ.get(ENV_ALLOW_MARKED) == '1':
        print(f"  WARNING: {stage}: the alignment {p.parent.name} used {len(bad)} image(s) marked since; {ENV_ALLOW_MARKED}=1, so this "
              f"stage goes on WITHOUT their detections while the alignment's solution still contains them: {lst}")
        return
    raise SystemExit(f"{stage}: the alignment {p.parent.name} used {len(bad)} image(s) marked since: {lst}. Its solution still "
                     f"contains them, and this stage would silently lose their detections: rerun the alignment "
                     f"(or set {ENV_ALLOW_MARKED}=1 to go on knowingly).")


def use_recorded(run_config_path, stage: str = 'stage', required: bool = False) -> bool:
    """Select the files recorded by the alignment whose run_config.json is given.  A run_config without 'match_files'
    (before 11-29): the unkeyed names with a WARNING (required=True: SystemExit).  Returns True when a record is used."""
    p = Path(run_config_path)
    try:
        cfg = json.loads(p.read_text())
    except Exception as e:
        raise SystemExit(f'{stage}: cannot read {p}: {e}')
    from bp3m import gaia_release as _gr
    _rec_rel = cfg.get('gaia_release', 'dr3')         # run_configs before 12-02 are DR3
    if _rec_rel != _gr.current().name:
        raise SystemExit(f"{stage}: {p} is a Gaia {_rec_rel.upper()} alignment but this process uses Gaia "
                         f"{_gr.current().name.upper()}; its match files are never reused across releases")
    _check_marked_in_alignment(cfg, p, stage)          # 12-25 (audit review 97 item 2)
    if not cfg.get('match_files'):
        if required:
            raise SystemExit(f'{stage}: {p} records no match_files')
        print(f"  WARNING: {stage}: {p.parent.name}/run_config.json records no match_files (alignment before 11-29): the "
              f"unkeyed matched_gaia.csv / transformation.csv are read (not verifiable against the alignment)")
        os.environ.pop(ENV_RECORD, None); os.environ.pop(ENV_PARAMS, None); set_legacy(True)
        return False
    os.environ[ENV_RECORD] = str(p.resolve())
    os.environ.pop(ENV_PARAMS, None); os.environ.pop(ENV_LEGACY, None)
    _CACHE.clear(); _RECORD_CACHE.clear()
    return True


def clear():
    for k in (ENV_PARAMS, ENV_RECORD, ENV_LEGACY, ENV_BYTEL):
        os.environ.pop(k, None)
    _CACHE.clear(); _RECORD_CACHE.clear(); _MARK_CACHE.clear(); _MARK_SAID.clear()


def mode() -> "str | None":
    if os.environ.get(ENV_RECORD):
        return 'recorded'
    if os.environ.get(ENV_PARAMS):
        return 'params'
    if os.environ.get(ENV_LEGACY) == '1':
        return 'legacy'
    return None


def params_common() -> "dict | None":
    v = os.environ.get(ENV_PARAMS)
    return json.loads(v) if v else None


def recorded() -> dict:
    p = os.environ.get(ENV_RECORD)
    if not p:
        return {}
    if p not in _RECORD_CACHE:
        _RECORD_CACHE[p] = json.loads(Path(p).read_text()).get('match_files') or {}
    return _RECORD_CACHE[p]


# ── resolution ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _catalog(img_dir: Path) -> Path:
    p = img_dir / f'{img_dir.name}_flc_catalog.fits'
    if not p.exists():          # d4k-jwst: a JWST stage-2 image has only its _cal catalogue (HST images always have the _flc one)
        q = img_dir / f'{img_dir.name}_cal_catalog.fits'
        if q.exists():
            return q
    return p


def prealign_path(img_dir) -> Path:
    """d4k-jwst: the JWST prealign file (sibling / exposure-pooled transformation of a frame without its own Gaia solution)
    under the process selection: transformation_prealign_<key>.csv for the run's key in 'params' mode (cross-match, v1 / indv),
    the unkeyed name otherwise.  The unkeyed files of earlier (pre-d4k) runs are never written."""
    img_dir = Path(img_dir)
    m = mode()
    if m == 'params':
        return img_dir / prealign_name(resolve(img_dir)['key'])
    if m == 'recorded':
        k = _key_of(path(img_dir, 'status'))
        return img_dir / (prealign_name(k) if k else '.no_recorded_prealign')
    return img_dir / 'transformation_prealign.csv'


def prealign_name(key: str) -> str:
    return f'transformation_prealign_{key}.csv'


def image_params(img_dir, params: dict) -> dict:
    """params + this image's gdc_id / gdc_changed (the per-image cache key, as run_cross_match builds it)."""
    from bp3m.pipeline.cross_match import catalog_gdc_id, catalog_gdc_changed
    cat = _catalog(Path(img_dir))
    return dict(params, gdc_id=catalog_gdc_id(cat), gdc_changed=catalog_gdc_changed(cat))


def resolve(img_dir, params: "dict | None" = None) -> dict:
    """The files of this image for the run's key: {'key', 'kind' ('keyed' | 'legacy' | 'none'), 'status_rec' (the status
    json or None), WHAT -> Path}.  kind 'none': never matched for this key (the keyed paths, which do not exist)."""
    img_dir = Path(img_dir)
    params = params if params is not None else params_for(img_dir)     # 12-27: the set of the folder's telescope
    ck = (str(img_dir), _canon(params))
    if ck in _CACHE:
        return _CACHE[ck]
    cur = image_params(img_dir, params)
    k = key_for(cur)
    kn = names(k)
    out = {'key': k, 'kind': 'none', 'status_rec': None, **{w: img_dir / kn[w] for w in WHAT}}
    sp = img_dir / kn['status']
    if sp.exists():
        out.update(kind='keyed', status_rec=_read_json(sp))
    else:
        ls = img_dir / LEGACY['status']
        if ls.exists():
            st = _read_json(ls)
            from bp3m.pipeline.cross_match import _params_match
            if st is not None and _params_match(st.get('params'), cur):
                out.update(kind='legacy', status_rec=st, **{w: img_dir / LEGACY[w] for w in WHAT})
    _CACHE[ck] = out
    return out


def _read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def _refuse_unkeyed_on_dr4(what: str):
    """12-02: the unkeyed (legacy) match files are DR3 products; a DR4 process reads only keyed files of its own key (which
    carries gaia_release) or the files recorded by a DR4 alignment."""
    from bp3m import gaia_release as _gr
    if _gr.current().name != 'dr3':
        raise SystemExit(f"Gaia {_gr.current().name.upper()}: no cross-match selection (or --legacy_match_files) would read the "
                         f"unkeyed DR3 {what} files; DR4 uses keyed files of its own key or a DR4 alignment's record")


_MARK_CACHE = {}      # image folder -> mark record or None (cleared with the other caches)
_MARK_SAID = set()


def _marked(img_dir: Path):
    """The mark of this image (bp3m.marked), cached per process until invalidate() / clear()."""
    k = str(img_dir)
    if k not in _MARK_CACHE:
        from bp3m import marked as _mk
        _MARK_CACHE[k] = _mk.marked_record(img_dir)[0]
    return _MARK_CACHE[k]


def marked_left_out(image_names, hst_root) -> dict:
    """{base image: mark record} for the named images that are marked failed (for the alignment's run_config)."""
    out = {}
    for n in sorted({str(n)[:-3] if str(n).endswith(('_hi', '_lo')) else str(n) for n in image_names}):
        r = _marked(_image_dir(hst_root, n))
        if r is not None:
            out[n] = r
    return out


def path(img_dir, what: str = 'matched') -> Path:
    """The file `what` (matched / transformation / status / source_quality) of this HST image under the process selection.
    A file that does not exist for the selection is returned as a non-existent path (callers test .exists() as before)."""
    img_dir = Path(img_dir)
    # 12-25 (audit review 96 item 2): an image MARKED failed has unusable star positions whatever the key: no matched and
    # no transformation file under ANY selection (also when this key holds an older 'success', which is not rewritten).
    if what in ('matched', 'transformation'):
        _mrec = _marked(img_dir)
        if _mrec is not None:
            if str(img_dir) not in _MARK_SAID:
                _MARK_SAID.add(str(img_dir))
                print(f"  {img_dir.name}: marked failed ({_mrec['marked_by']}; {_mrec['status_file']}): left out, whatever the key")
            return img_dir / f'.no_{what}_marked_failed'
    m = mode()
    if m in (None, 'legacy'):
        _refuse_unkeyed_on_dr4(what)
    if m == 'recorded':
        rec = (recorded().get('images') or {}).get(img_dir.name)
        if rec is None or not rec.get(what):
            return img_dir / f'.no_recorded_{what}'
        return Path(rec[what])
    if m == 'params':
        r = resolve(img_dir)
        if what in ('matched', 'transformation') and (r['status_rec'] or {}).get('status') != 'success':
            return img_dir / f".no_{what}_for_key_{r['key']}"          # never matched / failed / skipped for this key
        if what == 'source_quality':        # the keyed validation output of this key wins over an adopted legacy one
            kp = img_dir / names(r['key'])['source_quality']
            if kp.exists():
                return kp
        return r[what]
    return img_dir / LEGACY[what]


def field_path(field_dir, base: str) -> Path:
    """Field-level validation product (cross_match_catalog / magnitude_zp_offsets) under the process selection."""
    field_dir = Path(field_dir)
    m = mode()
    if m in (None, 'legacy') or (m == 'params' and os.environ.get(ENV_PARAMS + '_FIELD') == 'legacy'):
        _refuse_unkeyed_on_dr4(base)
    if m == 'recorded':
        f = (recorded().get('field_files') or {}).get(base)
        if not f:
            return field_dir / f'.no_recorded_{base}'
        f = Path(f)
        if not f.is_absolute():         # recorded relative to the data root (the alignment's cwd), whatever this process's cwd
            f = field_dir.parent / f
        if not f.exists():              # 12-02: a recorded field product that vanished is an error, never a silent "no ZPs"
            raise SystemExit(f'recorded {base} file {f} (alignment {os.environ.get(ENV_RECORD)}) is missing')
        return f
    if m == 'params':
        rk = os.environ.get(ENV_PARAMS + '_FIELD')
        if rk == 'legacy':
            return field_dir / FIELD_LEGACY[base]
        return field_dir / field_name(base, rk or run_key(params_common()))
    return field_dir / FIELD_LEGACY[base]


def field_paths(field_dir, base: str) -> list:
    """12-27: the field-level product of EVERY image telescope of the run (each matching step writes its own, keyed by its own
    run key; rows are per image, so a reader takes the union).  One telescope / recorded / legacy: [field_path(...)], except
    a record that lists the files per telescope."""
    field_dir = Path(field_dir)
    m = mode()
    if m == 'recorded':
        bt = (recorded().get('field_files_by_telescope') or {})
        fs = [v.get(base) for _, v in sorted(bt.items()) if v.get(base)]
        if fs:
            out = []
            for f in fs:
                f = Path(f)
                f = f if f.is_absolute() else field_dir.parent / f
                if not f.exists():
                    raise SystemExit(f'recorded {base} file {f} (alignment {os.environ.get(ENV_RECORD)}) is missing')
                if f not in out:
                    out.append(f)
            return out
    bt = params_by_telescope()
    if m == 'params' and bt and os.environ.get(ENV_PARAMS + '_FIELD') != 'legacy':
        out = []
        for _, p in sorted(bt.items()):
            f = field_dir / field_name(base, run_key(p))
            if f not in out:
                out.append(f)
        return out
    return [field_path(field_dir, base)]


def read_field_csv(field_dir, base: str, **read_csv_kw):
    """12-27 (audit review 244 A3): (table or None, [files read]) of the field-level product of EVERY image telescope of the
    run, rows together (rows name their image / filter_camera).  One telescope: the one file.  For readers of the product."""
    import pandas as pd
    paths = [p for p in field_paths(field_dir, base) if p.exists()]
    if not paths:
        return None, []
    # 12-28: ids exactly, also with empty cells (rows known from another survey only); without a type one empty cell makes the
    # column decimal and rounds the ids.  A type the caller gives for the column is kept.
    if read_csv_kw.get('dtype') is None or isinstance(read_csv_kw['dtype'], dict):
        read_csv_kw['dtype'] = {'gaia_source_id': 'Int64', **(read_csv_kw.get('dtype') or {})}
    dfs = [pd.read_csv(p, **read_csv_kw) for p in paths]
    return (dfs[0] if len(dfs) == 1 else pd.concat(dfs, ignore_index=True, sort=False)), paths


def field_path_single(field_dir, base: str, who: str) -> Path:
    """12-27 (audit review 244 A3): for a step that handles ONE file of the product: that file; with files of more than one
    image telescope the step STOPS (never the first telescope's file alone)."""
    ex = [p for p in field_paths(field_dir, base) if p.exists()]
    if len(ex) > 1:
        raise RuntimeError(f"{who}: this step reads ONE {base} file, and the run has {len(ex)} image telescopes with one each "
                           f"({[p.name for p in ex]}): not run on the first telescope's file alone")
    return ex[0] if ex else field_path(field_dir, base)


def set_field_mode(kind_or_rk: "str | None"):
    """'legacy' (every image resolved to its legacy files: the legacy field products are adopted) or the run key."""
    if kind_or_rk is None:
        os.environ.pop(ENV_PARAMS + '_FIELD', None)
    else:
        os.environ[ENV_PARAMS + '_FIELD'] = kind_or_rk


# ── writing ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _key_of(p) -> "str | None":
    import re
    m = re.search(r'_([0-9a-f]{16})(?:_rejected_zp)?\.(?:csv|json|png|txt)$', Path(p).name)
    return m.group(1) if m else None


def finalized(img_dir, key) -> bool:
    """True when the key's cross-match step completed (group pass done) in some run: xmatch_status_<key>.json 'finalized'."""
    st = _read_json(Path(img_dir) / names(key)['status'])
    return bool(st and st.get('finalized'))


def guard_write(p, what: str = 'cross-match file'):
    """Legacy (unkeyed) files are never written.  BP3M_REQUIRE_CACHED=1: an in-place rewrite of an EXISTING keyed file is a
    hard error unless this process created it (11-29b: a run finishes writing its own keyed files -- the pool workers'
    files are registered by the parent) or its key was never FINALIZED (a run that stopped before completing the
    cross-match step, e.g. the 11-29 columba_1 test whose group pass failed: a later run of the same key completes it).
    A finalized key -- one that existed complete BEFORE the run -- stays protected."""
    p = Path(p)
    if p.name in LEGACY.values() and p.exists():
        raise RuntimeError(f'match_files: refusing to rewrite the legacy (unkeyed) {p}: it is read-only since 11-29')
    if os.environ.get('BP3M_REQUIRE_CACHED') == '1' and p.exists() and str(p.resolve()) not in _CREATED:
        k = _key_of(p)
        if k is not None and not finalized(p.parent, k):
            print(f'  BP3M_REQUIRE_CACHED: completing the UNFINALIZED key {k} of {p.parent.name} ({p.name})')
            _st0 = _read_json(p.parent / names(k)['status']) or {}
            _COMPLETED.setdefault((str(p.parent.resolve()), k), {
                'previous_status_timestamp': _st0.get('timestamp'), 'previous_status': _st0.get('status'),
                'files': []})['files'].append(p.name)
            mark_created(p)
            return
        raise RuntimeError(f'BP3M_REQUIRE_CACHED: refusing to rewrite the existing {what} {p} in place (key finalized)')


def mark_image_created(img_dir, params_full: dict):
    """Register every keyed file of this image / key as written by this process (the parent after a pool worker wrote them)."""
    k = key_for(params_full)
    for n in list(names(k).values()) + [f'diagnostic_plots_{k}.png', f'offset_histogram_{k}.png',
                                       f'processing_log_xmatch_{k}.txt']:
        if (Path(img_dir) / n).exists():
            mark_created(Path(img_dir) / n)


def finalize(img_dir, params_full: dict, group_pass: bool) -> bool:
    """End of the cross-match step for this key (after the group pass): mark its status 'finalized' (from now on the key's
    files are protected under BP3M_REQUIRE_CACHED) and record whether the visit-group pass ran.  Only keyed files are
    touched (an adopted legacy key is final by construction).  Returns True when the status was (re)written."""
    k = key_for(params_full)
    sp = Path(img_dir) / names(k)['status']
    st = _read_json(sp)
    if st is None or st.get('finalized'):
        return False
    guard_write(sp, 'cross-match status')
    import datetime
    st.update(finalized=True, group_pass_enabled=bool(group_pass),
              finalized_at=datetime.datetime.now().isoformat(timespec='seconds'))
    _done = _COMPLETED.get((str(Path(img_dir).resolve()), k))
    if _done is not None:      # 11-29c: this run completed a key an earlier run left unfinalized
        st['completed_unfinalized_from'] = _done
    sp.write_text(json.dumps(st, indent=2, default=str)); mark_created(sp)
    _CACHE.clear()
    return True


def mark_created(p):
    _CREATED.add(str(Path(p).resolve()))


def keyed_target(img_dir, params_full: dict) -> dict:
    """{what: keyed path} for writing this image's files under params_full (incl. gdc_id)."""
    k = key_for(params_full)
    return {'key': k, **{w: Path(img_dir) / n for w, n in names(k).items()}}


def materialize(img_dir, params: "dict | None" = None) -> dict:
    """Before writing for a key whose files are the LEGACY ones: copy them to the keyed names (new files), so later writes
    never touch the legacy files.  Returns the (re-)resolved record."""
    import shutil
    img_dir = Path(img_dir)
    r = resolve(img_dir, params)
    if r['kind'] != 'legacy':
        return r
    kn = names(r['key'])
    for w in WHAT:
        src = img_dir / LEGACY[w]
        if src.exists() and not (img_dir / kn[w]).exists():
            shutil.copy2(src, img_dir / kn[w]); mark_created(img_dir / kn[w])
    _CACHE.clear()
    return resolve(img_dir, params)


def invalidate(img_dir=None):
    _CACHE.clear(); _MARK_CACHE.clear()


def drop_keyed_products(img_dir) -> int:
    """A NEW PSF catalogue (psf_fitting refit) makes every cross-match of the image stale, whatever its key (the key holds
    the catalogue's gdc_id, not its content): delete the keyed matched / transformation / status files (as the legacy
    matched_gaia.csv always was).  Returns the number removed."""
    n = 0
    for pat in ('matched_gaia_*.csv', 'transformation_*.csv', 'xmatch_status_*.json', 'source_quality_*.csv'):
        for f in Path(img_dir).glob(pat):
            if f.name.count('_') >= 2 and len(f.stem.rsplit('_', 1)[-1]) == 16:
                f.unlink(); n += 1
    _CACHE.clear()
    return n


# ── provenance ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _record_by_telescope(m, fd) -> dict:
    """12-27: params, run key and field files per image telescope (only when the run gave a per-telescope selection)."""
    if m == 'recorded':
        r = recorded()
        return {k: r[k] for k in ('params_by_telescope', 'run_key_by_telescope', 'field_files_by_telescope') if k in r}
    bt = params_by_telescope()
    if m != 'params' or not bt:
        return {}
    ffb = {}
    for t, p in sorted(bt.items()):
        ffb[t] = {}
        for b in FIELD_LEGACY:
            f = Path(fd) / field_name(b, run_key(p))
            ffb[t][b] = str(f) if f.exists() else None
    return {'params_by_telescope': bt, 'run_key_by_telescope': {t: run_key(p) for t, p in sorted(bt.items())},
            'field_files_by_telescope': ffb}


def record(image_names, hst_root) -> "dict | None":
    """run_config 'match_files' of the alignment: per base image the files it read (path, key, kind, sha256 of the
    matched file) + the field products and the selection.  None without a selection (tools outside the pipeline)."""
    m = mode()
    if m is None:
        return None
    hst_root = Path(hst_root)
    bases = sorted({n[:-3] if str(n).endswith(('_hi', '_lo')) else str(n) for n in image_names})
    imgs = {}
    for b in bases:
        d = _image_dir(hst_root, b)  # 12-27: an image of another telescope of the run lives under its own root
        if m == 'recorded':
            rec = (recorded().get('images') or {}).get(b)
            if rec is not None:
                imgs[b] = rec
            continue
        if m == 'params':
            r = resolve(d)
            key, kind = r['key'], r['kind']
        else:
            key, kind = None, 'legacy-unverified'
        mp, tp, sp = path(d, 'matched'), path(d, 'transformation'), path(d, 'status')
        imgs[b] = {'key': key, 'kind': kind, 'matched': str(mp) if mp.exists() else None,
                   'transformation': str(tp) if tp.exists() else None, 'status': str(sp) if sp.exists() else None,
                   'source_quality': (str(path(d, 'source_quality')) if path(d, 'source_quality').exists() else None),
                   'sha256': sha256(mp)}
    fd = hst_root.parent.parent.parent
    ff = {b: (str(field_path(fd, b)) if field_path(fd, b).exists() else None) for b in FIELD_LEGACY}
    if m == 'recorded':
        ff = recorded().get('field_files') or ff
    out = {'selection': m, 'params': params_common() if m == 'params' else recorded().get('params'),
           'run_key': (run_key(params_common()) if m == 'params' else recorded().get('run_key')),
           'field_files': ff, 'images': imgs,
           **_record_by_telescope(m, fd),
           'marked_left_out': marked_left_out(bases, hst_root)}       # 12-25 (audit review 96 item 2)
    return out


def check_recorded_sha(stage: str = 'stage') -> int:
    """Hard error when a recorded matched file changed (sha256) or vanished.  Returns the number checked."""
    bad, n = [], 0
    for b, rec in (recorded().get('images') or {}).items():
        if not rec.get('matched'):
            continue
        n += 1
        h = sha256(rec['matched'])
        if h != rec.get('sha256'):
            bad.append(f"{b}: {rec['matched']} {'missing' if h is None else 'changed'}")
    if bad:
        raise SystemExit(f'{stage}: recorded cross-match files changed since the alignment: ' + '; '.join(bad[:5])
                         + (f' (+{len(bad) - 5} more)' if len(bad) > 5 else ''))
    return n
