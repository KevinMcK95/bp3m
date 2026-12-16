"""12-16 ramfix2 (fix 4a, user-approved 12-16): cache of the cross-match's d4k-corrected DR4 cone table.

gaia_cross_match.cross_match.load_gaia_data reads every DR4 cone with gaia_quality.read_gaia_csv (cone + DR4 extra sidecar +
2p_flagged rows + q0) and runs gaia_d4k.correct() on it at EVERY run, even when every image is already matched.  With
BP3M_RAMFIX=1 (and BP3M_XMCACHE != '0') the corrected per-cone table is stored ONCE as a pickle (exact: dtypes, NaN, object
columns and row order round-trip unchanged) in <field>/Gaia_dr4/xmcache/, keyed by

  * md5 of the cone, of its DR4 extra sidecar files (extra / 2pf / nbr / json) and of its d4k inputs sidecar files
    (d4kin_v2 parquet / json / unavailable list),
  * the d4k package (version, manifest sha256, module sha256), the domain policy, gaia_d4k.BUILD_VERSION, the DR4 input manifest,
  * sha256 of the code that builds the table (gaia_quality, gaia_dr4_inputs, gaia_d4k, gaia_release, this module) and the
    pandas / numpy versions, and the read dtype.

File: <stem>_xmcache_d4k_<version>_<policy>_<key16>.pkl + .pkl.json (full key, the pickle's md5).  Rules: never overwritten
(a new key = a new file); on read the JSON key must equal the computed key and the pickle's md5 its recorded md5, else a hard
error (a corrupted cache is never silently replaced); built only when missing (write to a temp name, then os.link = no clobber).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path

ENV = 'BP3M_XMCACHE'
CACHE_VERSION = 2          # 12-16 ramfix6: column stream (meta dict, then one Series per column; see _write_columns)
SUBDIR = 'xmcache'


def enabled() -> bool:
    return os.environ.get('BP3M_RAMFIX') == '1' and os.environ.get(ENV, '1') != '0'


def _code_files():
    here = Path(__file__).parent
    return [here / n for n in ('gaia_quality.py', 'gaia_dr4_inputs.py', 'gaia_d4k.py', 'gaia_release.py', 'gaia_xmcache.py')]


def key_of(cone, dtype) -> dict:
    import numpy as np
    import pandas as pd
    from . import gaia_d4k as D, gaia_dr4_inputs as GI
    from .file_hash import md5, sha256
    cone = Path(os.path.abspath(cone))
    pkg = D.load()
    side = {k: p for k, p in GI.sidecar_paths(cone).items()}
    d4 = D.sidecar_path(cone)
    d4j = Path(str(d4)[:-len('.parquet')] + '.json')
    d4u = Path(str(d4)[:-len('.parquet')] + '.unavailable.csv')
    files = {'cone': cone, **{f'dr4_{k}': Path(p) for k, p in side.items()}, 'd4kin': d4, 'd4kin_json': d4j}
    if d4u.exists():
        files['d4kin_unavailable'] = d4u
    k = {'cache_version': CACHE_VERSION,
         'files_md5': {n: (md5(p) if Path(p).exists() else None) for n, p in files.items()},
         'd4k': {'version': pkg.version, 'manifest_sha256': pkg.manifest_sha256, 'module_sha256': pkg.module_sha256,
                 'policy': D.domain_policy(), 'build_version': D.BUILD_VERSION},
         'dr4_input_manifest_sha256': GI.manifest_sha256(),
         'code_sha256': {p.name: sha256(p) for p in _code_files()},
         'pandas': pd.__version__, 'numpy': np.__version__,
         'dtype': json.dumps({str(a): str(b) for a, b in (dtype or {}).items()}, sort_keys=True)}
    k['key'] = hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()
    return k


def cache_path(cone, k) -> Path:
    from . import gaia_d4k as D
    cone = Path(os.path.abspath(cone))
    stem = cone.name[:-len('_gaia.csv')]
    return cone.parent / SUBDIR / f"{stem}_xmcache_{D.COPY_TAG}_{k['d4k']['version']}_{k['d4k']['policy']}_{k['key'][:16]}.pkl"


def _columns_of(obj):
    """(columns, n_rows, iterator of Series) of a DataFrame or of a list of DataFrame row chunks (same columns / dtypes): the chunks
    are joined one COLUMN at a time (pd.concat per column, ignore_index), so no second full-table copy is ever held."""
    import pandas as pd
    if isinstance(obj, list):
        cols = list(obj[0].columns)
        for q in obj[1:]:
            if list(q.columns) != cols or [str(t) for t in q.dtypes] != [str(t) for t in obj[0].dtypes]:
                raise SystemExit('gaia_xmcache: row chunks differ in columns / dtypes (hard error)')
        return cols, int(sum(len(q) for q in obj)), (pd.concat([q[c] for q in obj], ignore_index=True) for c in cols)
    return list(obj.columns), int(len(obj)), (obj[c].reset_index(drop=True) for c in obj.columns)


def _write_columns(fh, cols, n, it):
    # one independent pickle per object (a fresh Pickler each: a shared Pickler / Unpickler pair mis-numbers the memo across loads)
    pickle.dump({'format': 'bp3m.gaia_xmcache columns', 'cache_version': CACHE_VERSION, 'columns': cols, 'n_rows': n}, fh, protocol=5)
    for c, s in zip(cols, it):
        if s.name != c or len(s) != n:
            raise SystemExit(f'gaia_xmcache: column {c!r} -> {s.name!r} / {len(s)} rows (hard error)')
        pickle.dump(s, fh, protocol=5)


def read_columns(p):
    """The cached table as a DataFrame built from its per-column Series WITHOUT consolidating them (copy=False): a consumer can
    release it column by column."""
    import pandas as pd
    with open(p, 'rb') as fh:
        meta = pickle.load(fh)
        if not isinstance(meta, dict) or meta.get('format') != 'bp3m.gaia_xmcache columns':
            raise SystemExit(f'Gaia cross-match cache {p}: not a column-stream cache (hard error)')
        data = {}
        for c in meta['columns']:
            s = pickle.load(fh)
            if s.name != c:
                raise SystemExit(f'Gaia cross-match cache {p}: column {c!r} holds {s.name!r} (hard error)')
            data[c] = s
    return pd.DataFrame(data, copy=False)


def load_or_build(cone, dtype, build):
    """The corrected table of `cone`: from its keyed cache, or build() (-> (df or list of row chunks, counts)) and store it as a
    column stream (read back after writing).  Returns (df, how)."""
    import gc
    from .file_hash import md5
    k = key_of(cone, dtype)
    p = cache_path(cone, k)
    j = Path(str(p) + '.json')
    if p.exists():
        if not j.exists():
            raise SystemExit(f'Gaia cross-match cache {p}: no {j.name} (incomplete cache; remove it by hand after checking)')
        meta = json.loads(j.read_text())
        if meta.get('key') != k:
            raise SystemExit(f'Gaia cross-match cache {p.name}: its recorded key differs from the computed key (hard error)')
        if md5(p) != meta.get('pickle_md5'):
            raise SystemExit(f'Gaia cross-match cache {p.name}: md5 differs from the recorded one (modified/corrupt; hard error)')
        df = read_columns(p)
        if len(df) != meta.get('n_rows'):
            raise SystemExit(f'Gaia cross-match cache {p.name}: {len(df)} rows, recorded {meta.get("n_rows")} (hard error)')
        return df, 'cache'
    obj, counts = build()
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    cols, n, it = _columns_of(obj)
    with open(tmp, 'wb') as fh:
        _write_columns(fh, cols, n, it)
    del obj, it
    gc.collect()
    try:
        os.link(tmp, p)                      # no clobber: another process may have built the same key meanwhile
    except FileExistsError:
        df = read_columns(tmp)
        os.unlink(tmp)
        return df, 'built (cache existed already; left as is)'
    os.unlink(tmp)
    jt = j.with_name(j.name + f'.tmp{os.getpid()}')
    jt.write_text(json.dumps({'key': k, 'pickle_md5': md5(p), 'n_rows': n, 'n_cols': len(cols),
                              'source': str(Path(os.path.abspath(cone))), 'counts': counts, 'format': 'column stream (v2)',
                              'note': 'd4k-corrected DR4 cone as read by gaia_cross_match.load_gaia_data (bp3m.gaia_xmcache)'},
                             indent=1, default=str))
    try:
        os.link(jt, j)
    finally:
        os.unlink(jt)
    return read_columns(p), 'built'
