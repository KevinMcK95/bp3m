"""12-18 ps3s: streamed Gaia store registration (same record as gaia_store_build.register_table, without the whole table in memory).

gaia_store_build.register_table builds the whole table first (X: every corrected 100k-row part of the cone concatenated, 24 GB on the
10 M-row lmc cone; C: gaia_quality.read_gaia_csv of the whole 11 GB d4k copy, > 45 GB) and only then derives the record: row count,
columns / dtypes, null kinds of object columns, tiles, source ids and frame_digest.  Every one of these is a function of the rows in
order, so here they are accumulated chunk by chunk from the same readers the builder uses:
  X: gaia_quality.read_gaia_csv_chunks + gaia_d4k.correct per chunk with the sidecar read once (= gaia_cross_match._xm_build's parts,
     chunk BP3M_XMCACHE_CHUNK as there);
  C: _c_chunks (12-18 ps3s3; see there): the C copy in 2**17-row chunks aligned with the CSV parser pieces, cast to the whole-read dtypes.
frame_digest: sha256 per column over the column bytes (numpy dtypes) or hash_pandas_object values (others) -- both row-wise, so one
sha256 updated per chunk equals the whole-frame hash; the index hash is rows 0..N-1 (the whole frames have that index).
A chunk whose columns or dtypes differ from the first chunk's is a hard error (pd.concat could have changed them).
gaia_store_build.py is NOT edited (its sha256 is part of the store key); install() replaces its module-level register_table, which
ensure_field calls.  bp3m_run.py Step 1 installs it unless BP3M_STORE_STREAM_REGISTER=0.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import gaia_store as S
from . import gaia_store_build as B

_KIND = ('none', 'na', 'nan')
NULLKIND_FIRST = 200000          # gaia_store_build._nullkind looks at the first 200000 nulls of each part


def _chunk_size() -> int:
    return int(os.environ.get('BP3M_XMCACHE_CHUNK', '500000'))


def _chunks(table: Path, sem: str, chunk: int):
    from . import gaia_quality as GQ
    if sem == 'X':
        from . import gaia_release as GR, gaia_d4k as D
        side = None
        for c in GQ.read_gaia_csv_chunks(table, chunk, dtype=B._DT_X, what='cross-match Gaia catalogue'):
            GR.check_stamp(table, 'cross-match Gaia catalogue', df=c)
            if side is None:
                side = D.read_sidecar(table)
            yield D.correct(c, table, sidecar=side)[0]
            del c
        del side
    else:
        yield from _c_chunks(table, C_CHUNK)


# 12-18 ps3s3: the C copy (gaiacorr_*, written by BP3M) read in row chunks whose result equals gaia_quality.read_gaia_csv's whole read
# bit for bit.  gaia_quality.read_gaia_csv_chunks cannot do this for these copies (its plan refuses any table with a gaia_model column
# and 2p_flagged rows, and any column whose chunk dtypes are other than int64/float64), and its fallback is the whole read.
# Why chunk-wise == whole: pd.read_csv (C parser, low_memory=True, the default the whole read uses) parses buffer_lines-row pieces
# (a power of two <= 2**20 / number of CSV fields) and joins them with concat_compat (c_parser_wrapper._concatenate_chunks); each
# chunk-size read does the same over its own pieces.  With the chunk a multiple of buffer_lines the pieces are the SAME rows as in the
# whole read, so a column's final dtype is concat_compat's join of the chunk dtypes (taken here from one-row samples of each), and each
# chunk is cast to it.  Accepted joins (else StoreError; BP3M_STORE_STREAM_REGISTER=0 reads whole): one dtype; int64+float64 ->
# float64 (exact for these integers); an object join of {bool | str, object, float64} where every float64 chunk is all-NaN and the
# object chunks hold only bool (resp. only str) values besides NaN (so no value changes type through the two-step cast).
# The 2p_flagged rows are appended as _dr4_read_raw does (gaia_model := the first CSV row's value, other missing columns NaN).
C_CHUNK = 2 ** 17


def _c_chunks(table: Path, chunk: int):
    from pandas.core.dtypes.concat import concat_compat
    from . import gaia_quality as GQ, gaia_dr4_inputs as GI
    if int(pd.__version__.split('.')[0]) < 3:
        raise S.StoreError('streamed C registration needs pandas >= 3 (concat dtypes decided by dtypes alone)')
    path = table
    cone, cmd5 = GI.source_cone(path)
    if Path(path) == cone:
        cmd5 = None
    extra, t2, _ = GI.load_sidecar(cone, cmd5)
    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    if len(hdr) < 8 or chunk % 2 ** 17:
        raise S.StoreError(f'{table.name}: chunk {chunk} is not a multiple of the parser piece size for {len(hdr)} fields')
    keep = hdr
    sid = 'SOURCE_ID' if 'SOURCE_ID' in hdr and 'source_id' not in hdr else 'source_id'
    read = list(dict.fromkeys(keep + [sid] + ['gaia_release'] * ('gaia_release' in hdr) + [c for c in GQ.INPUT_COLS if c in hdr]
                              + ['beta'] * ('beta' in hdr)))
    dt = dict(B._DT_C); dt[sid] = np.int64
    rdt = {k: v for k, v in dt.items() if k in read}
    # pass 1: per column the dtypes of the chunks (one-row sample each), float64 chunks with values, value types of object chunks
    samples, fvals, otypes, row0, nrow = {}, set(), {}, None, 0
    for c in pd.read_csv(path, usecols=read, dtype=rdt, chunksize=chunk):
        if row0 is None:
            row0 = c.iloc[:1].copy()
        for k in c.columns:
            s = c[k]; d = str(s.dtype)
            samples.setdefault(k, {}).setdefault(d, s.iloc[:1].copy())
            if d == 'float64' and s.notna().any():
                fvals.add(k)
            elif d == 'object':
                otypes.setdefault(k, set()).update(type(v).__name__ for v in s[s.notna()].to_numpy())
        nrow += len(c)
        del c
    if row0 is None:
        raise S.StoreError(f'{table.name}: no CSV rows')
    csv_dt, joined = {}, {}
    for k, ds in samples.items():
        if len(ds) == 1:
            csv_dt[k] = next(iter(ds.values())).dtype
            continue
        fin = concat_compat([v._values for v in ds.values()]).dtype
        ks = set(ds)
        ok = ks <= {'int64', 'float64'} and str(fin) == 'float64'
        if not ok and str(fin) == 'object' and k not in fvals and 'int64' not in ks:
            vt = set(otypes.get(k, set())) | (ks & {'bool', 'str'})
            ok = vt <= {'bool'} or vt <= {'str'}
        if not ok:
            raise S.StoreError(f'{table.name}: column {k} chunk dtypes {sorted(ks)} (object values {sorted(otypes.get(k, []))}, float64 '
                               f'chunks with values: {k in fvals}) are not reproducible chunk-wise (BP3M_STORE_STREAM_REGISTER=0 reads it whole)')
        csv_dt[k] = fin; joined[k] = sorted(ks)
    r0 = GQ._cast_to(row0, csv_dt)
    if sid != 'source_id':
        r0 = r0.rename(columns={sid: 'source_id'})
    t = None
    if len(t2):
        t = t2.copy()
        for c in r0.columns:                              # = _dr4_read_raw
            if c not in t.columns:
                t[c] = r0[c].iloc[0] if c == 'gaia_model' else np.nan
        t = t[[c for c in r0.columns]]
        for c in t.columns:
            if str(t[c].dtype) == 'string':
                t[c] = t[c].astype(object)
        fdt = dict(pd.concat([r0, t.iloc[:1]], ignore_index=True).dtypes)      # both parts non-empty, as in the whole read
    else:
        fdt = dict(r0.dtypes)
    B.say(f'    {table.name}: C copy read in {chunk}-row chunks (streamed; joined chunk dtypes {joined}; 2p_flagged rows {len(t2)})')
    ctx = dict(path=path, cone=cone, ex=extra.set_index('source_id'), keep=keep, usecols=None, sid=sid, what='gaia store registration',
               backfill=GI.BACKFILL_CMD, gi_bool=GI._bool)
    n = 0
    for c in pd.read_csv(path, usecols=read, dtype=rdt, chunksize=chunk):
        if sid != 'source_id':
            c = c.rename(columns={sid: 'source_id'})
        c = GQ._cast_to(c, fdt)
        c.index = pd.RangeIndex(n, n + len(c)); n += len(c)
        yield GQ._dr4_finish_rows(c, ctx)
    if n != nrow:
        raise S.StoreError(f'{table.name}: {n} rows in pass 2, {nrow} in pass 1 (table changed)')
    if t is not None:
        t = GQ._cast_to(t, fdt)
        t.index = pd.RangeIndex(n, n + len(t))
        for a in range(0, len(t), chunk):
            yield GQ._dr4_finish_rows(t.iloc[a:a + chunk], ctx)


def _colbytes(x: pd.Series) -> bytes:
    if isinstance(x.dtype, np.dtype) and x.dtype.kind in 'biufcmM':
        return np.ascontiguousarray(x.to_numpy()).view(np.uint8).tobytes()
    return pd.util.hash_pandas_object(x, index=False).to_numpy().view(np.uint8).tobytes()


def _codes(v) -> np.ndarray:
    return np.fromiter((0 if e is None else (1 if e is pd.NA else 2) for e in v), np.int8, len(v))


def _nullkind_from(codes: np.ndarray) -> "str | None":
    if not len(codes):
        return None
    k = set(int(c) for c in np.unique(codes[:NULLKIND_FIRST]))
    return _KIND[k.pop()] if len(k) == 1 else 'mixed'


def register_table_streamed(field: str, table, sem: str) -> dict:
    from . import gaia_dr4_inputs as GI
    table = Path(os.path.abspath(table))
    j, s = S.record_paths(field, table, sem)
    if j.exists():
        r = json.loads(j.read_text())
        if r['table_stat'] == S._stat(table):
            B.say(f'  record exists: {j.name}')
            return r
        raise S.StoreError(f'{j}: record of an older {table.name} (never overwritten; remove it by hand if intended)')
    t0 = time.time()
    st0 = S._stat(table)
    cone, _ = GI.source_cone(table)
    t2 = np.sort(pd.read_parquet(GI.sidecar_paths(cone)['2pf'], columns=['source_id'])['source_id'].to_numpy(np.int64))
    cols = dtypes = None
    n = 0
    sids, tiles, hs, hidx, nul = [], set(), {}, hashlib.sha256(), {}
    nchunk = 0
    for c in _chunks(table, sem, _chunk_size()):
        if cols is None:
            cols = list(c.columns); dtypes = [str(t) for t in c.dtypes]
            hs = {k: hashlib.sha256() for k in cols}
            nul = {k: ([], []) for k, t in zip(cols, c.dtypes) if t == object}
        elif list(c.columns) != cols or [str(t) for t in c.dtypes] != dtypes:
            bad = [k for k, t in zip(c.columns, c.dtypes) if k not in cols or str(t) != dtypes[cols.index(k)]]
            raise S.StoreError(f'{table.name}: chunk {nchunk} columns / dtypes differ from the first chunk ({bad[:5]}): '
                               f'the streamed record would not be the whole-table one (BP3M_STORE_STREAM_REGISTER=0 reads it whole)')
        # 12-18 ps3s3: the whole frames have index 0..N-1 (X: _x_frame joins with ignore_index; C: _dr4_finish_rows resets it) and
        # every chunk reader resets its chunk's index, so the index hash uses rows n..n+len-1 directly (1137 / 1139 rc 1 were this)
        idx = np.arange(n, n + len(c), dtype=np.int64)
        hidx.update(idx.view(np.uint8).tobytes())
        for k in cols:
            hs[k].update(_colbytes(c[k]))
        sids.append(c['source_id'].to_numpy(np.int64).copy())
        tiles |= set(int(t) for t in np.unique(S.tile_ids(c['ra'].to_numpy(float), c['dec'].to_numpy(float))))
        for k, (pos, cod) in nul.items():
            v = c[k].to_numpy()
            isn = pd.isna(v)
            if isn.any():
                pos.append(np.flatnonzero(isn).astype(np.int64) + n); cod.append(_codes(v[isn]))
        n += len(c); nchunk += 1
        del c
    if cols is None:
        raise S.StoreError(f'{table.name}: no rows')
    if S._stat(table) != st0:
        raise S.StoreError(f'{table.name} changed while it was registered')
    sid = np.concatenate(sids); del sids
    n_t2 = len(t2)
    n_csv = int(n - n_t2)
    if not (sid[n_csv:] == t2).all():
        raise S.StoreError(f'{table}: the last {n_t2} rows are not the 2p_flagged rows')
    sidecar_cols = [c for c in pd.read_parquet(GI.sidecar_paths(cone)['extra']).columns if c != 'source_id']
    hdr = pd.read_csv(table, nrows=0).columns.tolist()
    nullkind = {}
    for k, (pos, cod) in nul.items():
        P = np.concatenate(pos) if pos else np.zeros(0, np.int64)
        C = np.concatenate(cod) if cod else np.zeros(0, np.int8)
        nullkind[k] = [_nullkind_from(C[P < n_csv]), _nullkind_from(C[P >= n_csv])]
    digest = {'rows': n, 'columns': cols, 'dtypes': dtypes, 'index': hidx.hexdigest(), 'cols': {k: hs[k].hexdigest() for k in cols}}
    r = {'format': S.FORMAT, 'field': field, 'table': str(table), 'sem': sem, 'table_stat': S._stat(table),
         'n_rows': int(n), 'columns': cols, 'dtypes': dtypes,
         'n_csv': n_csv,
         'nullkind': nullkind,
         'header': hdr, 'side_columns': sidecar_cols,
         'tiles': sorted(tiles),
         'digest': digest, 'seconds': round(time.time() - t0, 1), 'maxrss_gb': B.rss_gb(),
         'created': time.strftime('%F %T')}
    j.parent.mkdir(parents=True, exist_ok=True)
    tmp = s.with_name(s.name + f'.{os.getpid()}.npy')
    np.save(tmp, sid); os.link(tmp, s); tmp.unlink()
    r['sid_sha256'] = S._sha256(s)
    tmp = j.with_name(j.name + f'.{os.getpid()}')
    tmp.write_text(json.dumps(r, indent=1)); os.link(tmp, j); tmp.unlink()
    B.say(f'  registered {sem} {table.name}: {n:,} rows, {len(r["tiles"])} tiles, mixed-null object cols '
          f'{[c for c, k in r["nullkind"].items() if "mixed" in k]}, {r["seconds"]}s, maxrss {B.rss_gb()} GB (streamed, {nchunk} chunks)')
    return r


def install() -> None:
    """ensure_field (gaia_store_build) registers through register_table_streamed from now on in this process."""
    if B.register_table is not register_table_streamed:
        B.register_table = register_table_streamed
