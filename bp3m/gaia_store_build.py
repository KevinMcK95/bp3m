"""12-16 store3 (store1 prototype + mirror fill + new-field ensure): builder + field registration of the shared Gaia DR4 store (bp3m.gaia_store).  ssh jobs only.

  python -m bp3m.gaia_store_build key
  python -m bp3m.gaia_store_build build-field FIELD [--procs N] [--sem X,C]     tiles of the field's records (built if missing)
  python -m bp3m.gaia_store_build register FIELD [--sem X,C] [--lists a.json,b.json]
  python -m bp3m.gaia_store_build verify FIELD [--sem X,C]                      store read (whole tables) vs the recorded digests

Tile build = the field-cone code path on the tile's box, in a work folder of the store:
  1. bp3m.pipeline.download_gaia (local DR4 Parquet copy; G 0-22 + no-G rows; raw ASA table, dr4_select) + its DR4 input sidecar
     (manifest columns, n10 / n10_56, 2p_flagged rows) -- the same calls as a field's Step 1;
  2. d4kin inputs: store_tools/build_d4kin_v2d_store.py batch (= d4kin_1208 build_d4kin_v2d.py, the 12-09 rollout's builder with the
     RA-wrap and empty-window fixes), every spurious_signal TAP download (requested ids) + store3: the LOCAL mirror for the rest;
  3. gaia_d4k.build_copy (the copy CSV), X = gaia_d4k.correct(gaia_quality.read_gaia_csv(cone)), C = read_gaia_csv(copy);
     rows outside the tile's cell dropped, DROP_COLS dropped; X / C written as Parquet (zstd), tile.json with sha256; the tile dir is
     committed by one rename (an existing tile is never replaced).
Registration (once per table, from the field's CURRENT files): the table's row order (source_ids), columns, dtypes and null kinds,
the tiles it touches and a digest of the whole frame (identity reference).
store3: ensure_field(field, X, C) registers missing records and builds missing tiles (main process).  A NEW field works from its first
run: its cone / dr4extra / d4kin / d4k copy come from the regular Step 1 (local files only; gaia_d4k builds a missing d4kin sidecar
with spur_subset + the store3 builder), then are registered here."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import gaia_store as S

HERE = Path(__file__).parent
D4KIN_SCRIPT = HERE / 'store_tools' / 'build_d4kin_v2d_store.py'


def spur_pinned():
    """store4: the optional spurious_signal PIN (--gaia_spur_pinned DIR = env BP3M_GAIA_SPUR_PINNED): (DIR/spur_index, [every
    DIR/spur_fetch_*/ with done.json]) or None (then every id comes from the local mirror)."""
    d = os.environ.get('BP3M_GAIA_SPUR_PINNED')
    if not d:
        return None
    d = Path(d)
    idx = d / 'spur_index'
    if not (idx / 'index.json').is_file():
        raise S.StoreError(f'spurious_signal pin {d}: no spur_index/index.json')
    return idx, [p for p in sorted(d.glob('spur_fetch_*')) if (p / 'done.json').is_file()]


def require_local():
    """store4: tiles / registrations are built from LOCAL files only (--gaia_data_path); server mode is not implemented for the
    d4k inputs yet -- a hard error, never a silent skip."""
    from .pipeline import download_gaia_dr4_local as LQ
    if not LQ.enabled():
        raise S.StoreError('Gaia store: tiles are built from the local Gaia DR4 archive; pass --gaia_data_path PATH (server mode for '
                           'the d4k inputs is not implemented yet)')
CODE_FILES = ('gaia_store_build.py', 'gaia_quality.py', 'gaia_dr4_inputs.py', 'gaia_d4k.py', 'gaia_release.py', 'gaia_dr4_crowding.py',
              'pipeline/download_gaia.py', 'pipeline/download_gaia_dr4_local.py', 'gaia_dr4_local/gaia_dr4_local.py',
              'gaia_dr4_local/dr4_layout.py', 'store_tools/build_d4kin_v2d_store.py')
EPS_DEG = 1e-7
_DT_X = {'source_id': np.int64, 'SOURCE_ID': np.int64}
_DT_C = {'source_id': np.int64}


def say(s):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {s}", flush=True)


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)


def _sha(p):
    return S._sha256(p)


_KEY = None


def store_key() -> dict:
    global _KEY
    if _KEY is not None:
        return _KEY
    import pyarrow
    from . import gaia_d4k as D, gaia_dr4_inputs as GI, gaia_quality as GQ
    from .pipeline import download_gaia_dr4_local as LQ
    pkg = D.load()
    k = {'format': S.FORMAT, 'tile_deg': S.TILE_DEG, 'drop_cols': list(S.DROP_COLS),
         'd4k': {'version': pkg.version, 'manifest_sha256': pkg.manifest_sha256, 'module_sha256': pkg.module_sha256,
                 'policy': D.domain_policy(), 'build_version': D.BUILD_VERSION},
         'q0_package_sha256': GQ.verify_package(), 'dr4_input_manifest_sha256': GI.manifest_sha256(),
         'mirror': LQ.provenance(tables=('all_source_astrometry', 'all_source_photometry', 'all_source_flags', 'gaia_source',
                                         'spurious_signal')),
         'code_sha256': {n: _sha(HERE / n) for n in CODE_FILES},
         'spur_pinned': (None if spur_pinned() is None else
                         {'dir': str(spur_pinned()[0].parent), 'index_sha256': _sha(spur_pinned()[0] / 'index.json'),
                          'extra_done_sha256': {p.name: _sha(p / 'done.json') for p in spur_pinned()[1]}}),
         'pandas': pd.__version__, 'numpy': np.__version__, 'pyarrow': pyarrow.__version__}
    k['key'] = hashlib.sha256(json.dumps(k, sort_keys=True, default=str).encode()).hexdigest()
    _KEY = k
    return k


def _ensure_key_json():
    d = S.store_dir(); d.mkdir(parents=True, exist_ok=True)
    j = d / 'key.json'
    k = store_key()
    if j.exists():
        if json.loads(j.read_text())['key'] != k['key']:
            raise S.StoreError(f'{j}: another key in this directory')
        return
    tmp = d / f'.key.json.{os.getpid()}'
    tmp.write_text(json.dumps(k, indent=1, default=str))
    try:
        os.link(tmp, j)
    except FileExistsError:
        pass
    tmp.unlink()


# ── tile build ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _stage_cone(a):
    tid, work = a
    t0 = time.time()
    from .pipeline.download_gaia import download_gaia
    ra0, dec0, w, h = S.tile_box(tid)
    name = S.tile_name(tid)
    df = download_gaia(ra0, dec0, w + 2 * EPS_DEG, h + 2 * EPS_DEG, Path(work), name, min_gmag=0.0, max_gmag=None,
                       n_processes=1, quiet=True, gaia_release='dr4')
    n = len(df); del df
    cones = sorted(glob.glob(f'{work}/{name}/Gaia_dr4/*_gaia.csv'))
    if len(cones) != 1:
        raise S.StoreError(f'tile {name}: {len(cones)} cones in {work}')
    return tid, cones[0], n, round(time.time() - t0, 1), rss_gb()


def _stage_finish(a):
    tid, cone, tiles_root = a
    t0 = time.time()
    from . import gaia_d4k as D, gaia_quality as GQ
    name = S.tile_name(tid)
    final = Path(tiles_root) / name
    if (final / 'tile.json').exists():
        return tid, 'exists', 0, 0, rss_gb()
    copy = D.build_copy(cone, verbose=False)
    X, cnt = D.correct(GQ.read_gaia_csv(cone, dtype=_DT_X, what='gaia store tile'), cone)
    C = GQ.read_gaia_csv(copy, dtype=_DT_C, what='gaia store tile (copy)')
    if set(X['source_id']) != set(C['source_id']) or X['source_id'].duplicated().any():
        raise S.StoreError(f'tile {name}: X / C row sets differ or duplicate ids')
    inx = S.tile_ids(X['ra'].to_numpy(float), X['dec'].to_numpy(float)) == tid
    ids = X['source_id'].to_numpy(np.int64)[inx]
    X = X[inx].drop(columns=[c for c in S.DROP_COLS if c in X.columns]).reset_index(drop=True)
    C = C[C['source_id'].isin(ids).to_numpy()].drop(columns=[c for c in S.DROP_COLS if c in C.columns]).reset_index(drop=True)
    # 6p rows without spurious_signal inputs (tile parts outside every requested cone)
    side = D.sidecar_path(cone)
    uf = Path(str(side)[:-len('.parquet')] + '.unavailable.csv')
    un = np.zeros(0, np.int64)
    if uf.exists():
        U = pd.read_csv(uf, dtype={'source_id': np.int64})
        un = np.intersect1d(U.loc[U.reason == 'spurious_signal_not_requested_6p', 'source_id'].to_numpy(np.int64), ids)
    tmp = Path(tiles_root) / f'.{name}.tmp.{os.getpid()}'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    X.to_parquet(tmp / 'X.parquet', index=False, compression='zstd', row_group_size=8192)
    C.to_parquet(tmp / 'C.parquet', index=False, compression='zstd', row_group_size=8192)
    files = ['X.parquet', 'C.parquet']
    if len(un):
        np.save(tmp / 'unrequested.npy', un); files.append('unrequested.npy')
    qj = json.loads(Path(cone[:-len('.csv')] + '.query.json').read_text())
    dj = json.loads(Path(str(side)[:-len('.parquet')] + '.json').read_text())
    meta = {'format': S.FORMAT, 'tid': int(tid), 'name': name, 'box': S.tile_box(tid), 'n_rows': {'X': len(X), 'C': len(C)},
            'columns': {'X': list(X.columns), 'C': list(C.columns)}, 'dtypes': {'X': [str(t) for t in X.dtypes], 'C': [str(t) for t in C.dtypes]},
            'n_unrequested': int(len(un)), 'sha256': {f: _sha(tmp / f) for f in files},
            'bytes': {f: (tmp / f).stat().st_size for f in files},
            'source': {'query': {k: qj.get(k) for k in ('ra', 'dec', 'search_width', 'search_height', 'min_gmag', 'max_gmag', 'n_rows',
                                                         'gaia_access', 'tables')},
                       'd4kin': {k: dj.get(k) for k in ('script_sha256', 'definitions_version', 'unavailable_reasons', 'n_rows')},
                       'd4k_counts': cnt.get('status')},
            'key': store_key()['key'], 'built': time.strftime('%F %T'), 'seconds_finish': round(time.time() - t0, 1),
            'finish_maxrss_gb': rss_gb()}
    (tmp / 'tile.json').write_text(json.dumps(meta, indent=1, default=str))
    try:
        os.rename(tmp, final)
        how = 'built'
    except OSError:
        shutil.rmtree(tmp)                                   # another process committed it first: theirs is kept (validated)
        S.tile_meta(tid)
        how = 'exists (concurrent)'
    return tid, how, len(X), round(time.time() - t0, 1), rss_gb()


def spur_subset(work: Path, cones) -> "tuple[str, list]":
    """The spurious_signal index and every extra download restricted to the build's targets (cone + 2p_flagged ids of the tile
    cones): the d4kin builder only LOOKS UP its targets (requested?, row values), so the values are those of the full files; the
    full files are ~3 GB and the builder held ~12+ GB with all five extras.  Written under the work folder (done.json counts of the
    subset; the originals' sha256 are in the store key)."""
    import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
    from . import gaia_dr4_inputs as GI
    ids = []
    for c in cones:
        ids.append(pd.read_csv(c, usecols=['source_id'], dtype={'source_id': np.int64})['source_id'].to_numpy(np.int64))
        q = GI.sidecar_paths(Path(c))['2pf']
        if Path(q).exists():
            ids.append(pd.read_parquet(q, columns=['source_id'])['source_id'].to_numpy(np.int64))
    tg = np.unique(np.concatenate(ids)) if ids else np.zeros(0, np.int64)
    def _in(a):
        k = np.minimum(np.searchsorted(tg, a), max(len(tg) - 1, 0))
        return (tg[k] == a) if len(tg) else np.zeros(len(a), bool)
    pin = spur_pinned()
    if pin is None:
        return None, []                     # store4: no pin -> every target from the local mirror
    base = work / 'spur_subset' / 'spur_index'; base.mkdir(parents=True)
    src = pin[0]
    req = np.load(src / 'requested_ids.npy'); np.save(base / 'requested_ids.npy', req[_in(req)]); del req
    rid = np.load(src / 'rows_source_id.npy'); m = _in(rid); np.save(base / 'rows_source_id.npy', rid[m]); del rid
    for f in ('rows_astro_n_obs', 'rows_sig35'):
        np.save(base / f'{f}.npy', np.load(src / f'{f}.npy', mmap_mode='r')[m])
    shutil.copy2(src / 'index.json', base / 'index.json')
    vs = pa.array(tg)
    extra = []
    for d in pin[1]:
        o = work / 'spur_subset' / Path(d).name; o.mkdir()
        rq = np.load(Path(d) / 'request_ids.npy'); rq = rq[_in(rq)]; np.save(o / 'request_ids.npy', rq)
        pf = pq.ParquetFile(Path(d) / 'rows.parquet')
        parts = []
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g)
            t = t.filter(pc.is_in(t['source_id'], value_set=vs))
            if t.num_rows:
                parts.append(t)
        T = pa.concat_tables(parts) if parts else pf.read_row_group(0).slice(0, 0)
        pq.write_table(T, o / 'rows.parquet')
        dj = json.loads((Path(d) / 'done.json').read_text())
        (o / 'done.json').write_text(json.dumps(dict(dj, n_ids=int(len(rq)), n_rows=int(T.num_rows),
                                                     store_subset_of=str(d), store_subset_targets=int(len(tg))), indent=1))
        if (Path(d) / 'request.json').exists():
            shutil.copy2(Path(d) / 'request.json', o / 'request.json')
        extra.append(str(o))
    say(f'  [2 spur subset] {len(tg):,} targets; base requested {len(np.load(base / "requested_ids.npy")):,}, rows '
        f'{int(m.sum()):,}; maxrss {rss_gb()} GB')
    return str(base), extra


def build_tiles(tids, procs: int = 4, keep_work: bool = False) -> dict:
    """Build every missing tile of tids (never replaces one).  Returns timing / counts."""
    import multiprocessing as mp
    require_local()
    _ensure_key_json()
    sd = S.store_dir()
    tiles_root = sd / 'tiles'; tiles_root.mkdir(exist_ok=True)
    todo = sorted(t for t in set(int(x) for x in tids) if not (tiles_root / S.tile_name(t) / 'tile.json').exists())
    rep = {'n_tiles': len(set(tids)), 'n_todo': len(todo)}
    say(f'gaia store {sd.name}: {len(set(tids))} tile(s), {len(todo)} to build, procs {procs}')
    if not todo:
        return rep
    work = sd / 'work' / f"{time.strftime('%m%d_%H%M%S')}_{os.getpid()}"
    work.mkdir(parents=True)
    ctx = mp.get_context('forkserver')
    T0 = time.time(); cones = {}
    with ctx.Pool(procs) as P:
        for i, (tid, cone, n, s, mx) in enumerate(P.imap_unordered(_stage_cone, [(t, str(work)) for t in todo]), 1):
            cones[tid] = cone
            say(f'  [1 cone] {i}/{len(todo)} {S.tile_name(tid)}: {n:,} rows, {s:.0f}s, worker maxrss {mx} GB')
    rep['s_cone'] = round(time.time() - T0, 1)
    lst = work / 'd4kin_list.tsv'
    lst.write_text(''.join(f'cache\t{cones[t]}\n' for t in todo))
    T1 = time.time()
    sub_base, sub_extra = spur_subset(work, [cones[t] for t in todo])
    rep['s_spur_subset'] = round(time.time() - T1, 1)
    cmd = [sys.executable, '-u', str(D4KIN_SCRIPT), 'batch', str(lst), '--procs', str(procs), '--min-avail-gb', '8'] + \
          (['--spur-extra', *sub_extra] if sub_extra else [])
    say(f'  [2 d4kin] {" ".join(cmd)}')
    env = {k: v for k, v in os.environ.items() if k != 'BP3M_STORE_SPUR_INDEX'}
    if sub_base:
        env['BP3M_STORE_SPUR_INDEX'] = sub_base
    rc = subprocess.call(cmd, stdin=subprocess.DEVNULL, env=env)
    if rc != 0:
        raise S.StoreError(f'd4kin batch rc={rc} (tiles not committed; work folder {work} kept)')
    rep['s_d4kin'] = round(time.time() - T1, 1)
    T2 = time.time(); nrow = 0
    with ctx.Pool(procs) as P:
        for i, (tid, how, n, s, mx) in enumerate(P.imap_unordered(_stage_finish, [(t, cones[t], str(tiles_root)) for t in todo]), 1):
            nrow += n
            say(f'  [3 finish] {i}/{len(todo)} {S.tile_name(tid)}: {how}, {n:,} rows, {s:.0f}s, worker maxrss {mx} GB')
    rep['s_finish'] = round(time.time() - T2, 1); rep['rows'] = nrow; rep['s_total'] = round(time.time() - T0, 1)
    if not keep_work:
        for f in list(work.rglob('*')):
            if f.is_file() and f.suffix in ('.csv', '.parquet') and not f.name.endswith('.unavailable.csv'):
                f.unlink()
    rep['work'] = str(work)
    return rep


# ── registration ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _nullkind(x: pd.Series) -> "str | None":
    if x.dtype != object:
        return None
    v = x.to_numpy()
    isn = pd.isna(v)
    if not isn.any():
        return None
    kinds = set()
    for e in v[isn][:200000]:
        kinds.add('none' if e is None else ('na' if e is pd.NA else 'nan'))
    return kinds.pop() if len(kinds) == 1 else 'mixed'


def field_tables(field: str, lists=None) -> dict:
    """{'X': cones of the cross-match glob, 'C': d4k copies of the field's Gaia list(s)} (paths as the consumers see them)."""
    from . import gaia_d4k as D
    from . import gaia_release as GR
    gd = Path(field) / GR.subdir()
    X = sorted(glob.glob(str(gd / '*_gaia.csv')))
    lists = lists or sorted(glob.glob(str(gd / f'{field}_gaia_files*.json')))
    C = []
    for l in lists:
        for p in json.loads(Path(l).read_text()):
            p = Path(p) if Path(p).is_absolute() else Path(field).parent / p
            c = D.copy_path(p)
            if not c.exists():
                raise S.StoreError(f'{field}: d4k copy {c} missing (built by the current path first)')
            if str(c) not in C:
                C.append(str(c))
    return {'X': X, 'C': C}


def _x_frame(f):
    from gaia_cross_match.cross_match import _xm_build
    r = _xm_build(f, _DT_X)
    if isinstance(r[0], list):
        parts = r[0]
        cols = list(parts[0].columns)
        out = {c: pd.concat([q.pop(c) for q in parts], ignore_index=True) for c in cols}
        return pd.DataFrame(out, copy=False)
    return r[0]


def register_table(field: str, table, sem: str) -> dict:
    from . import gaia_dr4_inputs as GI, gaia_quality as GQ
    table = Path(os.path.abspath(table))
    j, s = S.record_paths(field, table, sem)
    if j.exists():
        r = json.loads(j.read_text())
        if r['table_stat'] == S._stat(table):
            say(f'  record exists: {j.name}')
            return r
        raise S.StoreError(f'{j}: record of an older {table.name} (never overwritten; remove it by hand if intended)')
    t0 = time.time()
    df = _x_frame(str(table)) if sem == 'X' else GQ.read_gaia_csv(table, dtype=_DT_C, what='gaia store registration')
    cone, _ = GI.source_cone(table)
    n_t2 = len(pd.read_parquet(GI.sidecar_paths(cone)['2pf'], columns=['source_id']))
    n_csv = int(len(df) - n_t2)
    if not (df['source_id'].to_numpy(np.int64)[n_csv:] == np.sort(pd.read_parquet(GI.sidecar_paths(cone)['2pf'], columns=['source_id'])
                                                                     ['source_id'].to_numpy(np.int64))).all():
        raise S.StoreError(f'{table}: the last {n_t2} rows are not the 2p_flagged rows')
    sidecar_cols = [c for c in pd.read_parquet(GI.sidecar_paths(cone)['extra']).columns if c != 'source_id']
    hdr = pd.read_csv(table, nrows=0).columns.tolist()
    sid = df['source_id'].to_numpy(np.int64)
    r = {'format': S.FORMAT, 'field': field, 'table': str(table), 'sem': sem, 'table_stat': S._stat(table),
         'n_rows': int(len(df)), 'columns': list(df.columns), 'dtypes': [str(t) for t in df.dtypes],
         'n_csv': n_csv,
         'nullkind': {c: [_nullkind(df[c].iloc[:n_csv]), _nullkind(df[c].iloc[n_csv:])] for c in df.columns if df[c].dtype == object},
         'header': hdr, 'side_columns': sidecar_cols,
         'tiles': sorted(int(t) for t in np.unique(S.tile_ids(df['ra'].to_numpy(float), df['dec'].to_numpy(float)))),
         'digest': S.frame_digest(df), 'seconds': round(time.time() - t0, 1), 'maxrss_gb': rss_gb(),
         'created': time.strftime('%F %T')}
    j.parent.mkdir(parents=True, exist_ok=True)
    tmp = s.with_name(s.name + f'.{os.getpid()}.npy')
    np.save(tmp, sid); os.link(tmp, s); tmp.unlink()
    r['sid_sha256'] = S._sha256(s)
    tmp = j.with_name(j.name + f'.{os.getpid()}')
    tmp.write_text(json.dumps(r, indent=1)); os.link(tmp, j); tmp.unlink()
    say(f'  registered {sem} {table.name}: {len(df):,} rows, {len(r["tiles"])} tiles, mixed-null object cols '
        f'{[c for c, k in r["nullkind"].items() if "mixed" in k]}, {r["seconds"]}s, maxrss {rss_gb()} GB')
    del df
    return r


def ensure_field(field: str, X=(), C=(), procs: "int | None" = None) -> dict:
    """store3: a record for every table (registered from the field's current files if missing) and every tile the records touch
    (built if missing).  MAIN process only (tile builds use a process pool and a d4kin subprocess).  Concurrent runs: records are
    linked atomically (the first wins, the other is validated on load); tiles are committed by one rename (an existing tile is kept)."""
    t0 = time.time()
    require_local()
    _ensure_key_json()
    procs = int(procs or os.environ.get('BP3M_GAIA_STORE_PROCS', '4'))
    tids, n_reg = set(), 0
    for sem, tabs in (('X', X), ('C', C)):
        for t in tabs:
            t = Path(os.path.abspath(t))
            j, _ = S.record_paths(field, t, sem)
            if not j.exists():
                try:
                    register_table(field, t, sem)
                    n_reg += 1
                except FileExistsError:
                    say(f'  record of {t.name} ({sem}) linked by a concurrent run: validated on load')
            tids |= set(S.load_record(field, t, sem)['tiles'])
    todo = sorted(t for t in tids if not (S.tile_dir(t) / 'tile.json').exists())
    rep = {'field': field, 'n_tables': len(X) + len(C), 'n_registered': n_reg, 'n_tiles': len(tids), 'n_tiles_to_build': len(todo)}
    if todo:
        rep['build'] = build_tiles(todo, procs)
    rep['seconds'] = round(time.time() - t0, 1); rep['maxrss_gb'] = rss_gb()
    say(f'gaia store ensure {field}: {json.dumps(rep, default=str)}')
    return rep


def verify_table(field: str, table, sem: str) -> dict:
    """Store read of the whole table vs the record's digest (DROP_COLS excluded from the comparison)."""
    t0 = time.time()
    r = S.load_record(field, table, sem)
    df, pos = S.cone_rows(field, table, sem)
    d = S.frame_digest(df)
    ref = r['digest']
    cols = [c for c in ref['columns'] if c not in S.DROP_COLS]
    diff = [k for k in ('rows', 'index') if d[k] != ref[k]]
    if d['columns'] != cols:
        diff.append('columns')
    dt_ref = dict(zip(ref['columns'], ref['dtypes'])); dt = dict(zip(d['columns'], d['dtypes']))
    diff += [f'dtype:{c}' for c in cols if dt.get(c) != dt_ref[c]]
    diff += [c for c in cols if d['cols'].get(c) != ref['cols'][c]]
    out = {'table': Path(table).name, 'sem': sem, 'rows': d['rows'], 'n_cols_compared': len(cols), 'differ': diff,
           'seconds': round(time.time() - t0, 1), 'maxrss_gb': rss_gb()}
    if diff:
        out['detail'] = _diff_detail(field, table, sem, df, [c for c in diff if c in cols])
    return out


def _diff_detail(field, table, sem, df, cols):
    """number of differing rows per differing column (vs a fresh current-path read) -- diagnostics only."""
    from . import gaia_quality as GQ
    ref = _x_frame(str(table)) if sem == 'X' else GQ.read_gaia_csv(table, dtype=_DT_C, what='verify')
    out = {}
    for c in cols[:30]:
        a, b = ref[c].reset_index(drop=True), df[c].reset_index(drop=True)
        try:
            ne = ~((a == b) | (a.isna() & b.isna()))
            out[c] = {'n_differ': int(ne.sum()), 'dtype_ref': str(a.dtype), 'dtype_store': str(b.dtype),
                      'first': [[str(x), str(y)] for x, y in zip(a[ne].head(3), b[ne].head(3))]}
        except Exception as e:
            out[c] = {'error': str(e)[:200]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['key', 'register', 'build-field', 'verify', 'ensure'])
    ap.add_argument('field', nargs='?')
    ap.add_argument('--sem', default='X,C'); ap.add_argument('--lists', default=None); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--keep-work', action='store_true'); ap.add_argument('--out', default=None)
    ap.add_argument('--store-path', default=None, help='store folder (= bp3m_run --gaia_store_path; env BP3M_GAIA_STORE_ROOT)')
    A = ap.parse_args(argv)
    S.set_root(A.store_path, None)
    from . import gaia_d4k as D
    D.set_package(os.environ['BP3M_GAIA_D4K_PACKAGE']); D.set_domain_policy(os.environ.get('BP3M_GAIA_D4K_DOMAIN', 'exclude'))
    if A.mode == 'key':
        k = store_key(); print(json.dumps(k, indent=1, default=str)); print(S.store_dir()); return 0
    sems = A.sem.split(',')
    lists = A.lists.split(',') if A.lists else None
    T = field_tables(A.field, lists)
    rep = {'field': A.field, 'mode': A.mode, 'store': str(S.store_dir())}
    t0 = time.time()
    if A.mode == 'register':
        rep['tables'] = {sem: [register_table(A.field, t, sem)['n_rows'] for t in T[sem]] for sem in sems}
    elif A.mode == 'build-field':
        tids = set()
        for sem in sems:
            for t in T[sem]:
                tids |= set(S.load_record(A.field, t, sem)['tiles'])
        rep['build'] = build_tiles(sorted(tids), A.procs, A.keep_work)
        rep['disk_bytes'] = {'tiles_of_field': int(sum(sum(S.tile_meta(t)['bytes'].values()) for t in tids))}
    elif A.mode == 'ensure':
        rep['ensure'] = ensure_field(A.field, T['X'] if 'X' in sems else (), T['C'] if 'C' in sems else (), A.procs)
    elif A.mode == 'verify':
        rep['verify'] = [verify_table(A.field, t, sem) for sem in sems for t in T[sem]]
    rep['seconds'] = round(time.time() - t0, 1); rep['maxrss_gb'] = rss_gb()
    print('REPORT ' + json.dumps(rep, default=str), flush=True)
    if A.out:
        Path(A.out).write_text(json.dumps(rep, indent=1, default=str))
    if A.mode == 'verify' and any(v['differ'] for v in rep['verify']):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
