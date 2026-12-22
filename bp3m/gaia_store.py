"""12-16 store1 PROTOTYPE (BP3M_GAIA_STORE=1 with BP3M_RAMFIX=1; default OFF): a shared, sky-tiled store of the d4k-corrected Gaia
DR4 table, read by footprint instead of loading each field's whole cone table.

Layout (root = --gaia_store_path = env BP3M_GAIA_STORE_ROOT; store5: no built-in default, bp3m_run / Euclid prep default to
<base data dir>/gaia_store):
  <root>/d4k_<ver>_<policy>_<key16>/key.json                 every input of the key (see gaia_store_build.store_key)
                                    tiles/<tid>/X.parquet       rows as the cross-match sees them: gaia_d4k.correct(read_gaia_csv(cone))
                                    tiles/<tid>/C.parquet       rows as indv / Euclid see them: read_gaia_csv(the d4k copy CSV)
                                    tiles/<tid>/tile.json       box, rows, sha256 of every file, build provenance
                                    tiles/<tid>/unrequested.npy 6p rows never requested from spurious_signal (no scan inputs)
                                    fields/<field>/<stem>.<X|C>.json + .sid.npy   per-cone record (row order, columns, dtypes)
Tiles = coordinate boxes of a fixed grid (dec bands of TILE_DEG; per band n_ra = floor(360 cos(poleward edge) / TILE_DEG) RA cells).
Each tile is built (gaia_store_build) with the SAME code path as a field cone (download_gaia local box -> DR4 sidecar -> d4kin ->
d4k copy -> q0), so every per-star value is the one a cone holding that star gets; a tile keeps only the rows whose (ra, dec) fall
in its cell (half-open).  Columns: the audited droppable set (DROP_COLS) is not stored.

Per-cone record: the cone's rows in its own order (source_id list = the field-wide step input: first-cone-wins dedup), and the
columns / dtypes of the table the current path reads (CSV dtype inference depends on the whole cone), so the reader returns the
same frame: rows from the tiles, put in the cone's order, cast to the cone's dtypes.  A footprint (discs) restricts the rows read.

Rules: never overwritten (a tile dir is committed by one rename; an existing one wins and is validated); every file's sha256 is
checked on first read in a process; a record whose cone changed (size / mtime / md5) is refused; a row of a record missing from its
tiles, or a row the tile lists as unrequested, is a HARD error (no fallback)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ENV = 'BP3M_GAIA_STORE'
ENV_ROOT = 'BP3M_GAIA_STORE_ROOT'
FORMAT = 'bp3m.gaia_store tiles v1'
TILE_DEG = 0.25
N_BANDS = int(round(180 / TILE_DEG))
FOOTPRINT_PAD_DEG = 5.0 / 3600            # superset pad on every disc (the consumers re-select exactly)
DROP_COLS = ('l', 'b', 'ecl_lat', 'unreliable_astrometry', 'spurious_class', 'duplicated_source', 'blended', 'astrometric_primary_flag',
             'astrometric_chi2_al', 'astrometric_excess_noise', 'astrometric_n_obs_al', 'astrometric_n_good_obs_al',
             'astrometric_matched_transits', 'matched_transits', 'blended_transits', 'mean_parallax_factor_al', 'ipd_frac_odd_win',
             'ipd_frac_high_gof', 'sea_env_flag', 'phot_g_mean_flux_error', 'phot_bp_mean_flux_error', 'phot_rp_mean_flux_error',
             'phot_bp_n_blended_transits', 'phot_rp_n_blended_transits', 'phot_bp_n_contaminated_transits',
             'phot_rp_n_contaminated_transits', 'phot_g_n_obs', 'phot_bp_n_obs', 'phot_rp_n_obs', 'unreliable_g', 'unreliable_bp',
             'unreliable_rp', 'nu_eff', 'nu_eff_error', 'in_galaxy_candidates', 'phot_variable_flag', 'classprob_dsc_combmod_star',
             'ra_pseudocolour_corr', 'dec_pseudocolour_corr', 'phot_bp_rp_flux_ratio_dr4')


class StoreError(RuntimeError):
    pass


def enabled() -> bool:
    return os.environ.get(ENV) == '1' and os.environ.get('BP3M_RAMFIX') == '1'


def root() -> Path:
    """store5: the store folder from --gaia_store_path (env BP3M_GAIA_STORE_ROOT); unset is a hard error (no hidden default)."""
    r = os.environ.get(ENV_ROOT)
    if not r:
        raise StoreError('Gaia store: no store folder (pass --gaia_store_path PATH, env BP3M_GAIA_STORE_ROOT)')
    return Path(r)


def set_root(path, base_dir=None) -> Path:
    """store5: resolve the store folder once per run: PATH (--gaia_store_path), else env BP3M_GAIA_STORE_ROOT, else
    <base_dir>/gaia_store.  A PATH that differs from the env, or a folder inside the local Gaia archive (read-only), is a hard error."""
    env = os.environ.get(ENV_ROOT)
    if path:
        p = Path(path).resolve()
        if env and Path(env).resolve() != p:
            raise StoreError(f'--gaia_store_path {p} differs from the environment {ENV_ROOT}={env}')
    elif env:
        p = Path(env).resolve()
    elif base_dir is not None:
        p = (Path(base_dir) / 'gaia_store').resolve()
    else:
        raise StoreError('Gaia store: no store folder (pass --gaia_store_path PATH, env BP3M_GAIA_STORE_ROOT)')
    g = os.environ.get('GAIA_DR4_ROOT')
    if g and (p == Path(g).resolve() or Path(g).resolve() in p.parents):
        raise StoreError(f'Gaia store folder {p} is inside the read-only Gaia archive {g}')
    os.environ[ENV_ROOT] = str(p)
    return p


# ── grid ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def n_ra(band: int) -> int:
    lo = -90.0 + band * TILE_DEG
    edge = max(abs(lo), abs(lo + TILE_DEG))
    return max(1, int(math.floor(360.0 * math.cos(math.radians(min(edge, 90.0))) / TILE_DEG)))


_NRA = np.array([n_ra(b) for b in range(N_BANDS)], np.int64)


def tile_ids(ra, dec) -> np.ndarray:
    """Tile id (int64 = band * 10000 + ra cell) of each position; half-open cells."""
    ra = np.mod(np.asarray(ra, float), 360.0); dec = np.asarray(dec, float)
    b = np.clip(np.floor((dec + 90.0) / TILE_DEG).astype(np.int64), 0, N_BANDS - 1)
    n = _NRA[b]
    i = np.minimum(np.floor(ra / (360.0 / n)).astype(np.int64), n - 1)
    return b * 10000 + i


def tile_box(tid: int):
    """(ra0, dec0, w, h) of a tile's cell."""
    b, i = divmod(int(tid), 10000)
    w = 360.0 / _NRA[b]
    return (i + 0.5) * w, -90.0 + (b + 0.5) * TILE_DEG, float(w), TILE_DEG


def tile_name(tid: int) -> str:
    b, i = divmod(int(tid), 10000)
    return f'b{b:03d}_r{i:04d}'


def tiles_for_disc(ra, dec, r_deg) -> set:
    """Tiles whose cell may hold a point within r_deg of (ra, dec) (bounding-box test, conservative)."""
    out = set()
    d_lo, d_hi = max(-90.0, dec - r_deg), min(90.0, dec + r_deg)
    for b in range(int(np.clip(math.floor((d_lo + 90) / TILE_DEG), 0, N_BANDS - 1)),
                   int(np.clip(math.floor((d_hi + 90) / TILE_DEG), 0, N_BANDS - 1)) + 1):
        n = int(_NRA[b]); w = 360.0 / n
        edge = max(abs(d_lo), abs(d_hi))
        if edge + 1e-9 >= 89.9 or n == 1:
            out.update(b * 10000 + i for i in range(n)); continue
        dra = r_deg / max(math.cos(math.radians(edge)), 1e-6)
        if dra >= 180:
            out.update(b * 10000 + i for i in range(n)); continue
        i0 = int(math.floor(((ra - dra) % 360.0) / w)); i1 = int(math.floor(((ra + dra) % 360.0) / w))
        k = i0
        while True:
            out.add(b * 10000 + min(k, n - 1))
            if k == i1:
                break
            k = (k + 1) % n
    return out


def _uvec(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


class Footprint:
    """Union of discs (ra, dec, r_deg); every disc padded by FOOTPRINT_PAD_DEG (superset: consumers re-select)."""

    def __init__(self, discs):
        self.discs = [(float(a), float(d), float(r) + FOOTPRINT_PAD_DEG) for a, d, r in discs]

    def tiles(self) -> set:
        s = set()
        for a, d, r in self.discs:
            s |= tiles_for_disc(a, d, r)
        return s

    def mask(self, ra, dec) -> np.ndarray:
        n = len(ra)
        m = np.zeros(n, bool)
        if n == 0 or not self.discs:
            return m
        from scipy.spatial import cKDTree
        t = cKDTree(_uvec(ra, dec))
        for a, d, r in self.discs:
            idx = t.query_ball_point(_uvec([a], [d])[0], 2.0 * math.sin(math.radians(min(r, 180.0)) / 2.0))
            if idx:
                m[np.asarray(idx, int)] = True
        return m

    def describe(self) -> str:
        return f'{len(self.discs)} disc(s), {len(self.tiles())} tile(s)'


# ── store directory / key ──────────────────────────────────────────────────────────────────────────────────────────────────────
_STORE_DIR = None


def store_dir() -> Path:
    """The store directory of the current key (computed once per process; key.json written by the builder only)."""
    global _STORE_DIR
    if _STORE_DIR is None:
        from .gaia_store_build import store_key
        k = store_key()
        _STORE_DIR = root() / f"d4k_{k['d4k']['version']}_{k['d4k']['policy']}_{k['key'][:16]}"
    return _STORE_DIR


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


_VALID = set()


def tile_dir(tid) -> Path:
    return store_dir() / 'tiles' / tile_name(tid)


def tile_meta(tid) -> dict:
    d = tile_dir(tid)
    j = d / 'tile.json'
    if not j.is_file():
        raise StoreError(f'gaia store: tile {tile_name(tid)} not built ({d}); build it with gaia_store_build (no fallback)')
    m = json.loads(j.read_text())
    if m.get('format') != FORMAT or int(m.get('tid', -1)) != int(tid):
        raise StoreError(f'gaia store: {j} is not a {FORMAT} tile {tid}')
    if str(d) not in _VALID:
        for n, s in m['sha256'].items():
            if _sha256(d / n) != s:
                raise StoreError(f'gaia store: {d / n} sha256 differs from tile.json (corrupted tile: never replaced silently)')
        _VALID.add(str(d))
    return m


_TCACHE = {}
_TCACHE_ORDER = []
_TCACHE_MAX = int(os.environ.get('BP3M_GAIA_STORE_TILE_CACHE', '6'))


def tile_frame(tid, sem: str, columns) -> pd.DataFrame:
    """Rows of one tile (sem 'X' or 'C'), the given columns (+ source_id, ra, dec), as stored.  A small LRU of decoded tiles."""
    import pyarrow.parquet as pq
    m = tile_meta(tid)
    have = m['columns'][sem]
    cols = list(dict.fromkeys(['source_id', 'ra', 'dec'] + [c for c in columns if c in have]))
    key = (int(tid), sem, tuple(cols))
    if key in _TCACHE:
        _TCACHE_ORDER.remove(key); _TCACHE_ORDER.append(key)
        return _TCACHE[key]
    t = pq.read_table(tile_dir(tid) / f'{sem}.parquet', columns=cols)
    df = t.to_pandas()
    del t
    _TCACHE[key] = df; _TCACHE_ORDER.append(key)
    while len(_TCACHE_ORDER) > _TCACHE_MAX:
        _TCACHE.pop(_TCACHE_ORDER.pop(0), None)
    return df


def tile_unrequested(tid) -> np.ndarray:
    m = tile_meta(tid)
    if not m.get('n_unrequested'):
        return np.zeros(0, np.int64)
    return np.load(tile_dir(tid) / 'unrequested.npy')


# ── per-cone records ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _stat(p) -> dict:
    s = os.stat(p)
    return {'size': int(s.st_size), 'mtime_ns': int(s.st_mtime_ns)}


def record_paths(field: str, table, sem: str):
    stem = Path(table).name[:-len('.csv')]
    d = store_dir() / 'fields' / field
    return d / f'{stem}.{sem}.json', d / f'{stem}.{sem}.sid.npy'


_RCACHE = {}


def load_record(field: str, table, sem: str) -> dict:
    """The record of one table (sem X: a cone as the cross-match reads it; C: a d4k copy as indv / Euclid read it)."""
    table = Path(os.path.abspath(table))
    k = (field, str(table), sem)
    if k in _RCACHE:
        return _RCACHE[k]
    j, s = record_paths(field, table, sem)
    if not j.is_file() or not s.is_file():
        raise StoreError(f'gaia store: no {sem} record of {table.name} for {field} ({j}); register the field with '
                         f'gaia_store_build register (no fallback)')
    r = json.loads(j.read_text())
    st = _stat(table)
    if r['table_stat'] != st:
        raise StoreError(f'gaia store: {table.name} changed since its record was made ({r["table_stat"]} -> {st}): re-register')
    if r['sid_sha256'] != _sha256(s):
        raise StoreError(f'gaia store: {s} sha256 differs from its record')
    r['sid'] = np.load(s)
    if len(r['sid']) != r['n_rows']:
        raise StoreError(f'gaia store: {s}: {len(r["sid"])} ids, record says {r["n_rows"]}')
    o = np.argsort(r['sid'], kind='mergesort')
    r['_sorted'] = r['sid'][o]; r['_order'] = o
    _RCACHE[k] = r
    return r


_NULL = {'nan': np.nan, 'none': None, 'na': pd.NA}


def _cast(df: pd.DataFrame, cols, dtypes, nullkind, pos, n_csv) -> pd.DataFrame:
    """Columns in the table's dtypes; object-column nulls as the table holds them (per part: CSV rows / 2p_flagged rows)."""
    out = {}
    part = np.asarray(pos) >= n_csv
    for c, t in zip(cols, dtypes):
        if c not in df.columns:
            continue
        x = df[c]
        if str(x.dtype) != t:
            if t in ('int64', 'int32', 'int8', 'int16', 'uint8') and x.isna().any():
                raise StoreError(f'gaia store: column {c} has nulls in the rows read but the table reads it as {t}')
            x = x.astype(t if t != 'object' else object)
        if t == 'object':
            isn = x.isna().to_numpy()
            if isn.any():
                v = x.to_numpy(dtype=object, copy=True)
                for j, nk in enumerate(nullkind.get(c, [None, None])):
                    m = isn & (part if j else ~part)
                    if not m.any():
                        continue
                    if nk not in _NULL:
                        raise StoreError(f'gaia store: object column {c}: null kind {nk!r} of the table cannot be rebuilt')
                    v[m] = _NULL[nk]
                x = pd.Series(v, index=x.index, dtype=object, name=c)
        out[c] = x
    return pd.DataFrame(out, copy=False)


def cone_rows(field: str, table, sem: str, footprint: "Footprint | None" = None, columns=None, positions=None):
    """(frame, positions) of one table's rows as its current reader returns them -- in the table's row order, its columns
    (minus DROP_COLS, or `columns` if given) and dtypes -- restricted to the footprint and/or to the given row positions.
    positions: the row positions in the table of the returned rows (int64, increasing)."""
    r = load_record(field, table, sem)
    cols = [c for c in r['columns'] if c not in DROP_COLS and (columns is None or c in columns)]
    tiles = set(int(t) for t in r['tiles'])
    if footprint is not None:
        tiles &= footprint.tiles()
    parts, pos = [], []
    for tid in sorted(tiles):
        df = tile_frame(tid, sem, cols)
        s = df['source_id'].to_numpy(np.int64)
        if len(r['_sorted']):
            k = np.minimum(np.searchsorted(r['_sorted'], s), len(r['_sorted']) - 1)
            hit = r['_sorted'][k] == s
        else:
            k = np.zeros(len(s), np.int64); hit = np.zeros(len(s), bool)
        if footprint is not None:
            hit &= footprint.mask(df['ra'].to_numpy(float), df['dec'].to_numpy(float))
        p = r['_order'][k[hit]]
        if positions is not None:
            hit2 = np.isin(p, positions)
            p = p[hit2]
            sel = np.flatnonzero(hit)[hit2]
        else:
            sel = np.flatnonzero(hit)
        if len(sel):
            un = tile_unrequested(tid)
            if len(un) and np.isin(s[sel], un).any():
                raise StoreError(f'gaia store: {table} rows in tile {tile_name(tid)} lack the spurious_signal inputs the cone has')
            parts.append(df.iloc[sel]); pos.append(p)
    if parts:
        df = pd.concat(parts, ignore_index=True)
        pos = np.concatenate(pos).astype(np.int64)
    else:
        df = tile_frame(sorted(r['tiles'])[0], sem, cols).iloc[0:0] if r['tiles'] else pd.DataFrame({c: [] for c in cols})
        pos = np.zeros(0, np.int64)
    if len(np.unique(pos)) != len(pos):
        raise StoreError(f'gaia store: {table}: a row found in two tiles')
    if footprint is None and positions is None and len(pos) != r['n_rows']:
        raise StoreError(f'gaia store: {table}: {r["n_rows"] - len(pos)} of {r["n_rows"]} rows missing from the tiles')
    o = np.argsort(pos, kind='mergesort')
    df = df.iloc[o].reset_index(drop=True); pos = pos[o]
    if not np.array_equal(df['source_id'].to_numpy(np.int64), r['sid'][pos]):
        raise StoreError(f'gaia store: {table}: row order check failed')
    df = _cast(df, cols, [r['dtypes'][r['columns'].index(c)] for c in cols], r.get('nullkind', {}), pos, r['n_csv'])
    df.index = pd.Index(pos)
    return df, pos


# ── consumers ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def xm_table(field: str, gaia_files, footprint: "Footprint | None" = None, columns=None) -> pd.DataFrame:
    """gaia_cross_match.load_gaia_data (BP3M_RAMFIX d4k path) from the store: the cones in order, first occurrence of each
    source_id over the WHOLE cones (records), finite ra / dec / gmag, index = position in the concatenation; only the rows in the
    footprint are returned (None = all)."""
    frames, seen, off, sig = [], [], 0, None
    for f in gaia_files:
        r = load_record(field, f, 'X')
        sid = r['sid']
        dup = np.array(pd.Series(sid).duplicated(keep='first').to_numpy(), dtype=bool)
        if seen:
            dup = dup | np.isin(sid, np.concatenate(seen))
        keep = np.flatnonzero(~dup)
        df, pos = cone_rows(field, f, 'X', footprint, columns, positions=None)
        m = np.isin(pos, keep)
        df = df[m]
        fin = (np.isfinite(df['ra']) & np.isfinite(df['dec']) & np.isfinite(df['gmag'])).to_numpy(bool)
        df = df[fin]
        df.index = pd.Index(df.index.to_numpy(np.int64) + off)
        s = (list(df.columns), [str(t) for t in df.dtypes])
        sig = s if sig is None else (sig if sig == s else 'differ')
        frames.append(df); seen.append(sid); off += r['n_rows']
        print(f"  d4k cross-match table {Path(f).name}: {len(df)} of {r['n_rows']} rows (gaia store"
              f"{', footprint ' + footprint.describe() if footprint is not None else ', whole table'})", flush=True)
    out = pd.concat(frames) if len(frames) > 1 else frames[0]
    return out


def copy_rows(field: str, copies, footprint: "Footprint | None" = None, usecols=None) -> list:
    """read_gaia_csv(copy, usecols=...) of each d4k copy from the store, restricted to the footprint: list of frames (index =
    row position in the table read).  usecols: as gaia_quality.read_gaia_csv (callable or list); the output columns follow
    _dr4_finish_rows' selection (recorded per table)."""
    out = []
    for c in copies:
        r = load_record(field, c, 'C')
        cols = selected_columns(r, usecols)
        df, pos = cone_rows(field, c, 'C', footprint, cols)
        df = df[[x for x in cols if x in df.columns]]
        out.append(df)
        print(f"  Gaia table {Path(c).name}: {len(df)} of {r['n_rows']} rows (gaia store"
              f"{', footprint ' + footprint.describe() if footprint is not None else ', whole table'})", flush=True)
    return out


def selected_columns(r: dict, usecols) -> list:
    """gaia_quality._dr4_finish_rows' output columns for a usecols (mirrors its expression; recorded inputs: the table header,
    the DR4 extra sidecar columns, CARRY_COLS / OUTPUT_COLS)."""
    if usecols is None:
        return [c for c in r['columns'] if c not in DROP_COLS]
    from .gaia_quality import CARRY_COLS, OUTPUT_COLS
    hdr = r['header']
    keep = [c for c in hdr if usecols(c)] if callable(usecols) else [c for c in hdr if c in set(usecols)]
    allc = set(r['columns'])
    side = r['side_columns']
    out = [c for c in keep if c in allc] + [c for c in side if (callable(usecols) and usecols(c)) or c in keep
                                             or (not callable(usecols) and c in set(usecols)) or c in CARRY_COLS]
    out = list(dict.fromkeys(out + ['gaia_release'] * ('gaia_release' in keep) + list(OUTPUT_COLS)
                             + ['clean_label'] * ('clean_label' in keep) + ['beta'] * ('beta' in allc)))
    return [c for c in out if c not in DROP_COLS]


def copy_of_cone_record(field: str, copy):
    return load_record(field, copy, 'C')


# ── footprints of HST images / Euclid exposures ─────────────────────────────────────────────────────────────────────────────────
# ── 12-18 footprint pass fix (a)+(b)+(c): same disc arithmetic, cheaper header reads, persistent cache, threads ─────────────────────
# (a) the FLC is opened through our own file object with POSIX_FADV_RANDOM: astropy still walks every HDU header (same SCI selection),
#     but the kernel no longer reads ahead MBs of pixel data on each seek (GOODSS_field 12-17: ~14 MB read per 168 MB FLC, ~2 images/s).
# (b) per-image cache of the margin-free disc (ra, dec, r) keyed by realpath + size + mtime_ns + IMAGE_DISC_VERSION under
#     $BP3M_IMAGE_DISC_CACHE (default $BP3M_HOME/cache/image_disc; no cache when neither is set); the margin is applied after the cache
#     with the same arithmetic, so a cached disc is bitwise the computed one.  None (unparsable header) is never cached.
# (c) images_footprint computes the discs with a thread pool (BP3M_IMAGE_DISC_THREADS, default 8); order and the first-failure
#     message are those of the serial loop.
IMAGE_DISC_VERSION = 1


def _disc_base_from_hdul(hd):
    ra_c, dec_c, rad = [], [], 0.0
    scis = [h for h in hd if h.name.upper() == 'SCI' and h.header.get('NAXIS', 0) == 2] or [hd[1]]
    for h in scis:
        hh = h.header
        nx, ny = float(hh['NAXIS1']), float(hh['NAXIS2'])
        cd = np.array([[hh.get('CD1_1', hh.get('CDELT1', 0.0) * hh.get('PC1_1', 1.0)), hh.get('CD1_2', hh.get('CDELT1', 0.0) * hh.get('PC1_2', 0.0))],
                       [hh.get('CD2_1', hh.get('CDELT2', 0.0) * hh.get('PC2_1', 0.0)), hh.get('CD2_2', hh.get('CDELT2', 0.0) * hh.get('PC2_2', 1.0))]], float)
        crpix = np.array([hh.get('CRPIX1', nx / 2), hh.get('CRPIX2', ny / 2)], float)
        corners = np.array([[0.5, 0.5], [nx + 0.5, 0.5], [0.5, ny + 0.5], [nx + 0.5, ny + 0.5]]) - crpix
        off = corners @ cd.T
        ra0, dec0 = float(hh['CRVAL1']), float(hh['CRVAL2'])
        ra_c.append(ra0 + float(off[:, 0].mean()) / max(np.cos(np.radians(dec0)), 1e-6)); dec_c.append(dec0 + float(off[:, 1].mean()))
        rad = max(rad, float(np.hypot(off[:, 0] - off[:, 0].mean(), off[:, 1] - off[:, 1].mean()).max()))
    ra_m, dec_m = float(np.mean(ra_c)), float(np.mean(dec_c))
    if len(ra_c) > 1:
        rad += float(max(np.hypot((np.array(ra_c) - ra_m) * np.cos(np.radians(dec_m)), np.array(dec_c) - dec_m)))
    return ra_m, dec_m, rad


def _disc_cache_dir():
    d = os.environ.get('BP3M_IMAGE_DISC_CACHE') or (os.path.join(os.environ['BP3M_HOME'], 'cache', 'image_disc')
                                                      if os.environ.get('BP3M_HOME') else None)
    return Path(d) if d else None


def _disc_cache_file(image_path):
    d = _disc_cache_dir()
    if d is None:
        return None, None
    rp = os.path.realpath(image_path)
    st = os.stat(rp)
    key = f'{rp}|{st.st_size}|{st.st_mtime_ns}|v{IMAGE_DISC_VERSION}'
    h = hashlib.sha1(key.encode()).hexdigest()
    return d / h[:2] / f'{h}.json', key


def _disc_base(image_path):
    """(ra_m, dec_m, rad) without margin, cached; raises on an unparsable header."""
    cf, key = _disc_cache_file(image_path)
    if cf is not None and cf.is_file():
        try:
            r = json.loads(cf.read_text())
            if r.get('key') == key:
                return float(r['ra']), float(r['dec']), float(r['rad'])
        except Exception:
            pass
    from astropy.io import fits as _fits
    with open(image_path, 'rb') as fo:
        try:
            os.posix_fadvise(fo.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
        except (AttributeError, OSError):
            pass
        with _fits.open(fo, memmap=False, lazy_load_hdus=True) as hd:
            b = _disc_base_from_hdul(hd)
    if cf is not None and all(np.isfinite(b)):
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_name(cf.name + f'.{os.getpid()}.{id(b)}')
            tmp.write_text(json.dumps({'key': key, 'ra': b[0], 'dec': b[1], 'rad': b[2]}))
            os.replace(tmp, cf)
        except OSError:
            pass
    return b


def image_disc(image_path, margin_arcsec: float):
    """(ra, dec, r_deg) of an image as bp3m.pipeline.cross_match._gaia_subset_for_image computes it (same header arithmetic);
    None if the header cannot be parsed (the consumer then needs the whole table).  12-18: cached / fadvise read (see above)."""
    try:
        ra_m, dec_m, rad = _disc_base(image_path)
        if not (np.isfinite(ra_m) and np.isfinite(dec_m) and np.isfinite(rad)):
            return None
        # the subset's flat-sky separation (hypot(dra cos dec_m, ddec)) can exceed the great circle by ~r^2: + 1 % margin
        return ra_m, dec_m, (rad + margin_arcsec / 3600.0) * 1.01
    except Exception:
        return None


def image_disc_reference(image_path, margin_arcsec: float):
    """The pre-12-18 image_disc, verbatim (memmap open, default readahead, no cache): identity tests only."""
    try:
        from astropy.io import fits as _fits
        with _fits.open(image_path, memmap=True) as hd:
            ra_m, dec_m, rad = _disc_base_from_hdul(hd)
        if not (np.isfinite(ra_m) and np.isfinite(dec_m) and np.isfinite(rad)):
            return None
        return ra_m, dec_m, (rad + margin_arcsec / 3600.0) * 1.01
    except Exception:
        return None


def images_footprint(image_paths, margin_arcsec: float):
    """Footprint of HST images (discs as the cross-match subset), or None if any header fails (whole table then)."""
    image_paths = list(image_paths)
    nt = max(1, int(os.environ.get('BP3M_IMAGE_DISC_THREADS', '8')))
    if nt > 1 and len(image_paths) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(nt, len(image_paths))) as ex:
            res = list(ex.map(lambda p: image_disc(p, margin_arcsec), image_paths))
    else:
        res = [image_disc(p, margin_arcsec) for p in image_paths]
    discs = []
    for p, d in zip(image_paths, res):
        if d is None:
            print(f"  gaia store: no footprint for {p} (header): the whole table is read", flush=True)
            return None
        discs.append(d)
    return Footprint(discs)


def frame_digest(df: pd.DataFrame) -> dict:
    """Per-column sha256 (numpy dtypes bitwise, others pd.util.hash_pandas_object) + index; for identity tests."""
    def colhash(x):
        if isinstance(x.dtype, np.dtype) and x.dtype.kind in 'biufcmM':
            b = np.ascontiguousarray(x.to_numpy()).view(np.uint8)
        else:
            b = pd.util.hash_pandas_object(x, index=False).to_numpy().view(np.uint8)
        return hashlib.sha256(b.tobytes()).hexdigest()
    return {'rows': len(df), 'columns': list(df.columns), 'dtypes': [str(t) for t in df.dtypes],
            'index': hashlib.sha256(np.ascontiguousarray(np.asarray(df.index, dtype=np.int64)).view(np.uint8).tobytes()).hexdigest(),
            'cols': {c: colhash(df[c]) for c in df.columns}}
