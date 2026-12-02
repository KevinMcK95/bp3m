"""Gaia DR4 box queries from the LOCAL Parquet copy instead of a TAP server (12-02; DR4_BP3M_DESIGN.md "Local DR4 queries").

On when the environment variable GAIA_DR4_ROOT is set (bp3m_run --gaia_dr4_local ROOT sets it).  Never falls back to TAP: a
missing table, column, region or file is a hard error.

The rows and columns are the ones the TAP path returns (download_gaia._build_query_dr4 + its magnitude bins), so the files
written are interchangeable:
  * box   = Heidelberg's ADQL BOX on a.ra / a.dec, which is coordinate-aligned: |wrap(ra - ra0)| <= w / 2 and
            dec0 - h / 2 <= dec <= dec0 + h / 2 (checked on Leo I 12-02: the same 8,102 rows);
  * G     = the TAP bins' union: (G > min_gmag AND G <= max_gmag) OR G IS NULL, on all_source_photometry.phot_g_mean_mag;
  * joins = LEFT JOIN all_source_photometry / all_source_flags / gaia_source (DSC class probabilities) on source_id, read over
            the SAME region files as the astrometry (every DR4 table shares the 1,788 regions; checked);
  * values: booleans as 0 / 1 and integers as nullable integers (as the TAP CSVs); float32 columns stay float32.
Candidates (qso / galaxy): the candidate table INNER JOIN all_source_astrometry (ra, dec, ref_epoch, astro_pipeline) in the box,
as the TAP query.
Handoff lessons: ids as int64 through pyarrow (never float), explicit file lists (no hive partition inference), column pruning,
id checks (int64, unique)."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ENV = 'GAIA_DR4_ROOT'
ACCESS = 'local_parquet'
_ALIAS = {'a': 'all_source_astrometry', 'p': 'all_source_photometry', 'f': 'all_source_flags', 'g': 'gaia_source'}


def enabled() -> bool:
    return bool(os.environ.get(ENV))


def _lib():
    from bp3m.gaia_dr4_local import gaia_dr4_local as G
    G.TABLE_HINTS.setdefault('galaxy_candidates', ['GalaxyCandidates'])
    if not enabled():
        raise SystemExit(f'local Gaia DR4 access needs {ENV} (bp3m_run --gaia_dr4_local ROOT)')
    return G


def parse_cols(sel: str):
    """'a.x, p.y AS z' -> [(alias, source column, output name)] in SELECT order."""
    out = []
    for tok in sel.split(','):
        tok = tok.strip()
        m = re.fullmatch(r'([a-z])\.(\w+)(?:\s+AS\s+(\w+))?', tok)
        if not m:
            raise ValueError(f'cannot parse select item {tok!r}')
        out.append((m.group(1), m.group(2), m.group(3) or m.group(2)))
    return out


def box_mask(ra, dec, ra0, dec0, w, h):
    dra = (np.asarray(ra, float) - ra0 + 180.0) % 360.0 - 180.0
    dec = np.asarray(dec, float)
    return (np.abs(dra) <= w / 2.0) & (dec >= dec0 - h / 2.0) & (dec <= dec0 + h / 2.0)


def _circumscribing_radius(ra0, dec0, w, h):
    """Great-circle radius from the box centre that contains the whole coordinate box (corners and edge midpoints) + margin."""
    pts = [(ra0 + sx * w / 2, dec0 + sy * h / 2) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
    d2r = np.radians
    r = 0.0
    for a, d in pts:
        d = float(np.clip(d, -90, 90))
        c = np.sin(d2r(dec0)) * np.sin(d2r(d)) + np.cos(d2r(dec0)) * np.cos(d2r(d)) * np.cos(d2r(a - ra0))
        r = max(r, float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    return r * 1.01 + 0.01


def _box_files(G, ra0, dec0, w, h):
    from bp3m.gaia_dr4_local import dr4_layout as L
    base = 'all_source_astrometry'
    files, regs = L.files_for_cone(str(G.table_dir(base)), ra0, dec0, _circumscribing_radius(ra0, dec0, w, h))
    return files, regs


def _read(files, cols, filters=None, keep_ids=None, mask_fn=None):
    """Read file by file and filter each file at once (memory: a big box spans many 2M-row regions; never hold whole regions).
    keep_ids: keep only these source_ids; mask_fn(table) -> bool array of rows to keep."""
    cols = list(dict.fromkeys(cols))
    parts = []
    for f in files:
        t = pq.read_table(f, columns=cols, filters=filters)
        if keep_ids is not None:
            t = t.filter(pc.is_in(t['source_id'], value_set=keep_ids))
        if mask_fn is not None and t.num_rows:
            t = t.filter(pa.array(mask_fn(t)))
        if t.num_rows:
            parts.append(t)
    if not parts:
        return pq.read_table(files[0], columns=cols).slice(0, 0)
    return pa.concat_tables(parts)


def _box_astrometry(G, cols, ra0, dec0, w, h):
    files, regs = _box_files(G, ra0, dec0, w, h)
    need = list(dict.fromkeys(['source_id', 'ra', 'dec', *cols]))
    G.require_columns('all_source_astrometry', need)
    lo, hi = dec0 - h / 2.0, dec0 + h / 2.0
    t = _read(files, need, filters=[('dec', '>=', lo - 1e-6), ('dec', '<=', hi + 1e-6)],
              mask_fn=lambda x: box_mask(x['ra'].to_numpy(), x['dec'].to_numpy(), ra0, dec0, w, h))
    sid = t['source_id'].to_numpy()
    G.check_ids(sid, 'local DR4 all_source_astrometry box')
    return t, regs


def _join(G, base: pa.Table, name: str, cols, regs, how='left outer'):
    need = list(dict.fromkeys(['source_id', *cols]))
    G.require_columns(name, need)
    t = _read(G.files_in_regions(name, regs), need, keep_ids=base['source_id'].combine_chunks())
    G.check_ids(t['source_id'].to_numpy(), f'local DR4 {name}')
    keep = [c for c in need if c != 'source_id' and c not in base.column_names]
    return base.join(t.select(['source_id', *keep]), keys='source_id', join_type=how, use_threads=False)


def _to_pandas(t: pa.Table) -> pd.DataFrame:
    """Booleans -> nullable 0 / 1 integers, integers -> nullable Int64 (the TAP CSV forms); floats unchanged."""
    cols = {}
    for name in t.column_names:
        c = t[name]
        if pa.types.is_boolean(c.type):
            c = pc.cast(c, pa.int8())
        if pa.types.is_integer(c.type):
            s = c.to_pandas(types_mapper={pa.int8(): pd.Int64Dtype(), pa.int16(): pd.Int64Dtype(), pa.int32(): pd.Int64Dtype(),
                                          pa.int64(): pd.Int64Dtype()}.get)
            cols[name] = s.astype('int64') if name == 'source_id' else s
        else:
            cols[name] = c.to_pandas()
    return pd.DataFrame(cols)


def query_box(ra0, dec0, w, h, min_gmag, max_gmag, select_sql: str, mag_col='phot_g_mean_mag') -> pd.DataFrame:
    """The DR4 source box (all ASA rows in the box, every pipeline and flag, + the joins), the TAP G bins' union applied."""
    G = _lib()
    items = parse_cols(select_sql)
    by = {}
    for al, src, out in items:
        by.setdefault(al, []).append(src)
    t, regs = _box_astrometry(G, by.get('a', []), ra0, dec0, w, h)
    G.same_regions(['all_source_astrometry', *[_ALIAS[a] for a in by if a != 'a']])
    for al in ('p', 'f', 'g'):
        if al in by:
            t = _join(G, t, _ALIAS[al], by[al] + ([mag_col] if al == 'p' else []), regs)
    gm = t[mag_col].to_numpy(zero_copy_only=False).astype(float)
    keep = ~np.isfinite(gm) | ((gm > float(min_gmag)) & (gm <= float(max_gmag)))
    t = t.filter(pa.array(keep)).sort_by('source_id')
    src_of = {}
    for al, src, out in items:
        src_of[out] = src
    df = _to_pandas(t)
    out = pd.DataFrame({o: df[s] for o, s in src_of.items()})
    return out


def query_candidates_box(kind, ra0, dec0, w, h, cand_cols: str) -> pd.DataFrame:
    """qso / galaxy candidates in the box: candidate columns INNER JOIN all_source_astrometry (ra, dec, ref_epoch, astro_pipeline)."""
    G = _lib()
    name = {'qso': 'qso_candidates', 'galaxy': 'galaxy_candidates'}[kind]
    cc = [c.strip() for c in cand_cols.split(',')]
    a, regs = _box_astrometry(G, ['ref_epoch', 'astro_pipeline'], ra0, dec0, w, h)
    G.same_regions(['all_source_astrometry', name])
    G.require_columns(name, cc)
    c = _read(G.files_in_regions(name, regs), cc, keep_ids=a['source_id'].combine_chunks())
    G.check_ids(c['source_id'].to_numpy(), f'local DR4 {name}')
    a = a.rename_columns([f'_a_{x}' if x != 'source_id' else x for x in a.column_names])
    j = c.join(a, keys='source_id', join_type='inner', use_threads=False).sort_by('source_id')
    df = _to_pandas(j)
    out = df[cc].copy()
    for x in ('ra', 'dec', 'ref_epoch', 'astro_pipeline'):
        out[x] = df[f'_a_{x}']
    return out


def provenance(tables=('all_source_astrometry', 'all_source_photometry', 'all_source_flags', 'gaia_source')) -> dict:
    """Sidecar record of the local copy read: root, table folders, sha256 of each table's _MD5SUM.txt, vendored source commit."""
    G = _lib()
    from bp3m import gaia_dr4_local as V
    rec = {'gaia_access': ACCESS, 'gaia_dr4_root': str(G.root()), 'gaia_dr4_local_source_commit': V.SOURCE_COMMIT, 'tables': {}}
    for n in tables:
        d = G.table_dir(n).parent
        m = d / '_MD5SUM.txt'
        if not m.exists():
            raise SystemExit(f'local DR4 {n}: {m} missing (an unverified copy is never read)')
        rec['tables'][n] = {'dir': str(d), 'md5sum_sha256': hashlib.sha256(m.read_bytes()).hexdigest()}
    return rec
