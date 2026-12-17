"""The ONE manifest of Gaia DR4 per-source inputs BP3M needs, and the per-cone sidecar that carries the ones a cone CSV lacks (user 12-03).

THE column list is the pop_fit session's input manifest, vendored verbatim (sha256-checked) in
bp3m/data/gaia_dr4_quality_q0/gaia_inputs_q0.json ("tables": every column is stored for every DR4 cone; "used_now" /
"stored_not_used_now" are informational).  BP3M's side, bp3m/data/gaia_dr4_inputs.json:
  cone       columns of the cone CSV query.  download_gaia builds its DR4 ADQL and local-Parquet select from this list
             (`select_sql()`).  FROZEN order / spelling: the generated select equals the query recorded in every cached cone's
             sidecar, so cached cones stay valid (tests + a check at import of download_gaia).
  sidecar    = upstream columns not in the cone (+ extra_sidecar: the Gaia-CRF4 flag), fetched from the local DR4 mirror
             (GAIA_DR4_ROOT) by source_id into <cone stem>_dr4extra.parquet.  Rows: GaiaSource only for in_gaia_source rows,
             QsoCandidates only for in_qso_candidates rows (the rest NaN); AllSource* tables every row (hard error if one is missing).
  derived    n10 / n10_56 crowding counts (bp3m.gaia_dr4_crowding), stored in the same sidecar; beta is already a cone column.
  margin_neighbours  GaiaSource rows within 15" of every stored source -> <cone stem>_dr4nbr.parquet.
  extra_rows 2p_flagged rows (q0, user 12-03) -> <cone stem>_q02pf.parquet from the cone's own raw ASA table.
Fresh DR4 downloads build the sidecar automatically (download_gaia -> ensure_sidecar); it needs the local mirror (a TAP-only
download without the mirror is a hard error at sidecar build).  A manifest re-issue = new JSON -> every sidecar is stale (manifest sha256 recorded) -> rebuild with
  python -m bp3m.gaia_dr4_inputs backfill <cone> ...    (or --roots <GaiaHub_results> ...)
Reading a DR4 cone whose sidecar is missing or stale is a hard error naming that command (no fallback data)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_PATH = Path(__file__).resolve().parent / 'data' / 'gaia_dr4_inputs.json'
SIDECAR_VERSION = 1
BACKFILL_CMD = 'python -m bp3m.gaia_dr4_inputs backfill'
_M = None


def _hash(p, algo='md5') -> str:
    h = hashlib.new(algo)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


UPSTREAM_SHA256 = 'b2e0ef7572d2c1e9d31df447856f4cc372ff7b90c7c5909e7ed2be2d8f985537'   # gaia_inputs_q0.json (pop_fit 12-03)


def manifest() -> dict:
    """BP3M manifest + the vendored upstream manifest, resolved: m['sidecar'] = the per-cone sidecar column entries."""
    global _M
    if _M is None:
        m = json.loads(MANIFEST_PATH.read_text())
        for k in ('version', 'aliases', 'cone', 'upstream', 'upstream_tables', 'rows', 'extra_sidecar', 'derived',
                  'margin_neighbours', 'extra_rows'):
            if k not in m:
                raise RuntimeError(f'{MANIFEST_PATH.name}: key {k!r} missing')
        up = MANIFEST_PATH.parent / m['upstream']['file']
        h = _hash(up, 'sha256')
        if h != m['upstream']['sha256'] or h != UPSTREAM_SHA256:
            raise RuntimeError(f'{up.name}: sha256 {h} != recorded {m["upstream"]["sha256"]} / {UPSTREAM_SHA256} (vendor it verbatim)')
        U = json.loads(up.read_text())
        cone_src = {(e['table'], e['source_column']) for e in m['cone']}
        cone_cols = {e['column'] for e in m['cone']}
        side = []
        for tkey, cols in U['tables'].items():
            first = tkey.split()[0]
            if first not in m['upstream_tables']:
                raise RuntimeError(f'upstream manifest table {tkey!r} has no mirror mapping in {MANIFEST_PATH.name}')
            table = m['upstream_tables'][first]
            for c in cols:
                if c == 'source_id' or (table, c) in cone_src:
                    continue
                if c in cone_cols:
                    raise RuntimeError(f'upstream column {table}.{c} collides with a cone column of another source')
                side.append({'column': c, 'table': table, 'source_column': c, 'purpose': 'pop_fit gaia_inputs_q0 (stored)',
                             'required_by': ['upstream']})
        side += m['extra_sidecar']
        m['sidecar'] = side
        m['upstream_doc'] = {k: U[k] for k in U if k != 'tables'}
        m['upstream_tables_full'] = U['tables']
        cols = [e['column'] for e in m['cone'] + m['sidecar']] + [e['column'] for e in m['derived'] if e.get('active')]
        if len(cols) != len(set(cols)):
            raise RuntimeError(f'{MANIFEST_PATH.name}: a column is listed twice')
        for e in m['derived']:
            if e.get('active') and e['column'] not in DERIVED_COLS:
                raise RuntimeError(f'{MANIFEST_PATH.name}: derived column {e["column"]} is active but has no implementation')
        m['_sha256'] = _hash(MANIFEST_PATH, 'sha256') + ':' + h
        _M = m
    return _M


def manifest_sha256() -> str:
    return manifest()['_sha256']


def select_sql(group: "str | None" = None) -> str:
    """The cone select list ('a.x, a.y AS z, ...') of one group (astrometry / photometry / flags / dsc) or of all groups."""
    m = manifest()
    inv = {v: k for k, v in m['aliases'].items()}
    def one(g):
        es = [e for e in m['cone'] if e['group'] == g]
        return ', '.join(f"{inv[e['table']]}.{e['source_column']}" + (f" AS {e['column']}" if e['column'] != e['source_column'] else '')
                         for e in es)
    if group is not None:
        return one(group)
    return ', '.join(one(g) for g in dict.fromkeys(e['group'] for e in m['cone']))


def sidecar_columns() -> list:
    m = manifest()
    return [e['column'] for e in m['sidecar']] + [e['column'] for e in m['derived'] if e.get('active')]


def required_by(tag: str) -> list:
    m = manifest()
    return [e['column'] for e in m['cone'] + m['sidecar'] + [d for d in m['derived'] if d.get('active') or d.get('in_cone')]
            if tag in e.get('required_by', [])]


def upstream_columns() -> dict:
    """{mirror table: [columns]} of the vendored pop_fit manifest (every one must be stored)."""
    m = manifest()
    return {m['upstream_tables'][k.split()[0]]: list(v) for k, v in m['upstream_tables_full'].items()}


# ── derived per-source values: crowding counts (pop_fit manifest "derived"; bp3m.gaia_dr4_crowding) ──────────────────────────
DERIVED_COLS = ('n10', 'n10_56')


# ── per-cone sidecar ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _stem(cone) -> Path:
    cone = Path(cone)
    if not cone.name.endswith('.csv'):
        raise ValueError(f'{cone}: not a CSV cone')
    return cone.with_name(cone.name[:-4])


def sidecar_paths(cone) -> dict:
    s = _stem(cone)
    return {'extra': Path(f'{s}_dr4extra.parquet'), '2pf': Path(f'{s}_q02pf.parquet'), 'nbr': Path(f'{s}_dr4nbr.parquet'),
            'meta': Path(f'{s}_dr4extra.json')}


def raw_path(cone) -> Path:
    return Path(f'{_stem(cone)}_raw_asa.csv')


def source_cone(path) -> "tuple[Path, str | None]":
    """(cone, recorded cone md5) of a DR4 cone or of a derived copy (tpb copy sidecar: source + source_md5)."""
    p = Path(path)
    side = Path(str(p) + '.json')
    if side.exists():
        meta = json.loads(side.read_text())
        if meta.get('source') and meta.get('source_md5'):
            src = Path(meta['source'])
            if not src.is_absolute():
                # 12-04: copies made from GaiaHub_results record '<F>/Gaia_dr4/<cone>.csv' (relative to GaiaHub_results); resolve it against
                # the copy's own GaiaHub_results (<GH>/<F>/Gaia_dr4/corrected/<copy>), never against the caller's working directory.
                # The cone md5 recorded with it is still checked by the caller.
                gh = p.resolve().parents[3]
                if not (gh / src).exists():
                    raise SystemExit(f'{p}: recorded source {src} not found under {gh} (no fallback)')
                src = gh / src
            return src, meta['source_md5']
    return p, None


def _bool(v, what) -> np.ndarray:
    s = pd.Series(v)
    if s.dtype == bool:
        return s.to_numpy()
    t = s.astype(str).str.strip().str.lower()
    bad = ~t.isin(['true', 'false', '1', '0', '1.0', '0.0'])
    if bad.any():
        raise RuntimeError(f'{what}: {int(bad.sum())} non-boolean values (first {list(s[bad][:3])})')
    return t.isin(['true', '1', '1.0']).to_numpy()


def _fetch(table: str, ids: np.ndarray, cols: list) -> pd.DataFrame:
    from .gaia_dr4_local import gaia_dr4_local as G4
    t = G4.fetch_ids(table, ids, ['source_id'] + cols, require_all=True)
    import pyarrow as pa
    # integer columns with nulls (e.g. winning_source_id_astro) stay exact: nullable Int64, never float64 (Gaia ids > 2**53)
    d = t.to_pandas(types_mapper=lambda ty: pd.Int64Dtype() if pa.types.is_integer(ty) and ty.bit_width == 64 else None)
    d['source_id'] = d['source_id'].astype(np.int64)
    return d


def two_p_flagged_rows(cone, hdr: list) -> "tuple[pd.DataFrame, dict]":
    """The 2p_flagged rows of a cone's box from its raw ASA table, in the cone's columns (manifest extra_rows)."""
    from . import gaia_release as _gr
    from .pipeline.download_gaia import _dr4_derived
    raw = raw_path(cone)
    if not raw.exists():
        raise SystemExit(f'{cone}: raw all_source_astrometry table {raw.name} missing; the 2p_flagged rows cannot be recovered '
                         f'(no fallback: re-download the cone)')
    r = pd.read_csv(raw, dtype={'source_id': np.int64}, low_memory=False)
    f2 = ((r['astro_pipeline'].to_numpy() == _gr.DR4_ASTRO_PIPELINE_AGIS) & (r['astrometric_params'].to_numpy() == 3)
          & (r['quality_flag'].to_numpy() != 0))
    gok = np.isfinite(pd.to_numeric(r['gmag'], errors='coerce').to_numpy(float))
    t = _dr4_derived(r.loc[f2 & gok])
    if t['source_id'].duplicated().any():
        raise RuntimeError(f'{cone}: duplicate 2p_flagged source_ids')
    if (t['source_id'].to_numpy(np.int64) % 128 != 0).any():
        raise RuntimeError(f'{cone}: 2p_flagged source_ids not multiples of 128 (precision loss?)')
    t['clean_label'] = False
    with np.errstate(divide='ignore', invalid='ignore'):
        t['phot_bp_rp_flux_ratio_dr4'] = ((t['phot_bp_mean_flux'].to_numpy(float) + t['phot_rp_mean_flux'].to_numpy(float))
                                          / t['phot_g_mean_flux'].to_numpy(float))
    t['gaia_release'] = 'dr4'
    miss = [h for h in hdr if h not in t.columns]
    if miss:
        raise RuntimeError(f'{cone}: 2p_flagged rows lack cone columns {miss}')
    t = t[hdr].sort_values('source_id', kind='mergesort').reset_index(drop=True)
    return t, {'n_2p_flagged_raw': int(f2.sum()), 'n_2p_flagged_dropped_no_G': int((f2 & ~gok).sum()),
               'raw': raw.name, 'raw_md5': _hash(raw)}


def build_sidecar(cone, force: bool = False, verbose: bool = True) -> dict:
    """Write the DR4 sidecar of one cone: manifest sidecar columns (+ active derived) for every cone and 2p_flagged row, and the
    2p_flagged rows.  Deterministic; never touches the cone."""
    from . import gaia_release as _gr
    from .gaia_dr4_local import gaia_dr4_local as G4
    cone = Path(cone)
    if _gr.sidecar_release(cone) != 'dr4':
        raise SystemExit(f'{cone}: not a Gaia DR4 cone (sidecar)')
    P = sidecar_paths(cone)
    cmd5 = _hash(cone)
    from .pipeline import download_gaia_dr4_local as _lq
    if not _lq.enabled() and not (P['meta'].exists() and not force):
        raise SystemExit(f'{cone.name}: the Gaia DR4 input sidecar (dr4extra / crowding / 2p_flagged rows) is built from the local '
                         f'Gaia DR4 archive; server mode (ESA / TAP) for it is not implemented yet -- pass --gaia_data_path PATH')
    if P['meta'].exists() and not force:
        m = json.loads(P['meta'].read_text())
        if (m.get('cone_md5') == cmd5 and m.get('version') == SIDECAR_VERSION and m.get('manifest_sha256') == manifest_sha256()
                and all(P[k].exists() for k in ('extra', '2pf', 'nbr')) and _hash(P['extra']) == m.get('extra_md5')
                and _hash(P['2pf']) == m.get('2pf_md5') and _hash(P['nbr']) == m.get('nbr_md5')):
            return m
    hdr = pd.read_csv(cone, nrows=0).columns.tolist()
    c = pd.read_csv(cone, usecols=[x for x in hdr if x in ('source_id', 'ra', 'dec', 'in_gaia_source', 'in_qso_candidates', 'gaia_release', 'astrometric_params')],
                    dtype={'source_id': np.int64})
    _gr.check_stamp(cone, 'DR4 cone (sidecar)', 'dr4', c)
    t2, rawinfo = two_p_flagged_rows(cone, hdr)
    if np.isin(t2['source_id'].to_numpy(), c['source_id'].to_numpy()).any():
        raise RuntimeError(f'{cone}: 2p_flagged rows duplicate cone source_ids')
    ids = np.concatenate([c['source_id'].to_numpy(np.int64), t2['source_id'].to_numpy(np.int64)])
    rowsel = {'all': np.ones(len(ids), bool)}
    for flag in ('in_gaia_source', 'in_qso_candidates'):
        rowsel[flag] = np.concatenate([_bool(c[flag], flag), _bool(t2[flag], flag)])
    ings = rowsel['in_gaia_source']
    extra = pd.DataFrame({'source_id': ids})
    m = manifest()
    by = {}
    for e in m['sidecar']:
        by.setdefault((e['table'], m['rows'][e['table']]), []).append(e)
    counts = {}
    for (table, rows), es in by.items():
        if rows not in rowsel:
            raise RuntimeError(f'manifest rows={rows!r} unknown')
        sel = ids[rowsel[rows]]
        d = _fetch(table, sel, [e['source_column'] for e in es]) if len(sel) else \
            pd.DataFrame({'source_id': np.array([], np.int64), **{e['source_column']: np.array([], float) for e in es}})
        d = d.rename(columns={e['source_column']: e['column'] for e in es})
        extra = extra.merge(d, on='source_id', how='left')
        counts[table] = int(len(sel))
    from . import gaia_dr4_crowding as CR
    pos = pd.concat([c[['source_id', 'ra', 'dec']], t2[['source_id', 'ra', 'dec']]], ignore_index=True)
    cnt, nbr, crowd_log = CR.counts(pos['source_id'].to_numpy(np.int64), pos['ra'].to_numpy(float), pos['dec'].to_numpy(float))
    extra = extra.merge(cnt, on='source_id', how='left')
    extra = extra.sort_values('source_id', kind='mergesort').reset_index(drop=True)
    for k in ('extra', '2pf', 'nbr', 'meta'):
        if P[k].exists():
            P[k].unlink()
    tmp = Path(str(P['nbr']) + '.tmp'); nbr.to_parquet(tmp, index=False); tmp.replace(P['nbr'])
    tmp = Path(str(P['extra']) + '.tmp'); extra.to_parquet(tmp, index=False); tmp.replace(P['extra'])
    tw = t2.copy()
    for col in tw.columns:                        # parquet: one type per column (raw CSV object columns -> string)
        if tw[col].dtype == object:
            tw[col] = tw[col].astype('string')
    tmp = Path(str(P['2pf']) + '.tmp'); tw.to_parquet(tmp, index=False); tmp.replace(P['2pf'])
    meta = _gr.stamp({'version': SIDECAR_VERSION, 'manifest': m['version'], 'manifest_sha256': manifest_sha256(),
                      'cone': cone.name, 'cone_md5': cmd5, 'mirror_root': str(G4.root()), 'n_cone': int(len(c)),
                      'n_2p_flagged': int(len(t2)), 'n_in_gaia_source': int(ings.sum()), 'fetched_rows_per_table': counts,
                      'columns': sidecar_columns(),
                      'n_notnull': {k: int(extra[k].notna().sum()) for k in sidecar_columns()},
                      'crowding': crowd_log,
                      # pop_fit 12-03: main-AGIS full rows absent from GaiaSource (close-pair components; n10 = n10_56 - 1): class O,
                      # never clean, may be ref_ok -- logged, not flagged / dropped (the re-issue may)
                      'n_full_not_in_gaia_source': int(((c['astrometric_params'].to_numpy() == 95) & ~ings[:len(c)]).sum()),
                      'extra_md5': _hash(P['extra']), '2pf_md5': _hash(P['2pf']), 'nbr_md5': _hash(P['nbr']), **rawinfo}, 'dr4')
    P['meta'].write_text(json.dumps(meta, indent=1))
    if verbose:
        print(f'  DR4 sidecar {cone.name}: {len(c):,} cone rows ({int(ings.sum()):,} in GaiaSource) + {len(t2):,} 2p_flagged rows; '
              f'{len(sidecar_columns())} sidecar columns; n10 median {crowd_log["n10_median"]}, n10 < n10_56 rows '
              f'{crowd_log["n10_lt_n10_56"]}; {len(nbr):,} margin neighbours', flush=True)
    return meta


def ensure_sidecar(cone, verbose: bool = True) -> dict:
    return build_sidecar(cone, force=False, verbose=verbose)


def load_sidecar(cone, cone_md5: "str | None" = None) -> "tuple[pd.DataFrame, pd.DataFrame, dict]":
    """(extra columns, 2p_flagged rows, meta) of a DR4 cone; hard error (naming the backfill command) when missing or stale."""
    P = sidecar_paths(cone)
    if not all(P[k].exists() for k in ('meta', 'extra', '2pf', 'nbr')):
        raise SystemExit(f'Gaia DR4 cone {cone}: DR4 input sidecar missing ({P["meta"].name}); build it with\n'
                         f'  {BACKFILL_CMD} {cone}\n(no fallback: the DR4 quality rule needs the manifest columns {sidecar_columns()})')
    m = json.loads(P['meta'].read_text())
    want = cone_md5 or _hash(cone)
    if m.get('cone_md5') != want or m.get('version') != SIDECAR_VERSION:
        raise SystemExit(f'Gaia DR4 cone {cone}: sidecar built for another version of the cone; rebuild: {BACKFILL_CMD} --force {cone}')
    if m.get('manifest_sha256') != manifest_sha256():
        raise SystemExit(f'Gaia DR4 cone {cone}: sidecar built for manifest {m.get("manifest")} ({str(m.get("manifest_sha256"))[:12]}), '
                         f'current {manifest()["version"]} ({manifest_sha256()[:12]}); rebuild: {BACKFILL_CMD} {cone}')
    if _hash(P['extra']) != m.get('extra_md5') or _hash(P['2pf']) != m.get('2pf_md5') or _hash(P['nbr']) != m.get('nbr_md5'):
        raise SystemExit(f'Gaia DR4 cone {cone}: sidecar files changed after they were built (md5); rebuild: {BACKFILL_CMD} --force {cone}')
    extra = pd.read_parquet(P['extra'])
    miss = [c for c in sidecar_columns() if c not in extra.columns]
    if miss:
        raise SystemExit(f'Gaia DR4 cone {cone}: sidecar lacks manifest columns {miss}; rebuild: {BACKFILL_CMD} --force {cone}')
    t2 = pd.read_parquet(P['2pf'])
    for c in t2.columns:
        if str(t2[c].dtype) == 'string':
            t2[c] = t2[c].astype(object)
    return extra, t2, m


def _peak_gb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def find_cones(roots) -> list:
    """Every DR4 cone (<root>/<field>/Gaia_dr4/*_gaia.csv) under the given roots."""
    out = []
    for r in roots:
        out += sorted(Path(r).glob('*/Gaia_dr4/*_gaia.csv'))
    return out


def _main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='Gaia DR4 per-cone input sidecars (manifest bp3m/data/gaia_dr4_inputs.json)')
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('backfill', help='build the sidecar of DR4 cones (CSV paths and/or --roots)')
    b.add_argument('cones', nargs='*')
    b.add_argument('--roots', nargs='*', default=[])
    b.add_argument('--force', action='store_true')
    b.add_argument('--keep_going', action='store_true', help='log a failing cone and continue (exit 1 at the end)')
    a = p.parse_args(argv)
    cones = [Path(c) for c in a.cones] + find_cones(a.roots)
    n, bad = len(cones), []
    import time
    t0 = time.time()
    for i, c in enumerate(cones, 1):
        t1 = time.time()
        try:
            m = build_sidecar(c, force=a.force, verbose=False)
            print(f'[{time.strftime("%m-%d %H:%M:%S")}] [{i}/{n}] OK {c} cone {m["n_cone"]:,} 2pf {m["n_2p_flagged"]:,} '
                  f'in_GS {m["n_in_gaia_source"]:,} n10<n10_56 {m["crowding"]["n10_lt_n10_56"]} nbr {m["crowding"]["n_margin_neighbours"]:,} '
                  f'({time.time() - t1:.1f}s, peak RSS {_peak_gb():.2f} GB)', flush=True)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f'[{time.strftime("%m-%d %H:%M:%S")}] [{i}/{n}] FAILED {c}: {e!r}', flush=True)
            bad.append(str(c))
            if not a.keep_going:
                return 1
    print(f'END {n - len(bad)}/{n} ok in {(time.time() - t0) / 60:.1f} min' + (f'; failed: {bad[:50]}' if bad else ''), flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(_main())
