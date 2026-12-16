"""The ONE Gaia DR4 "good star" definition of BP3M: the pop_fit session's spec q0 (user 12-03).

User 12-03: DR4 quality selection comes from the Gaia pop-fit session, **no RUWE anywhere on DR4**, 2p stars always kept, the
same definition in every BP3M stage (cross-match, alignment, pop fits, Euclid / ground calibration).  Decisions (user 12-03):
  * implement q0 now (re-issue ~12-06/07 = swap the vendored package + rerun);
  * 2p_flagged rows (astrometric_params 3, quality_flag != 0) are KEPT in the catalogues / cross-match but are never references;
  * calibrators use the strict q0 `clean`;
  * DR3 keeps its frozen definitions: every function here is a no-op / plain pandas call on DR3 tables (bit-identical).

The spec package is vendored VERBATIM in bp3m/data/gaia_dr4_quality_q0/ (SPEC_BP3M_DR4_QUALITY_q0.md, gaia_dr4_quality.py,
cstar_recentred_v4.json, test_table_q0.parquet, SHA256SUMS) and sha256-checked at import (strict: any change = hard error).

Outputs added to a DR4 Gaia table (`OUTPUT_COLS`):
  q0_sol         'full' | '2p' | '2p_flagged' | 'none'
  q0_astrom_ok   full solution passing the q0 star rule (PM / parallax usable)
  q0_ref_ok      Gaia reference eligibility = 2p or astrom_ok  (replaces every RUWE <= 1.4 trust rule)
  q0_clean       calibration grade (replaces clean_label and every calibrator selection); clean_label := q0_clean
  q0_colour_ok   Gaia colour / magnitude usable as a feature (never removes astrometry)
  q0_reason      first failed q0 step ('' when ref_ok)
  phot_class, z_cstar   carried through to outputs: planned inputs of the DR4 Gaia error model (no BP3M-side inflation)

Inputs not in the DR4 cone CSVs (phot_proc_flag from GaiaSource) and the 2p_flagged rows come from the per-cone DR4 sidecar of
bp3m.gaia_dr4_inputs (one manifest of every DR4 per-source input: bp3m/data/gaia_dr4_inputs.json).  The cone CSV itself is never
rewritten.  A DR4 table read without a current sidecar is a hard error naming the backfill command (no fallback)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RULE_ID = 'dr4_q0'
PKG_DIR = Path(__file__).resolve().parent / 'data' / 'gaia_dr4_quality_q0'
# sha256 of the vendored files as delivered by the pop_fit session (12-03 15:42, SHA256SUMS of the spec directory)
PKG_SHA256 = {
    'gaia_dr4_quality.py': 'efaff422bc804825ecb5e024b0b138de995fe4c762a91e930ae979c56358d9cf',
    'cstar_recentred_v4.json': '41d564646150e61077641edbea41edb3e406707e90442d7e7cda1e8998c0e1c1',
    'test_table_q0.parquet': 'b5e9674645ec0563418e04415b72b9c4fab56b029245fc03097ff1e48e26b41d',
    'SPEC_BP3M_DR4_QUALITY_q0.md': '4579416021bfe02edecb3f84088a933cc7ee0bc150fd9acf1ae4933ee74c25cd',
}
CSTAR_NSIGMA = 5.0                          # spec q0 §2

# q0 input name -> BP3M DR4 cone column (download_gaia._DR4_*_COLS)
INPUT_MAP = {
    'astro_pipeline': 'astro_pipeline', 'astrometric_params': 'astrometric_params', 'quality_flag': 'quality_flag',
    'visibility_periods_used': 'visibility_periods_used', 'astrometric_sigma5d_max': 'astrometric_sigma5d_max',
    'astrometric_gof_al': 'astrometric_gof_al', 'ipd_frac_multi_peak': 'ipd_frac_multi_peak',
    'ipd_gof_harmonic_amplitude': 'ipd_gof_harmonic_amplitude', 'phot_g_mean_mag': 'gmag', 'bp_rp': 'bp_rp',
    'phot_g_mean_flux': 'phot_g_mean_flux', 'phot_bp_mean_flux': 'phot_bp_mean_flux', 'phot_rp_mean_flux': 'phot_rp_mean_flux',
    'non_single_star': 'non_single_star', 'classprob_dsc_combmod_galaxy': 'classprob_dsc_combmod_galaxy',
    'phot_proc_flag': 'phot_proc_flag',
}   # all of them listed (required_by q0) in bp3m/data/gaia_dr4_inputs.json (test_gaia_quality_q0)
INPUT_COLS = sorted(set(INPUT_MAP.values()) - {'phot_proc_flag'}) + ['in_gaia_source']
CARRY_COLS = ('n10', 'n10_56')        # crowding counts carried with every DR4 read (planned error-model inputs; no BP3M use yet)
OUTPUT_COLS = ['q0_sol', 'q0_astrom_ok', 'q0_ref_ok', 'q0_clean', 'q0_colour_ok', 'q0_reason', 'phot_class', 'z_cstar',
               'q0_phot_class', 'q0_z_cstar']
# 12-03 (user): the per-star DR4 quality / crowding columns carried into every per-image matched Gaia table (matched_gaia*.csv of the
# HST / ground / Euclid cross-matches) and on into v1 stellar_astrometry / v2 master (planned inputs of the DR4 Gaia error model;
# no BP3M-side use).  q0_phot_class / q0_z_cstar are the q0 names of phot_class / z_cstar; beta = blended-transit fraction (cone).
MATCH_CARRY_COLS = ['q0_sol', 'q0_ref_ok', 'q0_clean', 'q0_colour_ok', 'q0_phot_class', 'q0_z_cstar', 'n10', 'n10_56', 'beta']

# 12-09: d4k copy columns carried by every catalogue built from a d4k table (bp3m.gaia_d4k; the solver / apply_reference_domain need
# d4k_status, the rest is provenance for diagnostics)
D4K_CARRY_COLS = ['d4k_status', 'd4k_flags', 'd4k_n10_low_conf', 'd4k_k_pmra', 'd4k_k_pmdec', 'd4k_k_plx']

_MOD = None


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _md5(p) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_package() -> dict:
    """sha256 of every vendored file against PKG_SHA256 and the package's own SHA256SUMS; hard error on any difference."""
    sums = {}
    for line in (PKG_DIR / 'SHA256SUMS').read_text().split('\n'):
        if line.strip():
            h, n = line.split()
            sums[n] = h
    for n, want in PKG_SHA256.items():
        got = _sha256(PKG_DIR / n)
        if got != want or sums.get(n) != want:
            raise RuntimeError(f'Gaia DR4 quality package q0: {n} sha256 {got} != expected {want} (SHA256SUMS {sums.get(n)}); '
                               f'the vendored spec must be byte-identical to the pop_fit delivery')
    return dict(PKG_SHA256)


def module():
    """The vendored pop_fit module gaia_dr4_quality (q0), loaded from its own file after the sha256 check."""
    global _MOD
    if _MOD is None:
        verify_package()
        spec = importlib.util.spec_from_file_location('bp3m_gaia_dr4_quality_q0', PKG_DIR / 'gaia_dr4_quality.py')
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        if not str(m.VERSION).startswith('q0'):
            raise RuntimeError(f'Gaia DR4 quality package: VERSION {m.VERSION!r} is not q0')
        _MOD = m
    return _MOD


def rule_record() -> dict:
    """run_config keys describing the DR4 quality rule."""
    m = module()
    return {'gaia_quality_rule': f'{RULE_ID} PROVISIONAL (preliminary pop_fit spec {m.VERSION}; no RUWE; ref_ok = 2p | astrom_ok; clean = astrom_ok & '
                                 f'primary & C* not failed at {CSTAR_NSIGMA:g} sigma; 2p_flagged kept, never references)',
            'gaia_quality_version': m.VERSION, 'gaia_quality_sha256': dict(PKG_SHA256), 'gaia_quality_cstar_nsigma': CSTAR_NSIGMA}


# ── release of a table ────────────────────────────────────────────────────────────────────────────────────────────────────────
def path_release(path) -> str:
    from . import gaia_release as _gr
    return _gr.sidecar_release(path)


def df_is_dr4(df) -> bool:
    return 'gaia_release' in getattr(df, 'columns', ()) and \
        set(df['gaia_release'].dropna().astype(str).str.strip().str.lower()) == {'dr4'}


# ── q0 on a DataFrame ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def compute(df, is_qso=None) -> dict:
    """q0 outputs for a DR4 cone-format DataFrame (BP3M column names); missing inputs = hard error."""
    need = [c for c in INPUT_MAP.values() if c not in df.columns]
    if need:
        raise RuntimeError(f'Gaia DR4 quality q0: input columns missing {need} (phot_proc_flag comes from the DR4 sidecar: '
                           f'python -m bp3m.gaia_dr4_inputs backfill <cone>)')
    cols = {k: df[v].to_numpy() for k, v in INPUT_MAP.items()}
    for k in ('non_single_star', 'phot_proc_flag'):
        cols[k] = pd.to_numeric(df[INPUT_MAP[k]], errors='coerce').to_numpy(float)
    return module().quality_dr4(cols, is_qso=is_qso, cstar_nsigma=CSTAR_NSIGMA)


def annotate(df, is_qso=None, what: str = 'Gaia DR4 table'):
    """Add OUTPUT_COLS (q0_* + phot_class + z_cstar) and set clean_label := q0_clean (the cone's legacy RUWE clean_label is never
    used on DR4).  Returns a new DataFrame."""
    o = compute(df, is_qso)
    df = df.copy()
    for k in ('sol', 'astrom_ok', 'ref_ok', 'clean', 'colour_ok', 'reason'):
        df[f'q0_{k}'] = o[k]
    df['phot_class'] = o['phot_class']
    df['z_cstar'] = o['z_cstar']
    df['q0_phot_class'] = o['phot_class']        # q0 names carried into the matched tables (MATCH_CARRY_COLS)
    df['q0_z_cstar'] = o['z_cstar']
    df['clean_label'] = df['q0_clean'].to_numpy(bool)
    return df


def summary(df) -> dict:
    s = df['q0_sol'].astype(str)
    return {'n': int(len(df)), 'full': int((s == 'full').sum()), '2p': int((s == '2p').sum()),
            '2p_flagged': int((s == '2p_flagged').sum()), 'none': int((s == 'none').sum()),
            'astrom_ok': int(df['q0_astrom_ok'].sum()), 'ref_ok': int(df['q0_ref_ok'].sum()), 'clean': int(df['q0_clean'].sum())}


def ref_ok(df, what='Gaia DR4 table') -> np.ndarray:
    if 'q0_ref_ok' not in df.columns:
        raise SystemExit(f'{what}: Gaia DR4 rows without the q0 quality columns (read DR4 tables with bp3m.gaia_quality.read_gaia_csv)')
    return df['q0_ref_ok'].fillna(False).to_numpy(bool)


def clean(df, what='Gaia DR4 table') -> np.ndarray:
    if 'q0_clean' not in df.columns:
        raise SystemExit(f'{what}: Gaia DR4 rows without the q0 quality columns (read DR4 tables with bp3m.gaia_quality.read_gaia_csv)')
    return df['q0_clean'].fillna(False).to_numpy(bool)


def read_gaia_csv(path, usecols=None, dtype=None, what: str = 'Gaia table', with_2p_flagged: bool = True):
    """Read a field Gaia CSV.  DR3 (unstamped / dr3 sidecar): exactly pd.read_csv(path, usecols=usecols, dtype=dtype).
    DR4: the cone (or its tpb copy) + its q0 supplement (2p_flagged rows appended unless with_2p_flagged=False, phot_proc_flag
    merged), annotated with q0; returns the requested columns plus OUTPUT_COLS (and clean_label := q0_clean)."""
    if path_release(path) != 'dr4':
        return pd.read_csv(path, usecols=usecols, dtype=dtype)
    df, ctx = _dr4_read_raw(path, usecols, dtype, what, with_2p_flagged)
    return _dr4_finish_rows(df, ctx)


def read_gaia_csv_chunks(path, chunk: int, usecols=None, dtype=None, what: str = 'Gaia table', with_2p_flagged: bool = True):
    """12-16 RAMFIX (ramfix6): read_gaia_csv of a DR4 table in row chunks -- the raw CSV (+ 2p_flagged rows) is read whole (so every
    dtype is the whole-file one), then the sidecar merge / q0 annotation / column selection run per `chunk` rows and each finished
    chunk is yielded; the raw table is released after the last chunk.  pd.concat of the chunks (ignore_index) == read_gaia_csv."""
    if path_release(path) != 'dr4':
        raise SystemExit(f'{what} {path}: read_gaia_csv_chunks is for DR4 tables')
    plan = _dr4_chunk_plan(path, chunk, usecols, dtype, with_2p_flagged)
    print(f"    {Path(path).name}: {'whole CSV read (dtypes not chunk-stable)' if plan is None else 'CSV read in row chunks'}", flush=True)
    if plan is None:                 # dtypes not reproducible chunk-wise: the whole raw table, finished in row chunks
        df, ctx = _dr4_read_raw(path, usecols, dtype, what, with_2p_flagged)
        n = len(df)
        for a in range(0, max(n, 1), chunk):
            yield _dr4_finish_rows(df.iloc[a:a + chunk], ctx)
        del df
        return
    # 12-16 ramfix6: the CSV itself read in `chunk`-row pieces, each cast to the dtype the whole-file read + 2p_flagged concat gives
    # (_dr4_chunk_plan); the 2p_flagged rows are the last piece -- the same rows, order and dtypes as _dr4_read_raw, never whole
    read, fdt, t, ctx = plan
    ctx['what'] = what
    n = 0
    for c in pd.read_csv(path, usecols=read, dtype=ctx.pop('read_dtype'), chunksize=chunk):
        if ctx['sid'] != 'source_id':
            c = c.rename(columns={ctx['sid']: 'source_id'})
        c = _cast_to(c, fdt)
        c.index = pd.RangeIndex(n, n + len(c)); n += len(c)
        yield _dr4_finish_rows(c, ctx)
    if t is not None:
        t = _cast_to(t, fdt)
        t.index = pd.RangeIndex(n, n + len(t))
        for a in range(0, len(t), chunk):
            yield _dr4_finish_rows(t.iloc[a:a + chunk], ctx)


def _cast_to(df, fdt):
    bad = [c for c in df.columns if str(df[c].dtype) != str(fdt[c])]
    return df.astype({c: fdt[c] for c in bad}) if bad else df


_SAFE_UPCAST = {frozenset({'int64', 'float64'}): 'float64'}


def _dr4_chunk_plan(path, chunk, usecols, dtype, with_2p_flagged):
    """12-16 ramfix6: (read columns, final dtypes, aligned 2p_flagged rows, ctx) for a chunked CSV read whose result equals
    _dr4_read_raw's, or None.  Pass 1 reads the CSV in chunks only to learn each column's dtype per chunk; a column whose chunk dtypes
    differ is accepted only for int64 / float64 (the whole-file read gives float64; exact for these integers), anything else -> None.
    The final dtype of each column is that of pd.concat([cone rows, 2p_flagged rows]) (pandas >= 3: decided by the dtypes alone)."""
    from . import gaia_dr4_inputs as GI
    if int(pd.__version__.split('.')[0]) < 3:
        return None
    cone, cmd5 = GI.source_cone(path)
    if Path(path) == cone:
        cmd5 = None
    extra, t2, _ = GI.load_sidecar(cone, cmd5)
    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    if usecols is None:
        keep = hdr
    elif callable(usecols):
        keep = [c for c in hdr if usecols(c)]
    else:
        keep = [c for c in hdr if c in set(usecols)]
    sid = 'SOURCE_ID' if 'SOURCE_ID' in hdr and 'source_id' not in hdr else 'source_id'
    read = list(dict.fromkeys(keep + [sid] + ['gaia_release'] * ('gaia_release' in hdr) + [c for c in INPUT_COLS if c in hdr]
                              + ['beta'] * ('beta' in hdr)))
    dt = dict(dtype or {}); dt[sid] = np.int64
    rdt = {k: v for k, v in dt.items() if k in read}
    seen, first = {}, None
    for c in pd.read_csv(path, usecols=read, dtype=rdt, chunksize=chunk):
        if first is None:
            first = c.iloc[:0].copy()
        for k in c.columns:
            seen.setdefault(k, set()).add(str(c[k].dtype))
    if first is None:
        return None
    csv_dt = {}
    for k, v in seen.items():
        if len(v) == 1:
            csv_dt[k] = first[k].dtype if str(first[k].dtype) in v else next(iter(v))
        elif frozenset(v) in _SAFE_UPCAST:
            csv_dt[k] = np.dtype(_SAFE_UPCAST[frozenset(v)])
        else:
            return None
    proto = first.astype({k: csv_dt[k] for k in first.columns if str(first[k].dtype) != str(csv_dt[k])})
    if sid != 'source_id':
        proto = proto.rename(columns={sid: 'source_id'})
    t = None
    if with_2p_flagged and len(t2):
        t = t2.copy()
        for c in proto.columns:
            if c not in t.columns:
                t[c] = np.nan                 # gaia_model (tpb copies only) is never in a raw cone
        t = t[[c for c in proto.columns]]
        for c in t.columns:
            if str(t[c].dtype) == 'string':
                t[c] = t[c].astype(object)
        if 'gaia_model' in proto.columns:
            return None                       # tpb copy: its gaia_model fill value needs the first row (whole read)
        fdt = dict(pd.concat([proto, t.iloc[:0]], ignore_index=True).dtypes)
    else:
        fdt = dict(proto.dtypes)
    # the read dtype: the requested ones + every column that is not one dtype in all chunks read as its final CSV dtype
    rd = dict(rdt)
    for k, v in seen.items():
        if len(v) > 1:
            rd[k] = csv_dt[k]
    ctx = dict(path=path, cone=cone, ex=extra.set_index('source_id'), keep=keep, usecols=usecols, sid=sid, what=None,
               backfill=GI.BACKFILL_CMD, gi_bool=GI._bool, read_dtype=rd)
    return read, fdt, t, ctx


def _dr4_read_raw(path, usecols, dtype, what, with_2p_flagged):
    from . import gaia_dr4_inputs as GI
    cone, cmd5 = GI.source_cone(path)
    if Path(path) == cone:
        cmd5 = None
    extra, t2, _ = GI.load_sidecar(cone, cmd5)
    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    if usecols is None:
        keep = hdr
    elif callable(usecols):
        keep = [c for c in hdr if usecols(c)]
    else:
        keep = [c for c in hdr if c in set(usecols)]
    sid = 'SOURCE_ID' if 'SOURCE_ID' in hdr and 'source_id' not in hdr else 'source_id'
    read = list(dict.fromkeys(keep + [sid] + ['gaia_release'] * ('gaia_release' in hdr) + [c for c in INPUT_COLS if c in hdr]
                              + ['beta'] * ('beta' in hdr)))      # beta: carried (MATCH_CARRY_COLS)
    dt = dict(dtype or {}); dt[sid] = np.int64
    df = pd.read_csv(path, usecols=read, dtype={k: v for k, v in dt.items() if k in read})
    if sid != 'source_id':
        df = df.rename(columns={sid: 'source_id'})
    if with_2p_flagged and len(t2):
        t = t2.copy()
        for c in df.columns:                          # tpb copies add parallax_orig / zp_tpb / gaia_model
            if c not in t.columns:
                t[c] = df[c].iloc[0] if (c == 'gaia_model' and len(df)) else np.nan
        t = t[[c for c in df.columns]]
        for c in t.columns:
            if str(t[c].dtype) == 'string':
                t[c] = t[c].astype(object)
        df = pd.concat([df, t], ignore_index=True)
    ctx = dict(path=path, cone=cone, ex=extra.set_index('source_id'), keep=keep, usecols=usecols, sid=sid, what=what,
               backfill=GI.BACKFILL_CMD, gi_bool=GI._bool)
    return df, ctx


def _dr4_finish_rows(df, ctx):
    path, ex, keep, usecols, sid, what = ctx['path'], ctx['ex'], ctx['keep'], ctx['usecols'], ctx['sid'], ctx['what']
    miss = ~df['source_id'].isin(ex.index)
    if miss.any():
        raise SystemExit(f'{what} {path}: {int(miss.sum())} rows not in the DR4 sidecar (stale sidecar: {ctx["backfill"]} --force {ctx["cone"]})')
    add = ex.reindex(df['source_id'].to_numpy()).reset_index(drop=True)    # keeps nullable Int64 ids exact
    df = pd.concat([df.drop(columns=[c for c in ex.columns if c in df.columns]).reset_index(drop=True), add], axis=1)
    # spec q0 §4: Gaia-CRF4 sources (QsoCandidates.gaia_crf_source, sidecar) are the quasars: quasar rule, never clean
    is_qso = ctx['gi_bool'](df['gaia_crf_source'].fillna(False), 'gaia_crf_source') if 'gaia_crf_source' in df.columns else None
    df = annotate(df, is_qso=is_qso, what=f'{what} {Path(path).name}')
    side = list(ex.columns)
    out = [c for c in keep if c in df.columns] + [c for c in side if usecols is None or c in keep or (callable(usecols) and usecols(c))
                                                   or (not callable(usecols) and c in set(usecols)) or c in CARRY_COLS]
    if sid != 'source_id':
        out = ['source_id' if c == sid else c for c in out]
    out = list(dict.fromkeys(out + ['gaia_release'] * ('gaia_release' in keep) + OUTPUT_COLS + ['clean_label'] * ('clean_label' in keep)
                           + ['beta'] * ('beta' in df.columns)))
    return df[out].reset_index(drop=True)




# ── single import surface for every DR4 consumer (user 12-03: one DR4 Gaia handling for bp3m, ground and space calibration) ───
def quality_dr4(df, is_qso=None, what: str = 'Gaia DR4 table'):
    """q0-annotated copy of a DR4 cone-format DataFrame that already carries the sidecar columns (load_dr4_gaia does both)."""
    return annotate(df, is_qso=is_qso, what=what)


def load_dr4_gaia(path, usecols=None, dtype=None, what: str = 'Gaia DR4 table', with_2p_flagged: bool = True):
    """Read a DR4 cone (or its tpb copy) + its sidecar, q0-annotated (hard error on a DR3 table: use read_gaia_csv for either)."""
    if path_release(path) != 'dr4':
        raise SystemExit(f'{what} {path}: not a Gaia DR4 table')
    return read_gaia_csv(path, usecols=usecols, dtype=dtype, what=what, with_2p_flagged=with_2p_flagged)


DR4_REF_EPOCH = 2017.5


def require_dr4_epoch(df, what: str = 'Gaia DR4 table'):
    """User 12-03: DR4 keeps its own epoch.  Hard error when a DR4 table's ref_epoch is not 2017.5 (e.g. re-epoched to 2016.0)."""
    col = 'ref_epoch' if 'ref_epoch' in df.columns else ('Gaia_time' if 'Gaia_time' in df.columns else None)
    if col is None:
        raise SystemExit(f'{what}: no ref_epoch column (cannot verify the DR4 epoch 2017.5)')
    ep = pd.to_numeric(df[col], errors='coerce').to_numpy(float)
    bad = np.isfinite(ep) & (np.abs(ep - DR4_REF_EPOCH) > 1e-6)
    if bad.any() or not np.isfinite(ep).any():
        raise SystemExit(f'{what}: {int(bad.sum())} rows with ref_epoch != {DR4_REF_EPOCH} (values {sorted(set(np.round(ep[bad], 4)))[:5]}); '
                         f'DR4 tables are never re-epoched (user 12-03)')
    return df


def seed_mask(df, what: str = 'Gaia table') -> np.ndarray:
    """Cross-match seed mask: DR4 = q0_ref_ok (2p included); DR3 tables = the frozen clean_label / RUWE rule of each caller."""
    return ref_ok(df, what)


def calibrator_mask(df, what: str = 'Gaia DR4 calibrators') -> np.ndarray:
    """Calibration grade on DR4 (Euclid / ground / HST calibrators): q0_clean & finite PM and parallax."""
    ok = clean(df, what)
    for c in ('pmra', 'pmdec', 'parallax'):
        if c not in df.columns:
            raise SystemExit(f'{what}: column {c} missing')
        ok = ok & np.isfinite(pd.to_numeric(df[c], errors='coerce').to_numpy(float))
    return ok


def is_qso_dr4(df, what: str = 'Gaia DR4 table') -> np.ndarray:
    """Spec q0 §4 is_qso on DR4: the Gaia-CRF4 sources (QsoCandidates.gaia_crf_source = true; DR4 sidecar column
    gaia_crf_source).  Missing column = hard error (the sidecar is required on DR4)."""
    if 'gaia_crf_source' not in df.columns:
        raise SystemExit(f'{what}: no gaia_crf_source column (DR4 sidecar missing; read DR4 tables with read_gaia_csv)')
    v = df['gaia_crf_source']
    return np.array([x is True or (isinstance(x, (bool, np.bool_)) and bool(x)) or (isinstance(x, str) and x.strip().lower() == 'true')
                     for x in v.to_numpy(object)], bool)


def qso_mask_dr4(df, what: str = 'Gaia DR4 quasars') -> np.ndarray:
    """THE DR4 quasar rule (user 12-03; spec q0 §4): is_qso (Gaia-CRF4) & full main-AGIS row & ipd_gof_harmonic_amplitude < 0.2 &
    astrometric_gof_al < 3 -- i.e. q0_astrom_ok of a row annotated with is_qso (read_gaia_csv does that from gaia_crf_source).
    No Eq. 44, no stellar C*, no RUWE; quasars are never q0_clean.  Used by every DR4 QSO selection (QSO anchors / vetting)."""
    for c in ('q0_astrom_ok', 'q0_sol', 'q0_clean'):
        if c not in df.columns:
            raise SystemExit(f'{what}: no {c} column (read DR4 tables with bp3m.gaia_quality.read_gaia_csv)')
    q = is_qso_dr4(df, what)
    if (q & df['q0_clean'].fillna(False).to_numpy(bool)).any():
        raise SystemExit(f'{what}: a Gaia-CRF4 quasar is q0_clean (the table was annotated without is_qso)')
    return q & (df['q0_sol'].astype(str).to_numpy() == 'full') & df['q0_astrom_ok'].fillna(False).to_numpy(bool)


def keep_cols(base, columns) -> list:
    """Column selection of a Gaia catalogue kept downstream (v1 stellar_astrometry / v2 master): the `base` columns present, plus on
    a q0-annotated DR4 table (q0_sol present) every MATCH_CARRY_COLS column (beta is a DR3 cone column too: carried on DR4 only, so
    DR3 outputs are unchanged)."""
    cols = list(columns)
    out = [c for c in base if c in cols]
    if 'q0_sol' in cols:
        out += [c for c in MATCH_CARRY_COLS if c in cols and c not in out]
    if 'd4k_status' in cols:                  # 12-09: a d4k copy -- its status / flags travel with the Gaia astrometry
        out += [c for c in D4K_CARRY_COLS if c in cols and c not in out]
    return out


def match_carry(gdf, idx=None, what: str = 'matched Gaia table') -> dict:
    """MATCH_CARRY_COLS of a q0-annotated DR4 Gaia table (rows idx, positional) for a matched-Gaia output; {} on DR3 tables
    (DR3 outputs unchanged).  A DR4 table missing any of them is a hard error (read it with read_gaia_csv; beta is a cone column,
    n10 / n10_56 come from the sidecar)."""
    if 'q0_ref_ok' not in getattr(gdf, 'columns', ()) and not df_is_dr4(gdf):
        return {}
    miss = [c for c in MATCH_CARRY_COLS if c not in gdf.columns]
    if miss:
        raise SystemExit(f'{what}: DR4 Gaia table lacks {miss} (read DR4 tables with bp3m.gaia_quality.read_gaia_csv)')
    sub = gdf if idx is None else gdf.iloc[idx]
    return {c: sub[c].to_numpy() for c in MATCH_CARRY_COLS}


def ensure_sidecar(cone, verbose: bool = True):
    from .gaia_dr4_inputs import ensure_sidecar as _e
    return _e(cone, verbose=verbose)


def crowding_counts(source_id, ra, dec):
    from .gaia_dr4_crowding import counts as _c
    return _c(source_id, ra, dec)


if __name__ == '__main__':
    from bp3m.gaia_dr4_inputs import _main
    sys.exit(_main())
