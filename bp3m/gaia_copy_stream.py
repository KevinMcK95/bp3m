"""12-20 ps3cs (user OK 12-20): chunked build of the d4k corrected copy (same file and sidecar as gaia_d4k.build_copy, without the
whole cone in memory).

gaia_d4k.build_copy reads the whole cone (pd.read_csv), runs gaia_d4k.correct on all rows and writes the copy with one to_csv: on the
9.85 M-row NGC_6656 cone (3.5 x 3.2 deg) that peaked at 27.6 GB (12-20 00:30 PT slice guard).  correct() is row-wise (the X store
registration already calls it per chunk with the sidecar passed once; identity gate 1142), so here:
  pass 1: the cone is read in chunks only to learn each column's dtype per chunk and resolve the dtype the whole read gives
          (same rule and refusals as gaia_store_stream._c_chunks: int64+float64 -> float64; bool-only / str-only object columns);
  pass 2: each chunk is cast to those dtypes, stamp-checked, corrected (sidecar read once) and appended to the .csv.tmp
          (header from the first chunk only), then the .tmp replaces the copy as in build_copy;
  counts: summed per chunk; the two medians from the per-chunk k arrays (same values as correct()'s); the status dict is ordered by
          count (descending) -- ties may be listed in another order than value_counts (dict content identical).
The reuse rule (sidecar verifies) and the sidecar JSON are build_copy's.  gaia_d4k.py is NOT edited; install() replaces its module
attribute build_copy (every caller looks it up at call time: bp3m_run Step 1, gaia_store_build, gaia_release, reference_table).
BP3M_COPY_STREAM=0: the whole-table build_copy.  Chunk rows: BP3M_COPY_STREAM_CHUNK (default 2**17; must be a multiple of 2**17).
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

_WHOLE = None


def _chunk() -> int:
    c = int(os.environ.get('BP3M_COPY_STREAM_CHUNK', str(2 ** 17)))
    if c <= 0 or c % 2 ** 17:
        raise ValueError(f'BP3M_COPY_STREAM_CHUNK={c}: must be a positive multiple of 2**17')
    return c


def _dtype_plan(cone: Path, chunk: int) -> dict:
    """Per column the dtype pd.read_csv(cone, dtype={'source_id': int64}) gives on the whole file (pandas >= 3)."""
    from pandas.core.dtypes.concat import concat_compat
    if int(pd.__version__.split('.')[0]) < 3:
        raise RuntimeError('chunked d4k copy needs pandas >= 3 (concat dtypes decided by dtypes alone)')
    samples, fvals, otypes = {}, set(), {}
    n = 0
    for c in pd.read_csv(cone, dtype={'source_id': np.int64}, chunksize=chunk):
        for k in c.columns:
            s = c[k]; d = str(s.dtype)
            samples.setdefault(k, {}).setdefault(d, s.iloc[:1].copy())
            if d == 'float64' and s.notna().any():
                fvals.add(k)
            elif d == 'object':
                otypes.setdefault(k, set()).update(type(v).__name__ for v in s[s.notna()].to_numpy())
        n += len(c)
        del c
    if n == 0:
        raise RuntimeError(f'{cone.name}: no CSV rows')
    out = {}
    for k, ds in samples.items():
        if len(ds) == 1:
            out[k] = next(iter(ds.values())).dtype
            continue
        fin = concat_compat([v._values for v in ds.values()]).dtype
        ks = set(ds)
        ok = ks <= {'int64', 'float64'} and str(fin) == 'float64'
        if not ok and str(fin) == 'object' and k not in fvals and 'int64' not in ks:
            vt = set(otypes.get(k, set())) | (ks & {'bool', 'str'})
            ok = vt <= {'bool'} or vt <= {'str'}
        if not ok:
            raise RuntimeError(f'{cone.name}: column {k} chunk dtypes {sorted(ks)} are not reproducible chunk-wise '
                               f'(BP3M_COPY_STREAM=0 builds the copy whole)')
        out[k] = fin
    return out


def build_copy_streamed(cone, force: bool = False, verbose: bool = True) -> Path:
    from . import gaia_d4k as D, gaia_release as _gr, gaia_quality as GQ
    pkg = D.load(); policy = D.domain_policy()
    cone = Path(os.path.abspath(cone))
    _gr.check_stamp(cone, 'd4k source table', 'dr4')
    out = D.copy_path(cone, pkg, policy); side = Path(str(out) + '.json')
    m5 = D._md5(cone); ssha = D._sha(D.sidecar_path(cone)) if D.sidecar_path(cone).exists() else None
    if out.exists() and side.exists() and not force:                       # = build_copy's reuse rule
        meta = json.loads(side.read_text())
        if (meta.get('source_md5') == m5 and meta.get('build_version') == D.BUILD_VERSION and meta.get('d4k_inputs_sha256') == ssha
                and (meta.get('d4k_package') or {}).get('manifest_sha256') == pkg.manifest_sha256 and meta.get('d4k_domain_policy') == policy
                and meta.get('copy_md5') == D._md5(out)):
            return out
    ch = _chunk()
    plan = _dtype_plan(cone, ch)
    sc = D.read_sidecar(cone)
    V = pkg.V
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix('.csv.tmp')
    tot = None; k_d4k, k_cat = [], []
    first = True
    for c in pd.read_csv(cone, dtype={'source_id': np.int64}, chunksize=ch):
        c = GQ._cast_to(c, plan)
        _gr.check_stamp(cone, 'd4k source table', 'dr4', c)
        Dc, cc = D.correct(c, cone, pkg, policy, sidecar=sc)
        Dc.to_csv(tmp, index=False, mode='w' if first else 'a', header=first)
        first = False
        st = Dc['d4k_status'].astype(str).to_numpy()
        use = st == D.STATUS_D4K
        if use.any():
            k_d4k.append(Dc.loc[use, ['d4k_k_pmra', 'd4k_k_pmdec', 'd4k_k_plx']].to_numpy(float))
            k_cat.append(np.stack([Dc.loc[use, c2].to_numpy(float) / Dc.loc[use, c2 + '_cat'].to_numpy(float)
                                   for c2 in ('pmra_error', 'pmdec_error', 'parallax_error')], 1))
        if tot is None:
            tot = {'n_rows': 0, 'n_2p': 0, 'n_6p': 0, 'status': {}, 'n_n10_low_conf_d4k': 0,
                   'flag_counts_evaluated': {k: 0 for k in cc['flag_counts_evaluated']},
                   'excluded_domain_by_flag': {k: 0 for k in cc['excluded_domain_by_flag']},
                   'sidecar': cc['sidecar'], 'sidecar_sha256': cc['sidecar_sha256'], 'n_unavailable_listed': cc['n_unavailable_listed']}
        for k in ('n_rows', 'n_2p', 'n_6p', 'n_n10_low_conf_d4k'):
            tot[k] += cc[k]
        for grp in ('status', 'flag_counts_evaluated', 'excluded_domain_by_flag'):
            for k, v in cc[grp].items():
                tot[grp][k] = tot[grp].get(k, 0) + v
        del c, Dc
    if tot is None:
        raise RuntimeError(f'{cone.name}: no CSV rows')
    tmp.replace(out)
    st = dict(sorted(tot['status'].items(), key=lambda kv: -kv[1]))
    n6 = max(tot['n_6p'], 1)
    counts = {'n_rows': tot['n_rows'], 'n_2p': tot['n_2p'], 'n_6p': tot['n_6p'], 'status': st,
              'frac_of_6p': {k: v / n6 for k, v in st.items() if k != D.STATUS_2P},
              'n_n10_low_conf_d4k': tot['n_n10_low_conf_d4k'],
              'flag_counts_evaluated': tot['flag_counts_evaluated'], 'excluded_domain_by_flag': tot['excluded_domain_by_flag'],
              'sidecar': tot['sidecar'], 'sidecar_sha256': tot['sidecar_sha256'], 'n_unavailable_listed': tot['n_unavailable_listed']}
    if k_d4k:
        kd = np.concatenate(k_d4k); kc = np.concatenate(k_cat)
        counts['median_k_pmra_pmdec_plx'] = [float(np.median(kd[:, j])) for j in range(3)]
        counts['median_sigma_ratio_vs_catalogue_pmra_pmdec_plx'] = [float(np.median(kc[:, j])) for j in range(3)]
        counts['interim_factor_replaced'] = 1.165
    side.write_text(json.dumps(_gr.stamp({
        'zp': D.COPY_TAG, 'correction_mode': 'd4k', 'build_version': D.BUILD_VERSION, 'source': str(cone), 'source_md5': m5,
        'copy_md5': D._md5(out), 'd4k_inputs': str(D.sidecar_path(cone)), 'd4k_inputs_sha256': ssha, 'd4k_domain_policy': policy,
        'd4k_package': pkg.provenance(), 'counts': counts,
        'correction': 'd4k rows: parallax - tentative_parallax_bias - mean_plx - zp_star, pm - mean_pm (glide kept); 5x5 = catalogue '
                      'position block + d4k (pm, plx) block + cross terms x k; 2p rows catalogue; excluded rows catalogue values, '
                      'astrometry blanked downstream (apply_reference_domain)',
        'created': datetime.datetime.now().isoformat(timespec='seconds')}, 'dr4'), indent=1))
    if verbose:
        print(f'  d4k copy {out.name} (chunked, {ch} rows): {st.get(D.STATUS_D4K, 0)} d4k / {counts["n_6p"]} 6p rows, {counts["n_2p"]} 2p; '
              f'excluded { {k: v for k, v in st.items() if k.startswith("excluded")} }; n10 80-137 {counts["n_n10_low_conf_d4k"]}', flush=True)
    return out


def install() -> None:
    """Replace gaia_d4k.build_copy by the chunked build (idempotent)."""
    global _WHOLE
    from . import gaia_d4k as D
    if D.build_copy is not build_copy_streamed:
        _WHOLE = D.build_copy
        D.build_copy = build_copy_streamed
