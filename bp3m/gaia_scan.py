"""Gaia DR3 scan-direction moments per source (11-09; user: scan-law geometry of the Gaia position floor).

DR3 gaia_source publishes, per source, the moments of the distribution of scan position angles theta (from local North through
East) of its transits (Lindegren et al. 2021): scan_direction_strength_k{1..4} = |<exp(i k theta)>| and scan_direction_mean_k{1..4}
= arg(<exp(i k theta)>) / k (deg).  The 2x2 along-scan position information of a source depends only on the k = 2 pair:
B = I + s2 [[-cos 2m, sin 2m], [sin 2m, cos 2m]] in (alpha*, delta) (eigenvalues 1 +- s2), used by bp3m.gaia_corrected for the
scan-law position floor c^2 B^-1 (stage3d_real4c_floorgeom.py: 6p prefers it over isotropic / RA-Dec floors by dAIC 79 / 53).
Fetched server-side by synchronous TAP upload joins on source_id (the bp3m.gaia_n10 pattern; 2k-source chunks).  Mirrors in order:
Heidelberg gaiadr3.gaia_source, ESA gaiadr3.gaia_source (GAVO's dr3lite has no scan columns).
Checks (hard errors, never a fallback): every source returned exactly once and no unknown source_id; int64-exact ids; CROSS-MIRROR:
a random subsample (20; ESA sync joins are slow) re-fetched from the other mirror agrees to 1e-6 (nulls must agree).  DR3 itself leaves the moments NULL
for some sources (1.5 % of the stage3d sample): kept as NaN and counted in the sidecar; the consumer decides (gaia_corrected: B = I).
Cache: <out_dir>/<stem>_scandir.parquet + .json sidecar (sha256 of the source set and file, mirrors, check); resumable chunk parts in
<out_dir>/<stem>_scandir_parts_<set key>/."""
from __future__ import annotations
import datetime, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from .gaia_n10 import set_key, _sha

MIRRORS = {'heidelberg': ('https://gaia.ari.uni-heidelberg.de/tap', 'gaiadr3.gaia_source'),
           # 11-13: AIP Potsdam added (ESA HTTP 429 rate limits / upload-join timeouts failed the cross-mirror check of ssh 249/260);
           # verified: same upload join, values identical to ARI.  Order = fetch preference; the cross-check uses the others in this order.
           'aip': ('https://gaia.aip.de/tap', 'gaiadr3.gaia_source'),
           'esa': ('https://gea.esac.esa.int/tap-server/tap', 'gaiadr3.gaia_source')}
COLS = [f'scan_direction_strength_k{k}' for k in range(1, 5)] + [f'scan_direction_mean_k{k}' for k in range(1, 5)]
CHUNK = 2_000
NCHECK = 20          # 11-09: ESA sync upload joins are slow (20 sources ~66 s, 50 ~190 s; 200 timed out) -> a 20-source check
QUERY = 'SELECT u.source_id, ' + ', '.join(f'g.{c}' for c in COLS) + ' FROM TAP_UPLOAD.t AS u JOIN {tab} AS g ON g.source_id = u.source_id'


def _run(sid, mirrors, retries=2):
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('DR3 scan TAP query')
    import pyvo
    from astropy.table import Table
    tbl = Table({'source_id': sid}); errors = []
    for m in mirrors:
        url, tab = MIRRORS[m]
        for k in range(retries):
            try:
                res = pyvo.dal.TAPService(url).run_sync(QUERY.format(tab=tab), uploads={'t': tbl}, maxrec=10_000_000, timeout=600)
                if res.query_status != 'OK':
                    raise RuntimeError(f'result status {res.query_status}')
                r = res.to_table().to_pandas(); r_id = r.source_id.to_numpy(np.int64)
                if len(np.unique(r_id)) != len(r_id) or not np.isin(r_id, sid).all() or len(r_id) != len(sid):
                    raise RuntimeError(f'{len(r_id)} rows for {len(sid)} sources (missing / unknown / repeated)')
                r = r.set_index(r.source_id.astype(np.int64)).reindex(sid)
                return r[COLS].astype(float).reset_index(drop=True), m
            except Exception as exc:                     # noqa: BLE001 - retry / next mirror, then hard error
                errors.append(f'{m} attempt {k + 1}: {str(exc)[:160]}'); time.sleep(10 * (k + 1))
    raise RuntimeError('gaia_scan: all TAP mirrors failed: ' + ' | '.join(errors))


def moments_path(out_dir, stem) -> Path:
    return Path(out_dir) / f'{stem}_scandir.parquet'


def ensure(out_dir, stem, sid, verbose=True) -> tuple[pd.DataFrame, Path]:
    """Scan moments for the sources sid (fetched, or reused when the cache's source set and sidecar verify).
    Returns (DataFrame indexed by source_id in the order of sid, columns COLS; NaN where DR3 has none, path)."""
    sid = np.asarray(sid, np.int64)
    if len(np.unique(sid)) != len(sid):
        raise SystemExit('gaia_scan: duplicate source_ids')
    if not (sid % 128 == 0).all():
        raise SystemExit('gaia_scan: source_id integrity (not int64-exact)')
    key = set_key(sid); out = moments_path(out_dir, stem); side = Path(str(out) + '.json')
    if out.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get('source_set_sha256') == key and meta.get('sha256') == _sha(out):
            return pd.read_parquet(out).set_index('source_id').loc[sid, COLS], out
        if verbose:
            print(f'  scan moments {out.name}: source set / file changed, refetching', flush=True)
    parts = Path(out_dir) / f'{stem}_scandir_parts_{key[:12]}'; parts.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for i in range(0, len(sid), CHUNK):
        p = parts / f'part_{i // CHUNK:04d}.parquet'
        if not p.exists():
            d, m = _run(sid[i:i + CHUNK], list(MIRRORS)); d.insert(0, 'source_id', sid[i:i + CHUNK]); d['mirror'] = m; d.to_parquet(p)
            if verbose and (i // CHUNK) % 25 == 0:
                print(f'    scan moments: {min(i + CHUNK, len(sid)):,}/{len(sid):,} ({m}, {time.time() - t0:.0f} s)', flush=True)
    C = pd.concat([pd.read_parquet(parts / f'part_{i // CHUNK:04d}.parquet') for i in range(0, len(sid), CHUNK)], ignore_index=True)
    if len(C) != len(sid) or not (C.source_id.to_numpy(np.int64) == sid).all():
        raise SystemExit(f'gaia_scan {stem}: incomplete or out of order ({len(C)} vs {len(sid)}); delete {parts}')
    rng = np.random.default_rng(int(sid[0] % 2**32)); k = np.sort(rng.choice(len(sid), min(NCHECK, len(sid)), replace=False))
    prod = C.mirror.iloc[k].to_numpy(); used = []
    for pm in sorted(set(prod)):
        j = k[prod == pm]; others = [m for m in MIRRORS if m != pm]
        d, m_ = _run(sid[j], others, retries=3); used.append(m_)
        a, b = C.iloc[j][COLS].to_numpy(float), d[COLS].to_numpy(float)
        if not (np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=1e-6)):
            raise SystemExit(f'gaia_scan {stem}: cross-mirror check FAILED ({pm} vs {m_})')
    C[['source_id'] + COLS + ['mirror']].to_parquet(out)
    n_null = int(C.scan_direction_strength_k2.isna().sum())
    side.write_text(json.dumps(dict(
        n_sources=len(sid), source_set_sha256=key, sha256=_sha(out), mirrors=sorted(set(C.mirror)), n_null_dr3=n_null,
        cross_check=dict(n=len(k), mirrors=sorted(set(used))), query=QUERY, chunk=CHUNK, created=datetime.datetime.now().isoformat(timespec='seconds')), indent=1))
    if verbose:
        print(f'  scan moments {out.name}: {len(sid):,} sources via {sorted(set(C.mirror))}; {n_null} NULL in DR3; cross-check {len(k)} identical', flush=True)
    return C.set_index('source_id').loc[sid, COLS], out


def info_matrix(s2, m2_deg, s2_max=0.95):
    """B = I + s2 R(m) (normalised along-scan information) per row; NaN moments -> B = I (no scan information).  (n, 2, 2)."""
    s = np.clip(np.nan_to_num(np.asarray(s2, float), nan=0.0), 0, s2_max); m = np.radians(np.nan_to_num(np.asarray(m2_deg, float), nan=0.0))
    c, sn = np.cos(2 * m), np.sin(2 * m)
    B = np.zeros((len(s), 2, 2)); B[:, 0, 0] = 1 - s * c; B[:, 1, 1] = 1 + s * c; B[:, 0, 1] = B[:, 1, 0] = s * sn
    return B


def inv_info_power(s2, m2_deg, gamma=1.0, s2_max=0.95):
    """B^-gamma per row via the projectors of R (R^2 = I): (1+s)^-g P+ + (1-s)^-g P-.  NaN moments -> identity."""
    s = np.clip(np.nan_to_num(np.asarray(s2, float), nan=0.0), 0, s2_max); m = np.radians(np.nan_to_num(np.asarray(m2_deg, float), nan=0.0))
    c, sn = np.cos(2 * m), np.sin(2 * m)
    R = np.zeros((len(s), 2, 2)); R[:, 0, 0] = -c; R[:, 1, 1] = c; R[:, 0, 1] = R[:, 1, 0] = sn
    I = np.eye(2)[None]
    return (1 + s)[:, None, None] ** (-gamma) * 0.5 * (I + R) + (1 - s)[:, None, None] ** (-gamma) * 0.5 * (I - R)
