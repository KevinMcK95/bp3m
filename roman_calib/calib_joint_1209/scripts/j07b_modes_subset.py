"""j07b: d4k Gaia field modes for the Gaia CALIBRATORS ACTUALLY MATCHED in a field (match/<set>_rows.parquet Gaia keys), when the
whole-cone build (bp3m.gaia_d4k.build_field_modes: n x 3 x K float64 for ~2M LMC d4k rows) does not fit the RAM budget.
The algebra is bp3m.gaia_d4k.build_field_modes VERBATIM (same _grid, _Nystrom, TRACE_STEPS, MODE_TOL check against the exact
field_cov, remainder R, PSD check), only the source list is the matched subset.  The truncated basis (eigenvectors of W'W) depends on
the source set, so the result is the d4k kernel represented on THESE sources; the 1e-3 check is made on the subset itself.
usage: j07b_modes_subset.py <field> <spacing_deg> <set> [<set> ...]; writes gaia/<field>/modes_roman.npz (+ .json); never overwrites."""
import sys, json, datetime
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(__file__).resolve().parent.parent


def main():
    from bp3m import gaia_d4k as D4
    f, sp_deg, sets = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    out = RUN / 'gaia' / f / 'modes_roman.npz'
    if out.exists():
        raise SystemExit(f'{out} exists')
    meta_t = json.load(open(RUN / 'gaia' / f / 'meta_d4k09.json')); cp = meta_t['d4k_copy']
    pkg = D4.load(); D4.check_copy(cp, pkg)
    ids = set()
    for s in sets:
        X = pd.read_parquet(RUN / 'match' / f'{s}_rows.parquet', columns=['key'])
        ids |= {int(k[1:]) for k in X.key.unique() if k.startswith('g')}
    d = pd.read_csv(cp, usecols=['source_id', 'ra', 'dec', 'gmag', 'd4k_status'], dtype={'source_id': np.int64})
    T = d[(d.d4k_status == D4.STATUS_D4K) & d.source_id.isin(ids)].drop_duplicates('source_id').sort_values('source_id').reset_index(drop=True)
    if len(T) != len(ids):
        raise SystemExit(f'{len(ids) - len(T)} matched Gaia keys are not d4k rows of the copy')
    import re
    mm = re.search(r'_ra(?P<ra>-?[\d.]+)_dec(?P<dec>[+-]?[\d.]+)_w', Path(meta_t['source_csv']).name); c_ra, c_dec = float(mm['ra']), float(mm['dec'])
    n = len(T); ra, dec, G = T.ra.to_numpy(float), T.dec.to_numpy(float), T.gmag.to_numpy(float)
    zra, zde = D4._grid(ra, dec, c_ra, c_dec, sp_deg)
    NY = D4._Nystrom(pkg, zra, zde, c_ra, c_dec)
    WtW = np.zeros((NY.r, NY.r)); Kd = np.zeros((n, 3, 3)); chunk = 400
    for s in range(0, n, chunk):
        e = min(s + chunk, n); W, kd = NY.chunk(ra[s:e], dec[s:e], G[s:e]); WtW += W.T @ W; Kd[s:e] = kd
    lam, U = np.linalg.eigh(WtW); o = np.argsort(lam)[::-1]; lam, U = np.clip(lam[o], 0, None), U[:, o]; cum = np.cumsum(lam) / lam.sum()
    rng = np.random.default_rng(0); j = np.sort(rng.choice(n, size=min(400, n), replace=False))
    Kex = pkg.V.field_cov(pkg.m, ra[j], dec[j], G[j], c_ra, c_dec)
    Wj, _ = NY.chunk(ra[j], dec[j], G[j]); Wj = Wj.reshape(len(j), 3, -1)
    err = K = None
    for fr in D4.TRACE_STEPS:
        K = int(min(np.searchsorted(cum, fr) + 1, len(lam))); Wjk = Wj @ U[:, :K]
        Kap = np.einsum('ick,jdk->icjd', Wjk, Wjk); Kap[np.arange(len(j)), :, np.arange(len(j)), :] = Kd[j]
        err = float(np.abs(Kap - Kex).max() / np.abs(Kex).max())
        if err <= D4.MODE_TOL: break
    if err > D4.MODE_TOL:
        raise SystemExit(f'modes check {err:.2e} > {D4.MODE_TOL} at spacing {sp_deg}')
    Wk = np.zeros((n, 3, K))
    for s in range(0, n, chunk):
        e = min(s + chunk, n); W, _ = NY.chunk(ra[s:e], dec[s:e], G[s:e]); Wk[s:e] = (W @ U[:, :K]).reshape(e - s, 3, K)
    R = Kd - np.einsum('ick,idk->icd', Wk, Wk); R = 0.5 * (R + np.transpose(R, (0, 2, 1)))
    if (np.linalg.eigvalsh(R) < -1e-10 * np.abs(Kd).max()).any():
        raise SystemExit('R not PSD')
    np.savez(out, source_id=T.source_id.to_numpy(np.int64), M=np.zeros((n, 3)), W=Wk, R=R, qso_excluded=np.zeros(0, np.int64), model=np.array('d4k'),
             calibration=np.array(f'd4k {pkg.version}'), sha256_calibration=np.array(pkg.manifest_sha256),
             created=np.array(datetime.datetime.now().isoformat(timespec='seconds')), conditioning=np.array('none'), centre=np.array([c_ra, c_dec]),
             spacing_deg=np.array(sp_deg), n_inducing=np.array(len(zra)), check_rel_err=np.array(err), K=np.array(K), modes_version=np.array(D4.MODES_VERSION))
    meta = dict(model='d4k', subset='matched Gaia calibrator keys of sets ' + ','.join(sets), d4k_package=pkg.provenance(), copy=cp, centre=[c_ra, c_dec],
                spacing_deg=sp_deg, n_inducing=int(len(zra)), n_sources=n, K=K, trace_fraction=float(cum[K - 1]), check_rel_err=err, tol=D4.MODE_TOL,
                code='calib_joint_1209/scripts/j07b_modes_subset.py (= bp3m.gaia_d4k.build_field_modes algebra on a source subset)')
    Path(str(out) + '.json').write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({k: meta[k] for k in ('n_sources', 'K', 'n_inducing', 'check_rel_err', 'trace_fraction')}))


if __name__ == '__main__':
    main()
