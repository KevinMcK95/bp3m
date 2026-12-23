"""12-22: add sources to an existing d4k field-modes file WITHOUT changing its rows or its mode basis.

The file's modes are W_k = W_ny U_K: W_ny the Nystroem factors on an inducing grid, U_K the leading eigenvectors of W_ny^T W_ny.
The grid is rebuilt from the file's own sources and spacing, and U_K = W_ny^T W_k / lam_k (lam_k = |W_k|^2) from the stored rows;
W_ny U_K must reproduce the stored rows (ROW_RTOL) or nothing is written.  A new source gets W = W_ny(source) U_K and the remainder
R = K(0) - W W^T, i.e. the values a source of this basis has; its covariances with every source are checked against the exact
field_cov (EXTEND_TOL)."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from . import gaia_d4k as D

ROW_RTOL = 1e-8
EXTEND_TOL = 1e-2      # user 12-22: covariance error of an added source < 1% (of the largest field covariance), against EVERY source of the file


def extend_field_modes(npz, copies, extra_ids, out_npz, chunk=400, check_n=400, seed=0, tol=None):
    npz, out = Path(npz), Path(out_npz); tol = EXTEND_TOL if tol is None else float(tol)     # an explicit tol is recorded in the sidecar
    if out.exists():
        raise D.D4KError(f'{out}: exists (never overwritten)')
    pkg = D.load(); z = dict(np.load(npz, allow_pickle=False)); meta = json.loads(Path(str(npz) + '.json').read_text())
    if str(z['model']) != 'd4k' or str(z['sha256_calibration']) != pkg.manifest_sha256:
        raise D.D4KError(f'{npz.name}: not a mode file of the loaded d4k package')
    rows = []
    for p in copies:
        D.check_copy(p, pkg)
        d = pd.read_csv(p, usecols=['source_id', 'ra', 'dec', 'gmag', 'd4k_status'], dtype={'source_id': np.int64})
        rows.append(d[d.d4k_status == D.STATUS_D4K])
    T = pd.concat(rows, ignore_index=True).drop_duplicates('source_id').set_index('source_id')
    sid = z['source_id'].astype(np.int64); Wk = z['W']; n, _, K = Wk.shape; c_ra, c_dec = (float(v) for v in z['centre'])
    if not np.isin(sid, T.index).all():
        raise D.D4KError('sources of the mode file are missing from the Gaia copies')
    extra = np.unique(np.asarray(extra_ids, np.int64)); extra = extra[~np.isin(extra, sid)]
    no_term = extra[~np.isin(extra, T.index)]; extra = extra[np.isin(extra, T.index)]      # 2p / excluded rows carry no field term
    if len(extra) == 0:
        raise D.D4KError('no new d4k source to add')
    get = lambda ids: tuple(T.loc[ids, c].to_numpy(float) for c in ('ra', 'dec', 'gmag'))
    ra, dec, G = get(sid); xra, xde, xG = get(extra)
    zra, zde = D._grid(ra, dec, c_ra, c_dec, float(z['spacing_deg']))
    if len(zra) != int(z['n_inducing']):      # 12-22: files built before the grid pruning (GRID_KEEP) use the full rectangle; the stored rows are checked below
        _keep = D.GRID_KEEP; D.GRID_KEEP = float('inf')
        try:
            zra, zde = D._grid(ra, dec, c_ra, c_dec, float(z['spacing_deg']))
        finally:
            D.GRID_KEEP = _keep
    if len(zra) != int(z['n_inducing']):
        raise D.D4KError(f"inducing grid not reproduced: {len(zra)} points, file {int(z['n_inducing'])}")
    NY = D._Nystrom(pkg, zra, zde, c_ra, c_dec)
    lam = np.einsum('nik,nik->k', Wk, Wk); U = np.zeros((NY.r, K))
    for s in range(0, n, chunk):
        W, _ = NY.chunk(ra[s:s + chunk], dec[s:s + chunk], G[s:s + chunk]); U += W.T @ Wk[s:s + chunk].reshape(-1, K)
    U /= lam
    rng = np.random.default_rng(seed); j = np.sort(rng.choice(n, min(check_n, n), replace=False))
    Wj, _ = NY.chunk(ra[j], dec[j], G[j]); row_err = float(np.abs((Wj @ U).reshape(-1, 3, K) - Wk[j]).max() / np.abs(Wk).max())
    if row_err > ROW_RTOL:
        raise D.D4KError(f'stored rows not reproduced: {row_err:.2e} > {ROW_RTOL}')
    Wx, Kd = [], []
    for s in range(0, len(extra), chunk):
        W, kd = NY.chunk(xra[s:s + chunk], xde[s:s + chunk], xG[s:s + chunk]); Wx.append((W @ U).reshape(-1, 3, K)); Kd.append(kd)
    Wx, Kd = np.concatenate(Wx), np.concatenate(Kd); R = Kd - np.einsum('ick,idk->icd', Wx, Wx); R = 0.5 * (R + R.transpose(0, 2, 1))
    if np.linalg.eigvalsh(R).min() < -1e-10 * np.abs(Kd).max():
        raise D.D4KError('remainder R of a new source is not PSD')
    err = 0.0; o_ra, o_de, o_G = np.r_[ra, xra], np.r_[dec, xde], np.r_[G, xG]      # every added source x every source (old + added)
    for a0 in range(0, len(extra), check_n):
        e = np.arange(a0, min(a0 + check_n, len(extra))); m = len(e)
        for b0 in range(0, n + len(extra), check_n):
            q = np.arange(b0, min(b0 + check_n, n + len(extra)))
            Wq = np.concatenate([Wk[q[q < n]], Wx[q[q >= n] - n]])
            Kex = pkg.V.field_cov(pkg.m, np.r_[xra[e], o_ra[q]], np.r_[xde[e], o_de[q]], np.r_[xG[e], o_G[q]], c_ra, c_dec)
            Kap = np.einsum('ick,jdk->icjd', Wx[e], Wq); df = np.abs(Kap - Kex[:m, :, m:, :])
            df[(q[None, :] == (e + n)[:, None]).nonzero()[0], :, (q[None, :] == (e + n)[:, None]).nonzero()[1], :] = 0.0     # R restores a source's own block
            err = max(err, float(df.max() / np.abs(Kex).max()))
    if err > tol:
        raise D.D4KError(f'new sources: covariance error {err:.2e} > {tol} (outside the reach of the file\'s grid)')
    z.update(source_id=np.r_[sid, extra], M=np.r_[z['M'], np.zeros((len(extra), 3))], W=np.r_[Wk, Wx], R=np.r_[z['R'], R],
             created=np.array(datetime.datetime.now().isoformat(timespec='seconds')))
    # 12-23 (audit, fourth review item 3): two processes may build the same name.  Both files are written under private names and
    # published with os.link, which fails when the name exists; the sidecar first, so a reader never sees the npz without it.
    out.parent.mkdir(parents=True, exist_ok=True); t_npz = out.with_name(f'{out.stem}.tmp{os.getpid()}.npz'); t_js = Path(str(t_npz) + '.json')
    rec = dict(extended_from=str(npz), n_added=int(len(extra)), n_requested_without_field_term=int(len(no_term)), row_rel_err=row_err, new_check_rel_err=err, new_check_tol=tol)
    try:
        np.savez(t_npz, **z)
        meta.update(n_sources=int(n + len(extra)), sha256=D._sha(t_npz), created=str(z['created']), extension=rec)
        t_js.write_text(json.dumps(meta, indent=1))
        try:
            os.link(t_js, str(out) + '.json'); os.link(t_npz, out)
        except FileExistsError:
            raise D.D4KError(f'{out}: exists (never overwritten; written by another process meanwhile)') from None
    finally:
        for t in (t_npz, t_js):
            if t.exists():
                t.unlink()
    return rec
