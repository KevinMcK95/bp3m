"""j06 (calib_joint_1209): Gaia DR4 (d4k09 table) cross-match IN PROJECTION and Roman-only star keys, per set.

Frames (all mas):
  * baseline focal plane (fx, fy) [arcsec] = gnomonic of the FIXED per-SCA detector -> v2v3 (j05) about the WFI V-frame centre V0;
  * exposure tangent T_e = sky image of V0 under the exposure attitude: rotation (Kabsch) of the 18 SCA-centre V-sphere vectors onto their
    pipeline-WCS sky vectors; (fx, fy) -> gnomonic about T_e is then a rotation + scale (affine) up to the camera corrections.
Gaia: every d4k09-table row (d4k, 2p, excluded_* and 2p_flagged; excluded rows only for matching, never calibrators) propagated with
  bp3m.gaia_d4k.propagate (full 5D, DR4 own epoch 2017.5, observer = the exposure's barycentric position, t = mid-exposure TCB) and
  projected on T_e.  Roman: pipeline WCS sky (pass 1 only) and (fx, fy).
Match per EXPOSURE (all its SCAs together): pass 1 = pipeline sky vs Gaia within 150 mas, nearest claimant, on clean pairs (Gaia cal,
  Roman S/N > 20, nn_distance > 0.44 arcsec (4 px; the catalogue column is in arcsec), loose Roman-minus-G gate |dm - med| < max(5 MAD, 1.5) mag used ONLY to reject mismatches) -> 6p affine
  (fx, fy) -> T_e (3 clipped iterations; >= 12 pairs else the exposure fails) -> pass 2: all detections through the affine, within
  R2 = 80 mas, unique both ways.
Roman-only keys: per GROUP = (set, role, epoch window [, P field]) the detections NOT matched to a Gaia calibrator are associated
  across exposures through their aligned sky positions (greedy running master catalogue, exposures in time order, nearest unique
  within 60 mas); a key is kept if it has >= 3 detections, no other master within 0.4", and each exposure contributes at most one
  detection.  CAL and TEST detections never share a key.
Writes match/<set>_rows.parquet (one row per detection that is Gaia-matched or in a kept key), match/<set>_exp.parquet (per exposure
  T_e, affine, counts); never overwrites."""
import os, sys, json, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, '/bootes_raid6/users/kmckinnon/claude/bp3m')          # read-only import of bp3m (gaia_d4k.propagate)
sys.path.insert(0, str(Path(__file__).resolve().parent))
RUN = Path(__file__).resolve().parent.parent
MAS = 3.6e6
R1, R2, RK, RISO = 150.0, 80.0, 60.0, 400.0
FIELD = {'L': 'roman_M13', 'M': 'roman_LMC_QM', 'Q': 'roman_LMC_QM'}
G = None; SC = None


def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def radec(u):
    return np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360, np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))


def gnom(ra, dec, ra0, dec0):
    ra, dec, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    return (np.degrees(np.cos(dec) * np.sin(ra - a0) / c) * MAS,
            np.degrees((np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / c) * MAS)


def ungnom(x, y, ra0, dec0):
    x, y = np.radians(x / MAS), np.radians(y / MAS); a0, d0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def sca_centres():
    """V-sphere direction of each SCA centre under the baseline, and V0 (j05 definitions)."""
    import j05_extract as J
    V0 = J.vframe_centre(); out = {}
    for d in range(1, 19):
        t, _ = J.baseline(d); a, b = t(J.CEN, J.CEN); out[d] = (float(a), float(b))
    return V0, out


def vunit(v2, v3):              # V sphere: (lon, lat) = (V2, V3) in arcsec
    return unit(np.asarray(v2) / 3600.0, np.asarray(v3) / 3600.0)


def kabsch(A, B):
    """rotation R with R a_i ~ b_i (unit vectors)."""
    H = A.T @ B; U, S, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def affine_fit(P, T, w):
    X = np.c_[np.ones(len(P)), P]; N = X.T @ (X * w[:, None])
    return np.linalg.solve(N, (X * w[:, None]).T @ T)            # (3, 2): T = X @ A


def load_gaia(field):
    p = RUN / 'gaia' / field / 'gaia_d4k09.parquet'
    if not p.exists():
        raise SystemExit(f'{p} missing (j07 first; no fallback)')
    need = ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'parallax', 'ref_epoch', 'd4k_status', 'cal', 'sol', 'gmag']
    import pyarrow.parquet as pq
    have = pq.read_schema(p).names
    cov = [c for c in have if c.endswith('_error') and c.split('_error')[0] in ('ra', 'dec', 'parallax', 'pmra', 'pmdec')] + \
          [c for c in have if c.endswith('_corr') and all(t in ('ra', 'dec', 'parallax', 'pmra', 'pmdec') for t in c[:-5].split('_'))]
    T = pd.read_parquet(p, columns=[c for c in need if c in have] + cov)          # only what matching + propagate use (memory)
    miss = [c for c in need if c not in T]
    if miss:
        raise SystemExit(f'{p}: columns {miss} missing')
    if (np.abs(T.ref_epoch - 2017.5) > 1e-9).any():
        raise SystemExit('DR4 table not at its own epoch 2017.5')
    return T.reset_index(drop=True)


THIN = {'Q': 0.10}                                   # applied after matching; Gaia calibrator rows always kept


def fxy_match(X, h0):
    """focal-plane positions used for MATCHING: baseline (fx, fy) plus, for BAM-0009 (M13 E1) detections, the known reference-file
    e1 pattern (roman_wfi.e1ref_dpix, j13) mapped by the baseline Jacobian.  The stored fx, fy columns stay the plain baseline (the solver
    applies the same e1ref as a fixed offset)."""
    import roman_wfi as RW
    FX, FY = X.fx.to_numpy().copy(), X.fy.to_numpy().copy()
    if RW.BAM_DELTA.get(h0.bam) == 'e1':
        d, x, y = X.det.to_numpy(), X.x.to_numpy(), X.y.to_numpy()
        dF = np.einsum('nij,nj->ni', RW.jpix_rows(d, x, y), RW.e1ref_dpix(d, x, y))      # arcsec
        FX += dF[:, 0]; FY += dF[:, 1]
    return FX, FY


def match_exposure(args):
    s, key, H = args
    from bp3m import gaia_d4k as D4
    try:
        ds = H.dataset.tolist(); dets = H.det.to_numpy()
        # exposure tangent from the SCA centres
        A = vunit(*np.array([SC[1][d] for d in dets]).T); B = unit(H.tan_ra.to_numpy(), H.tan_dec.to_numpy())
        R = kabsch(A, B); ta, td = radec((R @ vunit(*SC[0]).T).T)
        ta, td = float(ta[0]), float(td[0])
        rows = []
        for i, d in enumerate(ds):
            X = pd.read_parquet(RUN / 'extract' / s / f'{d}.parquet'); X['dataset'] = d; X['det'] = int(dets[i]); X['row'] = np.arange(len(X))
            rows.append(X)
        X = pd.concat(rows, ignore_index=True)
        h0 = H.iloc[0]
        obs = np.array([h0.obs_x_au, h0.obs_y_au, h0.obs_z_au])
        cd = np.cos(np.radians(td)); r = 0.75
        sel = (np.abs(G.dec.to_numpy() - td) < r) & (np.abs(((G.ra.to_numpy() - ta + 180) % 360 - 180) * cd) < r)
        g = G[sel].reset_index(drop=True)
        gra, gde, _ = D4.propagate(g, float(h0.t_tcb_jyear), obs)
        gx, gy = gnom(gra, gde, ta, td)
        xp, yp = gnom(X.ra_p.to_numpy(), X.dec_p.to_numpy(), ta, td)
        # pass 1
        dd, j = cKDTree(np.c_[gx, gy]).query(np.c_[xp, yp], distance_upper_bound=R1)
        m = np.isfinite(dd); P = pd.DataFrame(dict(i=np.where(m)[0], j=j[m], d=dd[m])).sort_values('d').drop_duplicates('j')
        cl = g.cal.to_numpy(bool)[P.j] & (X.snr.to_numpy()[P.i] > 20) & (X.nn.to_numpy()[P.i] > 0.44) & np.isfinite(g.gmag.to_numpy()[P.j])
        P = P[cl]
        dm = X.mag.to_numpy()[P.i] - g.gmag.to_numpy()[P.j]
        med = np.median(dm) if len(dm) else 0; mad = 1.4826 * np.median(np.abs(dm - med)) if len(dm) else 0
        P = P[np.abs(dm - med) < max(5 * mad, 1.5)]
        if len(P) < 12:
            return None, None, f'{key}: too few pass-1 pairs ({len(P)})'
        FX, FY = fxy_match(X, h0); Pf = np.c_[FX[P.i], FY[P.i]]; Tg = np.c_[gx[P.j], gy[P.j]]; w = np.ones(len(P))
        for _ in range(4):
            Af = affine_fit(Pf, Tg, w); res = Tg - np.c_[np.ones(len(P)), Pf] @ Af; rr = np.hypot(*res.T)
            s_ = 1.4826 * np.median(rr) / 1.1774 + 0.5; w = (rr < max(4 * s_ * 1.1774, 15.0)).astype(float) + 1e-9
        rms1 = float(np.sqrt(np.mean(rr[w > 0.5] ** 2)))
        ax_, ay_ = (np.c_[np.ones(len(X)), FX, FY] @ Af).T
        # pass 1b (matching only): per-SCA 6p refinement of the residuals (absorbs e.g. the BAM-0009 / own-distortion SCA offsets of
        # M13 epoch 1 relative to the fixed baseline); A0_e for the solver stays the exposure-wide affine Af
        detP = X.det.to_numpy()[P.i]; nref = 0
        for d_ in np.unique(detP):
            k_ = (detP == d_) & (w > 0.5)
            if k_.sum() >= 12:
                Rd = affine_fit(Pf[k_], res[k_], np.ones(k_.sum())); m_ = X.det.to_numpy() == d_
                corr = np.c_[np.ones(m_.sum()), FX[m_], FY[m_]] @ Rd
                ax_[m_] += corr[:, 0]; ay_[m_] += corr[:, 1]; nref += 1
        rr1b = np.hypot(*(Tg - np.c_[ax_[P.i], ay_[P.i]]).T)[w > 0.5]; rms1b = float(np.sqrt(np.mean(rr1b ** 2)))
        # pass 2: unique both ways
        dd, j = cKDTree(np.c_[gx, gy]).query(np.c_[ax_, ay_], distance_upper_bound=R2)
        m = np.isfinite(dd); P2 = pd.DataFrame(dict(i=np.where(m)[0], j=j[m], d=dd[m]))
        P2 = P2[~P2.j.duplicated(keep=False)]
        X['xa'], X['ya'] = ax_, ay_
        X['source_id'] = np.int64(-1); X['g_status'] = ''; X['g_cal'] = False; X['g_d'] = np.nan
        X.loc[P2.i.to_numpy(), 'source_id'] = g.source_id.to_numpy(np.int64)[P2.j]
        X.loc[P2.i.to_numpy(), 'g_status'] = g.d4k_status.astype(str).to_numpy()[P2.j]
        X.loc[P2.i.to_numpy(), 'g_cal'] = g.cal.to_numpy(bool)[P2.j]
        X.loc[P2.i.to_numpy(), 'g_d'] = P2.d.to_numpy()
        ra_a, de_a = ungnom(ax_, ay_, ta, td); X['ra_a'], X['dec_a'] = ra_a, de_a
        X['expkey'] = key
        if THIN.get(s, 1.0) < 1:                       # second consistent 2" sky-cell thinning of non-calibrator rows (memory; Q only)
            cx = np.floor(ra_a * np.cos(np.radians(de_a)) * 1800).astype(np.int64); cy = np.floor(de_a * 1800).astype(np.int64)
            h = (cx * 83492791 ^ cy * 2654435761) % 1000003
            X = X[X.g_cal.to_numpy(bool) | (h < THIN[s] * 1000003)].reset_index(drop=True)
        E = dict(set=s, expkey=key, tan_ra=ta, tan_dec=td, aff=Af.tolist(), n_pass1=int((w > 0.5).sum()), rms_pass1_mas=rms1,
                 n_sca_refined=nref, rms_pass1b_mas=rms1b, n_pass2=int(len(P2)), n_pass2_cal=int(X.g_cal.sum()), n_det=len(X), mjd_mid=float(h0.mjd_mid), t_tcb_jyear=float(h0.t_tcb_jyear),
                 obs_x_au=obs[0], obs_y_au=obs[1], obs_z_au=obs[2], filt=h0.filt, role=h0.role, visit_id=h0.visit_id, exposure=int(h0.exposure),
                 pfield=h0.pfield, bam=h0.bam)
        return X, E, f'{key}: pass1 {E["n_pass1"]} rms {rms1:.1f} mas (per-SCA {rms1b:.1f}), pass2 {E["n_pass2"]} ({E["n_pass2_cal"]} cal)'
    except BaseException as ex:
        return None, None, f'ERROR {key}: {ex!r} {traceback.format_exc()[-600:]}'


def group_of(s, h):
    if s == 'M':
        return f'M_{h.role}_b{1 if h.mjd_mid < 61370.5 else 2}'
    if s == 'L':
        return f'L_{h.role}_E{1 if h.mjd_mid < 61330 else 2}'
    if s == 'P':
        return f'P_{h.role}_{h.pfield.split("_")[0]}'
    return f'Q_{h.role}'


def associate(X, E):
    """Roman-only keys inside one group (exposures in time order)."""
    E = E.sort_values('mjd_mid'); c_ra, c_de = float(np.median(X.ra_a)), float(np.median(X.dec_a))
    sx, sy = gnom(X.ra_a.to_numpy(), X.dec_a.to_numpy(), c_ra, c_de)
    X = X.assign(sx=sx, sy=sy)
    mx = np.zeros(0); my = np.zeros(0); mn = np.zeros(0, int); kid = np.full(len(X), -1, np.int64)
    idx_by_exp = X.groupby('expkey').indices
    for ek in E.expkey:
        ii = idx_by_exp.get(ek)
        if ii is None:
            continue
        ii = ii[~X.g_cal.to_numpy()[ii]]
        if len(mx):
            dd, j = cKDTree(np.c_[mx, my]).query(np.c_[sx[ii], sy[ii]], distance_upper_bound=RK)
            ok = np.isfinite(dd); Pm = pd.DataFrame(dict(i=ii[ok], j=j[ok], d=dd[ok])).sort_values('d').drop_duplicates('j').drop_duplicates('i')
            kid[Pm.i.to_numpy()] = Pm.j.to_numpy()
            jj = Pm.j.to_numpy(); n_ = mn[jj]
            mx[jj] = (mx[jj] * n_ + sx[Pm.i]) / (n_ + 1); my[jj] = (my[jj] * n_ + sy[Pm.i]) / (n_ + 1); mn[jj] += 1
            new = np.setdiff1d(ii, Pm.i.to_numpy())
        else:
            new = ii
        kid[new] = len(mx) + np.arange(len(new))
        mx = np.r_[mx, sx[new]]; my = np.r_[my, sy[new]]; mn = np.r_[mn, np.ones(len(new), int)]
    # isolation and multiplicity
    if len(mx) > 1:
        dd, _ = cKDTree(np.c_[mx, my]).query(np.c_[mx, my], k=2); iso = dd[:, 1] > RISO
    else:
        iso = np.ones(len(mx), bool)
    good = iso & (mn >= 3)
    keep = (kid >= 0) & good[np.maximum(kid, 0)]
    return kid, keep, dict(n_master=int(len(mx)), n_keys=int(good.sum()), n_iso=int(iso.sum()), n_rows=int(keep.sum()))


def main():
    global G, SC
    s = sys.argv[1]; nproc = int(os.environ.get('NPROC', 6))
    out = RUN / 'match' / f'{s}_rows.parquet'; oe = RUN / 'match' / f'{s}_exp.parquet'
    if out.exists() or oe.exists():
        raise SystemExit(f'{out} exists')
    out.parent.mkdir(exist_ok=True)
    SC = sca_centres()
    H = pd.read_parquet(RUN / 'extract' / f'{s}_hdr.parquet')
    H['expkey'] = s + '_' + H.visit_id.astype(str) + '_' + H.exposure.astype(int).map('{:04d}'.format)
    import multiprocessing as mp
    Xs, Es = [], []
    fields = [(FIELD[s], H)] if s != 'P' else [(f'roman_{pf.split("_")[0]}', g) for pf, g in H.groupby('pfield')]
    for f, Hf in fields:
        G = load_gaia(f)
        jobs = [(s, k, g.reset_index(drop=True)) for k, g in Hf.groupby('expkey')]
        print(f'{time.strftime("%F %T")} {s} {f}: {len(jobs)} exposures, Gaia {len(G):,} rows', flush=True)
        with mp.get_context('fork').Pool(nproc) as pool:
            for k, (X, E, msg) in enumerate(pool.imap_unordered(match_exposure, jobs), 1):
                print(f'{time.strftime("%F %T")} [{k}/{len(jobs)}] {msg}', flush=True)
                if msg.startswith('ERROR'):
                    raise SystemExit(msg)
                if X is not None:
                    Xs.append(X); Es.append(E)
    E = pd.DataFrame(Es)
    X = pd.concat(Xs, ignore_index=True); del Xs
    X['group'] = ''
    hk = H.drop_duplicates('expkey').set_index('expkey')
    X['group'] = X.expkey.map({k: group_of(s, h) for k, h in hk.iterrows()})
    E['group'] = E.expkey.map({k: group_of(s, h) for k, h in hk.iterrows()})
    X['key'] = ''
    stats = {}
    for gname, ii in X.groupby('group').indices.items():
        kid, keep, st = associate(X.iloc[ii], E[E.group == gname])
        X.loc[X.index[ii][keep], 'key'] = [f's{gname}:{k}' for k in kid[keep]]
        stats[gname] = st
        print(f'{time.strftime("%F %T")} group {gname}: {st}', flush=True)
    gk = X.g_cal.to_numpy(bool)
    X.loc[gk, 'key'] = 'g' + X.source_id[gk].astype(str)
    X = X[X.key != ''].reset_index(drop=True)
    X.to_parquet(out, index=False); E.to_parquet(oe, index=False)
    json.dump(dict(groups=stats, n_rows=len(X), n_gaia_rows=int(X.key.str.startswith('g').sum()), n_self_rows=int(X.key.str.startswith('s').sum()),
                   n_exposures=len(E), n_failed=int(H.expkey.nunique() - len(E))), open(RUN / 'match' / f'{s}_summary.json', 'w'), indent=1)
    print(f'{time.strftime("%F %T")} {s}: DONE {len(X):,} rows; exposures {len(E)} of {H.expkey.nunique()}', flush=True)


if __name__ == '__main__':
    main()
