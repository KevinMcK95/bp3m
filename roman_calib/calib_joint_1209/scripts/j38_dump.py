"""j38 (12-13, coordinator follow-ups (1)-(4) on the A' gates; read-only): per set x role, the j37 A' solve (camera = pass-1 out/<cam>.json fixed,
per-exposure aff + lat marginalised with jsolve_v5, weights inv(M diag(V) M^T) from jerr_v5 <errmodel>) and a per-ROW residual dump for the
light-weight analyses j38b (robust xi / G4), j38c (bright-half G5, per image x SCA polynomials) and j38d (L F062 maps):
  gates/rows38_<tag>_<set>_<role>.parquet: set, role, expkey, ie, filt, det, x, y, mag, rcls, use, faint (cell-median split per filter x SCA),
  Vx, Vy [px^2], h, sig_e [px], lev, ex, ey (A' residual, detector px, key deltas removed), bx, by (residual after a per-exposure affine fitted
  on BRIGHT rows only, key deltas from A', no latent; detector px), cx, cy (camera + e1 prediction mapped to detector px: BEFORE = A' + camera).
usage: j38_dump.py <tag> <cam tag> <errmodel> --sets L,M,Qv --roles TEST,CAL [--cell_target 2000]"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep, jsolve_v5 as JS, roman_wfi as RW, jerr_v5, jw4
import j09j_gates as G9
from j37_gates_v5 import cov_r, bright_aff_resid

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
arg = lambda A, k, d=None: A[A.index(k) + 1] if k in A else d


def main():
    A = sys.argv; tag, ctag, ever = A[1], A[2], A[3]
    sets = arg(A, '--sets').split(','); roles = arg(A, '--roles').split(','); ct = int(arg(A, '--cell_target', 2000))
    cam = json.load(open(RUN / 'out' / f'{ctag}.json')); em = jerr_v5.load(RUN / 'gates' / f'errmodel_{ever}.json')
    BC = json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted']
    for S in sets:
        for role in roles:
            out = RUN / 'gates' / f'rows38_{tag}_{S}_{role}.parquet'
            if out.exists(): raise SystemExit(f'{out} exists (never overwrite)')
            P = jprep.load([S], [role], cell_target=ct, log=log, bright_cut=BC, e1_mode=cam['cfg'].get('e1_mode', 'full'))
            fixed = G9.camera_pred(cam, P) + P['e1fix']
            X = P['X']; filt = P['filt']; g = P['D']['is_gaia']; rc = jerr_v5.cls_of(g, P['D']['col'])
            V = jerr_v5.var_pix(em, X.det.to_numpy(), filt, X.set.to_numpy(), rc, X.mag.to_numpy(), jw4.m_read1(X), X.x_err.to_numpy(), X.y_err.to_numpy())
            h = jerr_v5.h_lat(em, filt, X.mag.to_numpy())
            E = P['E']; ls = np.array([jerr_v5.lat_sigma(em, s_, f_) for s_, f_ in zip(E.set, E.filt)])
            D = dict(P['D'], hlat=h); M = D['M']; W = np.linalg.inv(cov_r(M, V)); r = P['r'] - fixed
            use = np.isfinite(V).all(1) & np.isfinite(r).all(1)
            cfg = dict(cam['cfg']); cfg['terms'] = ['aff', 'lat']; cfg['lat_sigma_px'] = ls.tolist()
            des = JS.Design(cfg, len(E), RW.N_SCA, RW.FILTERS, False)
            sol = JS.solve(dict(D=D, design=des), r, W, P['Jt'], P['kidx'], P['Pk'], des.prior(), use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=log)
            e = r - JS.predict(des, D, sol['theta']) - sol['dl']
            Mi = np.linalg.inv(M); det = X.det.to_numpy(); mag = X.mag.to_numpy()
            faint = mag > pd.Series(mag).groupby([filt, det]).transform('median').to_numpy()
            rb = bright_aff_resid(P, D, M, W, r, sol['dl'], ~faint, use, cam['cfg'])
            ep = np.einsum('nij,nj->ni', Mi, e); bp = np.einsum('nij,nj->ni', Mi, rb); cp = np.einsum('nij,nj->ni', Mi, fixed)
            T = pd.DataFrame(dict(set=S, role=role, expkey=X.expkey.to_numpy(), ie=D['ie'], filt=filt, det=det, x=X.x.to_numpy(float), y=X.y.to_numpy(float),
                                  mag=mag, rcls=rc, use=use, faint=faint, Vx=V[:, 0], Vy=V[:, 1], h=h, sig_e=ls[D['ie']], lev=np.asarray(sol['lev'], float),
                                  ex=ep[:, 0], ey=ep[:, 1], bx=bp[:, 0], by=bp[:, 1], cx=cp[:, 0], cy=cp[:, 1]))
            T.to_parquet(out, index=False); log(f'{S} {role}: {len(T):,} rows, {len(E)} exposures -> {out.name}')
            del P, X, D, M, W, r, sol, T


if __name__ == '__main__':
    main()
