"""j27c (12-11, satres_1211): held-out Gaia residuals of the relaxed TEST rows (j27a/j27b: SATURATED allowed, NO bright cut) under a
FIXED camera (out/<camera tag>.json, its own e1_mode) + the full per-exposure ladder aff,scaoff,scalin.
The ladder (and Roman-only keys) are fitted ONLY on the standard domain = rows NOT SATURATED-flagged AND fainter than the adopted bright
cut (gates/bright_cut_1211.json), with the jerr_v2 error model (--errmodel) as weights; every Gaia row (in or out of the domain) gets a
5-fold held-out residual (its fold's Gaia rows left out, delta = 0), so the bright / flagged rows are pure out-of-sample tests and cannot
pull the ladder.  Pulls in DETECTOR axes with var = error model (k clamped at the end calibrated bin beyond its range) + Gaia covariance.
Flags joined from the catalogues (roman_provenance.check_catalog first): sat = image_flags & 2, jump = image_flags & 4.
usage: j27c_satres_resid.py <set> <camera tag> --errmodel gates/errmodel_<v>.json [--cell_target 2000]
Writes gates/satres_1211_rows_<set>.parquet (one row per Gaia detection); never overwrites."""
import sys, json, time, zlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep, jsolve_v3 as jsolve, roman_wfi as RW, jerr_v2 as jerr
import j09i_gates as G
sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent
SAT = RUN / 'satres_1211'
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom'}
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
NF = 5
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def flags(X):
    """image_flags of each row from its catalogue (dataset, src = label)."""
    import pyarrow.parquet as pq
    M = pd.read_parquet(SAT / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'dataset', 'src'])
    X = X.merge(M, on=['key', 'expkey'], how='left', suffixes=('', '_m'), validate='one_to_one')
    out = []
    for ds in X.dataset.unique():
        p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
        C = pq.read_table(str(p), columns=['label', 'image_flags']).to_pandas(); C['dataset'] = ds; out.append(C)
    C = pd.concat(out, ignore_index=True).rename(columns={'label': 'src'})
    X = X.merge(C, on=['dataset', 'src'], how='left', validate='many_to_one')
    if X.image_flags.isna().any():
        raise SystemExit(f'{int(X.image_flags.isna().sum())} rows without catalogue flags (no fallback)')
    f = X.image_flags.astype(np.int64)
    return ((f & 2) > 0).to_numpy(), ((f & 4) > 0).to_numpy()


def main():
    global S
    A = sys.argv; S, ctag = A[1], A[2]
    out = RUN / 'gates' / f'satres_1211_rows_{S}.parquet'
    if out.exists(): raise SystemExit(f'{out} exists')
    cam = json.load(open(RUN / 'out' / f'{ctag}.json'))
    EM = jerr.load(RUN / G.arg(A, '--errmodel'))
    cut = json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted']
    jprep.RUN = SAT                                    # rows / exposures / Gaia (input link) of the relaxed tree
    ct = int(G.arg(A, '--cell_target')) if '--cell_target' in A else 2000
    P = jprep.load([S], ['TEST'], cell_target=ct, log=log, bright_cut=None, e1_mode=cam['cfg'].get('e1_mode', 'full'))
    X = P['X']; n = len(X); g = P['D']['is_gaia']
    sat, jump = flags(X[['key', 'expkey']].copy())
    filt = P['filt']; mag = X.mag.to_numpy()
    cutv = np.array([cut[f] for f in filt])
    dom = (~sat) & (mag >= cutv)
    log(f'{S}: {n:,} rows ({int(g.sum()):,} Gaia); Gaia SATURATED {int((sat & g).sum()):,}, Gaia brighter than cut {int(((mag < cutv) & g).sum()):,}; '
        f'domain rows {int(dom.sum()):,}')
    fixed = G.camera_pred(cam, P) + P['e1fix']
    vp = jerr.var_pix(EM, X.det.to_numpy(), filt, mag, P['D']['col'], X.x_err.to_numpy(), X.y_err.to_numpy())
    cfg = dict(cam['cfg']); cfg['terms'] = ['aff', 'scaoff', 'scalin']
    des = jsolve.Design(cfg, len(P['E']), RW.N_SCA, RW.FILTERS, False); wp = des.prior()
    M = P['D']['M']; Wm = np.linalg.inv(jerr.cov_r(M, np.where(np.isfinite(vp), vp, 1.0)))
    ok = np.isfinite(vp).all(1) & np.isfinite(fixed).all(1)
    r = P['r'] - fixed
    fold = np.array([zlib.crc32(str(k).encode()) % NF for k in P['keys']])[P['kidx']]
    ho = np.full((n, 2), np.nan)
    for fo in range(NF):
        use = ok & dom & ((~g) | (fold != fo))
        sol = jsolve.solve(dict(D=P['D'], design=des), r, Wm, P['Jt'], P['kidx'], P['Pk'], wp, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=log)
        pred = jsolve.predict(des, P['D'], sol['theta'])
        te = g & (fold == fo); ho[te] = (r - pred)[te]
        log(f'fold {fo}: fitted on {int(use.sum()):,} rows; held out {int(te.sum()):,} Gaia rows')
    Ck = np.linalg.inv(P['Pk'][P['kidx'][g]])
    Cgg = np.einsum('nij,njk,nlk->nil', P['Jt'][g], Ck, P['Jt'][g])
    if P['KZ']:
        Jg = P['Jt'][g]
        for gi, off, Wf in P['gkey_fn'](P['kidx'][g]):
            JG = np.einsum('nij,njk->nik', Jg[gi], Wf); Cgg[gi] += np.einsum('nik,njk->nij', JG, JG)
    Mi = np.linalg.inv(M[g]); Cgp = np.einsum('nij,njk,nlk->nil', Mi, Cgg, Mi)
    rp = np.einsum('nij,nj->ni', Mi, np.nan_to_num(ho[g]))                      # detector px
    var = vp[g] + np.stack([Cgp[:, 0, 0], Cgp[:, 1, 1]], 1)
    O = pd.DataFrame(dict(set=S, det=X.det.to_numpy()[g], filt=filt[g], mag=mag[g], cut=cutv[g], sat=sat[g], jump=jump[g], in_domain=dom[g],
                          has_col=np.isfinite(P['D']['col'][g]), rx_mas=ho[g, 0], ry_mas=ho[g, 1], rpx=rp[:, 0], rpy=rp[:, 1],
                          px=rp[:, 0] / np.sqrt(var[:, 0]), py=rp[:, 1] / np.sqrt(var[:, 1]), finite=ok[g] & np.isfinite(ho[g]).all(1)))
    O.to_parquet(out, index=False)
    log(f'wrote {out}: {len(O):,} Gaia rows, {int(O.finite.sum()):,} finite; SATURATED {int(O.sat.sum()):,}; brighter than cut {int((O.mag < O.cut).sum()):,}')


if __name__ == '__main__':
    main()
