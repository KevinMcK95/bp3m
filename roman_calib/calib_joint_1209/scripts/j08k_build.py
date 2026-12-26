"""j08k (12-12, v3_1211d pass 3): j08j with weights from a jerr_v4 error model (roman_wfi_errmodel/6, rows classed gaia/self x col/nocol, bright term in m_read1; option B: kernel only at zero lag).  j08i (12-11): j08h with jerr_v3 (k(m) continuous in m at the star's own magnitude, clamped; models must carry k_interp).  j08h (12-11, error-model refit recipe): j08g + weights from a jerr error model (--errmodel, schema roman_wfi_errmodel/4) or a fixed
floor (--floor_px, e.g. 0.001 for pass 1); iterate to convergence (--conv_mas, rms change of the prediction) with a robust per-cell chi2 clip; the rows
parquet adds x_err, y_err, M (m00..m11) and the leverage-corrected residual in detector pixels (rpx, rpy) for jerr.fit_cells.  j08g (12-11): j08f + jprep_v4 --e1_mode (sixp = BAM 0009 rows keep only the per-SCA 6p part of e1ref; recorded as cfg.e1_mode).  j08f (12-11): j08e + jprep_v3 bright-end safety cut (--bright_cut gates/bright_cut_1211.json, key adopted).  j08e (12-10): j08d with jprep_v2 (set Qv).  j08d (12-10): j08c + jsolve_v3 blocks coll / colg (linear colour and colour x (u, v) per SCA x filter x axis; fitted on all rows;
C0 = CAL median colour, clipped to the CAL 2-98% range; rows without colour kept with term 0) and --mag_pin_filters (mag(u,v) dropped
for those filters).  Rows parquet also carries the colour.  j08c text:
j08c (calib_joint_1209, 12-10 user rule: FIXED floor, the HST way): as j08b, but the camera fit uses W = inv(Cd + F) with
F = M (f^2 I) M^T, ONE fixed floor f = --floor_px (default 0.01 px, all filters and magnitudes; M = mas per px at the row) and the
catalogue covariances Cd; floors are NEVER re-measured from the fit residuals.  The error model (a(m), floor, corr) is fitted afterwards
for reporting / gates only (j09c) and never feeds back.  Earlier text (j08b):
 JOINT Roman WFI camera fit on CAL images (Gaia DR4 d4k09 keys + Roman-only keys in ONE likelihood).
usage: j08_build.py <tag> --sets L,P[,Q,M] --terms aff,cam,fdel,ph,mag,e1 [--cam_nint 4] [--fdeg 2] [--nh 2]
                    [--self_frac Q=0.3,M=0.5] [--gaia_frac Q=0.5] [--iters 4] [--sca 1,2,3 (test subset)] [--max_exp N (test subset)]
Iterations: W = inv(Cd + floor^2 I) with floors per (filter, 1-mag bin of the Roman mag); after each solve the floors are re-measured
from the leverage-corrected residuals of the used rows (Euclid calib4 rule) and rows with chi2 > 28.7 (5 sigma, 2 dof) are clipped.
Writes out/<tag>.json (blocks, theta, config, floors, metrics), out/<tag>_cov.npy, out/<tag>_rows.parquet; never overwrites."""
import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep, jsolve_v3 as jsolve, roman_wfi as RW, jerr_v3 as jerr, jerr_v4, jw4

RUN = Path(__file__).resolve().parent.parent
CLIP2 = 28.7
T0 = time.time()
def log(*a): print(time.strftime('%m-%d %H:%M:%S'), f'+{time.time() - T0:6.0f}s', *a, flush=True)


def arg(A, k, d=None):
    return A[A.index(k) + 1] if k in A else d


def kv(s):
    return {a.split('=')[0]: float(a.split('=')[1]) for a in s.split(',')} if s else None


def floor_groups(filt, mag):
    mb = np.clip(np.floor(mag), 14, 24).astype(int)
    return np.array([f'{f}|m{m}' for f, m in zip(filt, mb)])


def iterate(P, des, wprior, use0, iters, floor_px=0.01, log=log, fixed=None, W0=None, wrule=None, conv_mas=0.005, robust_clip=True):
    """j08h: weights W0 (from an error model) or FIXED floor W = inv(Cd + M f^2 M^T); iterate the solve until the model prediction changes
    by < conv_mas (rms over the used rows, r-space mas) between iterations and the clip set is unchanged (or iters is reached).  Clip: chi2 normalised per (SCA, filter, 1-mag bin)
    by its median / 1.386 (robust; the 2-dof chi2 median), rows with normalised chi2 > 28.7 clipped (robust_clip), else raw chi2 > 28.7."""
    n = len(P['r']); r = P['r'] - (fixed if fixed is not None else 0.0)
    g = P['D']['is_gaia']; Dfit = dict(P['D'], mag_on=~g); goff = np.zeros((n, 2))
    M = P['D']['M']
    W = W0 if W0 is not None else np.linalg.inv(P['Cd'] + floor_px ** 2 * np.einsum('nij,nkj->nik', M, M)); use = use0.copy()
    cell = (P['D']['sca'] * 100 + P['D']['fi']) * 100 + np.clip(np.floor(P['D']['mag']), 10, 30).astype(int)
    prev = None; hist = []
    for it in range(iters):
        sol = jsolve.solve(dict(D=Dfit, design=des), r - goff, W, P['Jt'], P['kidx'], P['Pk'], wprior, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=log)
        pred = jsolve.predict(des, P['D'], sol['theta'])
        if 'mag' in des.off or 'magb' in des.off:
            goff = np.where(g[:, None], pred - jsolve.predict(des, Dfit, sol['theta']), 0.0)
        e = r - pred - sol['dl']; chi = np.einsum('ni,nij,nj->n', e, W, e)
        ok = np.isfinite(chi)
        if robust_clip:
            s_ = ok & use; med = pd.Series(chi[s_]).groupby(cell[s_]).median()
            nc = chi / (pd.Series(cell).map(med).fillna(np.nanmedian(chi[s_])).to_numpy() / 1.3863)
        else:
            nc = chi
        dth = float(np.sqrt(np.mean(np.sum((pred[use] - prev[use]) ** 2, 1) / 2))) if prev is not None else np.inf; prev = pred.copy()
        hist.append(dict(it=it, used=int(use.sum()), chi2_dof=float(np.nanmean(chi[use]) / 2), rms_dpred_mas=dth))
        log(f'iter {it}: used {int(use.sum()):,}, clipped {1 - use[use0].mean():.4f}, chi2/dof {np.nanmean(chi[use]) / 2:.3f} ({wrule}), '
            f'rms dpred {dth:.2e} mas, Gaia mag-term offset rms {np.sqrt(np.mean(goff[g] ** 2)) if g.any() else 0:.3f} mas')
        use_new = use0 & ok & (nc < CLIP2)
        if dth < conv_mas and np.array_equal(use_new, use):
            log(f'converged at iter {it}'); break
        use = use_new
    return sol, e, W, use, chi, dict(weights=wrule, conv_mas=conv_mas, robust_clip=robust_clip, history=hist), pred


def main():
    A = sys.argv; tag = A[1]
    out = RUN / 'out' / f'{tag}.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    out.parent.mkdir(exist_ok=True)
    sets = arg(A, '--sets').split(','); terms = arg(A, '--terms', 'aff,cam,fdel,ph,mag,e1').split(',')
    cfg = dict(terms=terms, cam_nint=int(arg(A, '--cam_nint', 4)), fdeg=int(arg(A, '--fdeg', 2)), nh=int(arg(A, '--nh', 2)),
               ref_filt=RW.REF_FILT, filters=RW.FILTERS, colour=RW.COLOUR, mag_knots=[float(x) for x in arg(A, '--mag_knots', '15,17,19,21,23').split(',')], m0=float(arg(A, '--m0', 19.0)),
               magb_knots=[float(x) for x in arg(A, '--magb_knots', '20,18').split(',')])
    BC = json.load(open(arg(A, '--bright_cut')))['adopted'] if '--bright_cut' in A else None
    P = jprep.load(sets, ['CAL'], cell_target=(int(arg(A, '--cell_target')) if '--cell_target' in A else None), log=log, bright_cut=BC, e1_mode=arg(A, '--e1_mode', 'full'))
    cfg['e1_mode'] = P['e1_mode']
    if BC: cfg['bright_cut'] = dict(BC, rule='rows with Roman mag < cut dropped (fit and gates); cut = 50%-SATURATED onset + 0.3 mag; gates/bright_cut_1211.json')
    use0 = np.ones(len(P['r']), bool)
    if '--e1_sigma' in A:
        cfg.setdefault('prior_sigma', {})['e1'] = float(arg(A, '--e1_sigma'))
    if '--magb_sigma' in A:
        cfg.setdefault('prior_sigma', {})['magb'] = float(arg(A, '--magb_sigma'))
    cc = P['D']['col'][np.isfinite(P['D']['col'])]
    if 'col' in terms:
        if len(cc) < 1000:
            raise SystemExit(f'colour term requested but only {len(cc)} rows have {RW.COLOUR["name"]}')
        cfg['col_knots'] = np.unique(np.round(np.quantile(cc, [0.02, 0.25, 0.5, 0.75, 0.98]), 3)).tolist(); cfg['c0'] = float(np.round(np.median(cc), 3))
    if 'coll' in terms or 'colg' in terms:
        if len(cc) < 1000:
            raise SystemExit(f'colour term requested but only {len(cc)} rows have {RW.COLOUR["name"]}')
        cfg['c0'] = float(np.round(np.median(cc), 3)); cfg['col_lo'], cfg['col_hi'] = [float(np.round(q, 3)) for q in np.quantile(cc, [0.02, 0.98])]
        for b, k in (('coll', '--coll_sigma'), ('colg', '--colg_sigma')):
            if b in terms: cfg.setdefault('prior_sigma', {})[b] = float(arg(A, k, 0.03))
        cfg['colour_rule'] = ('rows without a colour carry 0 and are kept; colour = per-key mean F087 - mean F146 over the loaded (CAL) rows; '
                              'coll/colg fitted on ALL rows incl. Gaia; coll zero-sum over SCAs per filter x axis')
        log(f'colour: {len(cc):,} of {len(P["D"]["col"]):,} rows have a colour; c0 {cfg["c0"]}, clip [{cfg["col_lo"]}, {cfg["col_hi"]}]')
    if '--mag_pin_filters' in A:
        cfg['mag_pin_filters'] = arg(A, '--mag_pin_filters').split(',')
    if '--sca' in A:
        use0 &= np.isin(P['D']['sca'] + 1, [int(x) for x in arg(A, '--sca').split(',')])
    if '--max_exp' in A:
        use0 &= P['D']['ie'] < int(arg(A, '--max_exp'))
    # a key needs >= 2 used rows (Roman-only) to carry information
    cnt = np.bincount(P['kidx'], weights=use0, minlength=len(P['keys']))
    use0 &= (cnt[P['kidx']] >= 2) | P['D']['is_gaia']
    has_e1 = bool(P['D']['is_e1'][use0].any())
    if 'e1' in terms and not has_e1:
        cfg['terms'] = [t for t in terms if t != 'e1']
    des = jsolve.Design(cfg, len(P['E']), RW.N_SCA, RW.FILTERS, has_e1 and 'e1' in cfg['terms'])
    wprior = np.diag(des.prior()) + (0 if '--no_gauge' in A else jsolve.gauge_prior(des, RW.gauge_grid()))   # gauge: camera blocks carry no focal-plane-wide 6p
    log(f'{tag}: P = {des.P} ({[(b, n) for b, _, n in des.blocks]}), KZ {P["KZ"]}, rows used {int(use0.sum()):,}')
    X = P['X']; M = P['D']['M']; sx, sy = X.x_err.to_numpy(), X.y_err.to_numpy()
    if '--errmodel' in A:                                      # j08h: weights from the k^2 raw + floor error model (jerr, detector px)
        em = jerr_v4.load(arg(A, '--errmodel'))                    # j08k: jerr_v4 (/6), option B weights = diag(total V)
        vp = jw4.var_rows(em, X, P['filt'], P['D']['col'], P['D']['is_gaia'])
        W0 = np.linalg.inv(jerr.cov_r(M, vp)); fl = None
        wrule = f'errmodel {arg(A, "--errmodel")} ({em["version"]}): V = k(m)^2 C + f^2 + b^2 g(m_read1) px^2, kernel at zero lag only (option B)'
        cfg['errmodel'] = dict(path=arg(A, '--errmodel'), version=em['version'], sha256=__import__('hashlib').sha256(open(arg(A, '--errmodel'), 'rb').read()).hexdigest())
    else:
        W0 = None; fl = float(arg(A, '--floor_px', 0.01)); wrule = f'fixed floor {fl} px'
    sol, e, W, use, chi, floors, pred = iterate(P, des, wprior, use0, int(arg(A, '--iters', 4)), floor_px=fl if fl is not None else 0.01,
                                                fixed=P['e1fix'], W0=W0, wrule=wrule, conv_mas=float(arg(A, '--conv_mas', 0.005)))
    X = P['X']; g = P['D']['is_gaia']
    rp = np.linalg.solve(M, (e / np.sqrt(np.clip(1 - sol['lev'] / 2, 0.05, 1))[:, None])[:, :, None])[:, :, 0]   # leverage-corrected residual, detector px
    rs = lambda a: float(1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a)))) if len(a) else np.nan
    lev = sol['lev']; ec = e / np.sqrt(np.clip(1 - lev / 2, 0.05, 1))[:, None]
    pull = np.einsum('ni,nij->nj', ec, np.linalg.cholesky(W))         # whitened (approx; per-axis with floors)
    met = {}
    for f in RW.FILTERS:
        for cls, m in (('gaia', g), ('self', ~g)):
            s = use & m & (P['filt'] == f)
            if s.sum() > 10:
                met[f'{cls}_{f}'] = dict(n=int(s.sum()), rsd_mas=[rs(ec[s, 0]), rs(ec[s, 1])], pull_mu=[float(np.mean(pull[s, 0])), float(np.mean(pull[s, 1]))],
                                         pull_sd=[float(np.std(pull[s, 0])), float(np.std(pull[s, 1]))])
    json.dump(dict(tag=tag, cfg=cfg, sets=sets, blocks=[list(b) for b in des.blocks], P=des.P, KZ=P['KZ'], theta=sol['theta'].tolist(),
                   z=sol['z'].tolist(), floors=floors, metrics=met, n_rows=int(len(e)), n_used=int(use.sum()),
                   exposures=P['E'].expkey.tolist(), filters=RW.FILTERS, n_sca=RW.N_SCA, baseline=RW.baseline_record(),
                   provenance_pin=RW.PROVENANCE_PIN, e1_reference=dict(name=RW.E1REF, file=f'e1ref/{RW.E1REF}.npz', mode=P['e1_mode'], rule=('e1 total = roman_wfi.e1ref_sixp_dpix (per-SCA 6p part of the reference-file BAM 0009 - BAM 0012 difference, fixed) + e1 block (fitted residual, prior 0.1 px, gauge-fixed)' if P['e1_mode'] == 'sixp' else 'e1 total = roman_wfi.e1ref_dpix (reference-file BAM 0009 - BAM 0012, fixed) + e1 block (fitted residual, prior 0.1 px, gauge-fixed)')), sampling=P['sampling'], extract_thinning=dict(extract_FRAC={'L': 1.0, 'M': 0.25, 'Q': 0.07, 'P': 1.0}, match_THIN={'Q': 0.10}, rule='deterministic 2" sky-cell hashes, magnitude-independent, identical for CAL and TEST, Gaia-near (extract) and Gaia-calibrator (match) rows always kept; no image is dropped'), gaia_model='d4k 0.9.0-provisional (release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none)',
                   argv=A, seconds=time.time() - T0), open(out, 'w'), indent=1)
    np.save(RUN / 'out' / f'{tag}_cov.npy', sol['cov'])
    pd.DataFrame(dict(key=X.key.to_numpy(), expkey=X.expkey.to_numpy(), set=X.set.to_numpy(), det=X.det.to_numpy(), filt=P['filt'],
                      x=X.x.to_numpy(), y=X.y.to_numpy(), mag=X.mag.to_numpy(), col=P['D']['col'], snr=X.snr.to_numpy(), phx=X.phx.to_numpy(), phy=X.phy.to_numpy(),
                      fx=X.fx.to_numpy(), fy=X.fy.to_numpy(), is_gaia=g, used=use, ex=e[:, 0], ey=e[:, 1], lev=lev, chi2=chi,
                      cd_xx=P['Cd'][:, 0, 0], cd_yy=P['Cd'][:, 1, 1], cd_xy=P['Cd'][:, 0, 1], w_xx=W[:, 0, 0], w_yy=W[:, 1, 1], w_xy=W[:, 0, 1],
                      pred_x=pred[:, 0], pred_y=pred[:, 1], x_err=sx, y_err=sy, m00=M[:, 0, 0], m01=M[:, 0, 1], m10=M[:, 1, 0], m11=M[:, 1, 1],
                      rpx=rp[:, 0], rpy=rp[:, 1])).to_parquet(RUN / 'out' / f'{tag}_rows.parquet', index=False)
    log(f'{tag}: DONE; metrics {json.dumps({k: (v["rsd_mas"], v["pull_sd"]) for k, v in met.items()})[:1500]}')


if __name__ == '__main__':
    main()
