"""j14 (calib_joint_1209, 12-10): diagnostics of the NEW camera's bright-end (mag 16-20) TEST deficit vs v0_1208g_cap. NO new camera fits:
every variant re-uses a FIXED camera (test5_L CAL theta and/or the old JSON) and only the per-exposure ladder is fitted on TEST rows, exactly
as in j09b_gates.evaluate (Roman-only own keys; Gaia 5 held-out folds).

usage: j14_bright_diag.py <out tag> --camera test5_L --test_sets L [--cell_target 1500] [--ladder 'aff;aff,scaoff,scalin']
Variants (fixed prediction; new parts always include the reference-file e1 offset):
  N        new camera, all blocks, new CAL error model
  N_oldEM  new camera, OLD error model (k, floor per SCA x filter): error-model effect on residuals
  N-ph     new camera without the pixel-phase block
  N-mag    new camera without the mag(u,v) block
  N-ph-mag new camera without both
  N6       ONLY the per-SCA x filter 6p part of the new camera (least-squares 6p in (x, y) of its dpix per SCA x filter)
  O        old camera (poly + LUT + capacity), old error model
  O-cap    old poly + LUT only (capacity phase/hinge terms removed), old error model
  Ncf+Ocap new cam+fdel(+mag, e1) with the OLD capacity terms instead of the new ph block, new error model
Writes gates/<out>_cells.csv (+ .json); never overwrites.  Detectors are never pooled; summaries are per SCA x filter x mag bin."""
import sys, json, time, copy
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep, jsolve_v2 as jsolve, roman_wfi as RW
import j09b_gates as G
from j13_before_after_maps import old_dpix

RUN = Path(__file__).resolve().parent.parent
T0 = time.time()


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), f'+{time.time() - T0:7.0f}s', *a, flush=True)


def cam_pred(cam, P, drop=()):
    c = copy.deepcopy(cam); c['cfg']['terms'] = [t for t in cam['cfg']['terms'] if t not in drop]
    full = {b: (s0, n) for b, s0, n in cam['blocks']}
    c['blocks'] = [[b, s0, n] for b, s0, n in cam['blocks'] if b not in drop]
    return G.camera_pred(c, P)


def old_parts(P, ver):
    cal = json.load(open(G.OLD / f'roman_rough_cal_{ver}.json')); nocap = dict(cal); nocap['capacity'] = {}
    D = P['D']; det = D['sca'] + 1; filt = P['filt']; n = len(det)
    full = np.full((n, 2), np.nan); base = np.full((n, 2), np.nan)
    for (d, f), ii in pd.DataFrame(dict(d=det, f=filt)).groupby(['d', 'f']).indices.items():
        a = old_dpix(cal, d, f, D['x'][ii], D['y'][ii], D['mag'][ii])
        if a is None: continue
        full[ii] = a; base[ii] = old_dpix(nocap, d, f, D['x'][ii], D['y'][ii], D['mag'][ii])
    M = D['M']
    return np.einsum('nij,nj->ni', M, full), np.einsum('nij,nj->ni', M, base)


def sca6p_part(cam, P):
    """per SCA x filter least-squares 6p (in x, y pixels) of the new camera's dpix, evaluated at the rows -> r-space."""
    T = np.asarray(cam['theta']); tb = {b: T[s0:s0 + n].tolist() for b, s0, n in cam['blocks'] if b not in ('aff', 'aff2', 'scaoff', 'scalin')}
    D = P['D']; n = len(D['x']); out = np.zeros((n, 2))
    g = np.linspace(100, 3988, 17); gx, gy = np.meshgrid(g, g); gx, gy = gx.ravel(), gy.ravel(); m = len(gx)
    for (s, fi), ii in pd.DataFrame(dict(s=D['sca'], f=D['fi'])).groupby(['s', 'f']).indices.items():
        dp = jsolve.camera_dpix(cam['cfg'], tb, gx, gy, np.full(m, s), np.full(m, fi), np.zeros(m), np.zeros(m), np.full(m, 19.0),
                                np.full(m, np.nan), np.zeros(m, bool))
        A = np.c_[np.ones(m), gx / 4088, gy / 4088]; C = np.linalg.lstsq(A, dp, rcond=None)[0]
        out[ii] = np.c_[np.ones(len(ii)), D['x'][ii] / 4088, D['y'][ii] / 4088] @ C
    return np.einsum('nij,nj->ni', D['M'], out)


def main():
    A = sys.argv; tag = A[1]; od = RUN / 'gates'
    if (od / f'{tag}_cells.csv').exists() or (od / f'{tag}.json').exists():
        raise SystemExit('exists')
    ctag = G.arg(A, '--camera', 'test5_L'); ver = G.arg(A, '--old', 'v0_1208g_cap')
    cam = json.load(open(RUN / 'out' / f'{ctag}.json'))
    EM = G.errmodel(pd.read_parquet(RUN / 'out' / f'{ctag}_rows.parquet'))
    sets = G.arg(A, '--test_sets', 'L').split(',')
    P = jprep.load(sets, ['TEST'], cell_target=int(G.arg(A, '--cell_target', 1500)), log=log)
    vp = (P['Cd'][:, 0, 0] + P['Cd'][:, 1, 1]) / 2
    vn = G.model_var(EM, P['X'].det.to_numpy(), P['filt'], P['X'].mag.to_numpy(), vp)
    _, ok, k, fl, _ = G.old_pred(P, ver); vo = np.where(ok, k ** 2 * vp + fl ** 2, np.nan)
    e1 = P['e1fix']
    N = cam_pred(cam, P) + e1
    Nph = cam_pred(cam, P, ('ph',)) + e1
    Nmag = cam_pred(cam, P, ('mag',)) + e1
    Nphmag = cam_pred(cam, P, ('ph', 'mag')) + e1
    O, Ob = old_parts(P, ver); Ocap = O - Ob
    N6 = sca6p_part(cam, P)
    V = [('N', N, vn), ('N_oldEM', N, vo), ('N-ph', Nph, vn), ('N-mag', Nmag, vn), ('N-ph-mag', Nphmag, vn), ('N6', N6, vn),
         ('O', O, vo), ('O-cap', Ob, vo), ('Ncf+Ocap', Nph + Ocap, vn)]
    cells, info = [], {}
    for lad in G.arg(A, '--ladder', 'aff;aff,scaoff,scalin').split(';'):
        for lab, fx, vm in V:
            L = f'{lab}[{lad}]'
            info[L] = G.evaluate(P, fx, lad.split(','), vm, L, cells, cam['cfg']); log(f'evaluated {L}')
            pd.DataFrame(cells).to_csv(od / f'{tag}_cells.partial.csv', index=False)
    C = pd.DataFrame(cells); C.to_csv(od / f'{tag}_cells.csv', index=False)
    json.dump(dict(tag=tag, camera=ctag, old=ver, test_sets=sets, info=info, sampling_test=P['sampling'], variants=[v[0] for v in V],
                   note='fixed cameras only; ladder fitted on TEST; per SCA x filter x mag bin'), open(od / f'{tag}.json', 'w'), indent=1)
    log(f'{tag}: {len(C)} cells')


if __name__ == '__main__':
    main()
