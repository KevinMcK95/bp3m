#!/usr/bin/env python3
"""Seeing-dependent error-scale models on the repeat pairs (11-06; errscale_explore.py found the PS1 pair excess tracks SEEING in
every band (pull 1.0-1.1 at the best fifth, 2.0-2.6 at the worst), not magnitude).  Pairs: errscale/pairs_<sv>_<arm>.parquet
(errscale_explore.py).  Per detection (x and y alike), with seeing s in arcsec of its exposure (pairs carry the mean of the two):
  M0  C = C_pix + f^2                                       (apply_b v0)
  Mk  C = k(s)^2 C_pix + f^2,           ln k = a + b ln s
  Ms  C = C_pix + f^2 + t(s)^2,         ln t = c + d ln s     (additive per-exposure term: turbulence-like)
  Mks both.
Fit on even obj, scored on odd obj: held-out mean NLL per axis (lower = better), robust pull sd, and pull sd binned by seeing and by
magnitude.  Usage: errscale_seeing.py <survey> <arm> <floors json>"""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM


def cov(P, fl2, th, model):
    ls = np.log(P.seeing.values); cf = 2 * fl2
    cpx = np.maximum(P.cx.values - cf, 1e-3); cpy = np.maximum(P.cy.values - cf, 1e-3)
    k2 = np.exp(2 * (th[0] + th[1] * ls)) if model in ('Mk', 'Mks') else 1.0
    t2 = np.exp(2 * (th[-2] + th[-1] * ls)) if model in ('Ms', 'Mks') else 0.0
    return k2 * cpx + cf + 2 * t2, k2 * cpy + cf + 2 * t2


def nll(P, fl2, th, model):
    cx, cy = cov(P, fl2, th, model)
    return 0.5 * np.mean(np.r_[P.dx.values ** 2 / cx + np.log(2 * np.pi * cx), P.dy.values ** 2 / cy + np.log(2 * np.pi * cy)])


if __name__ == '__main__':
    sv, arm, FL = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    P = pd.read_parquet(CM.ROOT / 'errscale' / f'pairs_{sv}_{arm}.parquet'); P = P[np.isfinite(P.seeing) & (P.seeing > 0)]
    rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 30 else np.nan
    res = {}
    for b in sorted(P.band.unique()):
        Pb = P[P.band == b]; fl2 = FL[b] ** 2; tr, te = Pb[Pb.obj % 2 == 0], Pb[Pb.obj % 2 == 1]
        sq = np.quantile(Pb.seeing, [0, .2, .4, .6, .8, 1]); print(f'\n=== {sv} {b}: {len(Pb):,} pairs (train {len(tr):,} / held out {len(te):,}); seeing quintiles {np.round(sq, 2)}')
        for model, t0 in (('M0', []), ('Mk', [0.3, 0.0]), ('Ms', [np.log(50.), 0.0]), ('Mks', [0.2, 0.0, np.log(30.), 0.0])):
            th = minimize(lambda t: nll(tr, fl2, t, model), t0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-6, maxiter=5000)).x if t0 else np.zeros(0)
            cx, cy = cov(te, fl2, th, model); z = np.r_[te.dx / np.sqrt(cx), te.dy / np.sqrt(cy)]; s2 = np.r_[te.seeing, te.seeing]; m2 = np.r_[te.mag, te.mag]
            bys = ' '.join(f'{rsd(z[(s2 >= lo) & (s2 <= hi)]):.2f}' for lo, hi in zip(sq[:-1], sq[1:]))
            bym = ' '.join(f'{lo}:{rsd(z[(m2 >= lo) & (m2 < lo + 1)]):.2f}' for lo in range(18, 23) if ((m2 >= lo) & (m2 < lo + 1)).sum() > 100)
            par = ''
            if model in ('Mk', 'Mks'): par += f'k(1")={np.exp(th[0]):.2f} k~s^{th[1]:.2f} '
            if model in ('Ms', 'Mks'): par += f't(1")={np.exp(th[-2]):.1f} mas t~s^{th[-1]:.2f} '
            h = nll(te, fl2, th, model); res[(b, model)] = dict(nll=h, th=list(map(float, th)))
            print(f'  {model:3s} held-out NLL {h:.4f}  pull sd {rsd(z):.3f} | by seeing quintile {bys} | by mag {bym} | {par}')
    json.dump({f'{b}|{m}': v for (b, m), v in res.items()}, open(CM.ROOT / 'errscale' / f'seeing_models_{sv}_{arm}.json', 'w'), indent=1)
