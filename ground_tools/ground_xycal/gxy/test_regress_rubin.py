#!/usr/bin/env python3
"""Regression: the survey-neutral stages reproduce the Rubin code on Rubin data (DESIGN.md section 5).
  stage A: full_xy/<F>/gxy_p2a vs full_xy/<F>/p2a (p2a_vd_cv.py) -- cv_summary metrics and every held-out residual
  stage B: full_xy/_pool/gxy_<arm> vs full_xy/_pool/p2b_<arm> (p2b_pool.py, same fields / kI / kE / P2B_SUFFIX) -- cv_summary,
           held-out residuals and the saved instrument coefficients
Run the two codes first (stage_a.py rubin <F>; p2b_pool.py and stage_b.py rubin with the same arguments).  PASS = max |diff| <= tol.
Usage: test_regress_rubin.py a <field> | b <arm>   e.g. b I3E2_A10_S300_gxyregress"""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from gxy.gt_paths import data_root
X = data_root('Rubin', 'LSST', 'full_xy'); TOL = 1e-9


def cmp_summary(a, b, keys):
    b = b.copy(); b['arm'] = b.arm.str.replace('srvaff', 'dp2aff', regex=False).str.replace('srv', 'dp2', regex=False) if 'arm' in keys else b.arm
    m = a.merge(b, on=keys, suffixes=('_o', '_g'), how='outer', indicator=True)
    if (m._merge != 'both').any(): return f'{int((m._merge != "both").sum())} unmatched rows', np.inf
    worst = 0.0
    for c in a.columns:
        if c in keys or c in ('survey', 'arm') or a[c].dtype.kind not in 'fi': continue
        d = np.nanmax(np.abs(m[c + '_o'].astype(float) - m[c + '_g'].astype(float))) if len(m) else 0.0; worst = max(worst, d)
    return f'{len(m)} rows', worst


def main():
    what, x = sys.argv[1], sys.argv[2]; out = []
    if what == 'a':
        o, g = X / x / 'p2a', X / x / 'gxy_p2a'
        msg, w = cmp_summary(pd.read_csv(o / 'cv_summary.csv'), pd.read_csv(g / 'cv_summary.csv').drop(columns=['survey']), ['field', 'arm', 'band', 'sel']); out.append(('cv_summary', msg, w))
        A, B = pd.read_parquet(o / 'cv_rows.parquet'), pd.read_parquet(g / 'cv_rows.parquet')
        cols = [c for c in A.columns if c.endswith(('_r0', '_r1'))]
        w = max(float(np.nanmax(np.abs(A[c].values - B[c.replace('dp2aff', 'srvaff').replace('dp2', 'srv')].values))) for c in cols); out.append(('cv_rows', f'{len(A)} rows x {len(cols)}', w))
    else:
        o, g = X / '_pool' / f'p2b_{x}', X / '_pool' / f'gxy_{x}'
        a = pd.read_csv(o / 'cv_summary.csv'); b = pd.read_csv(g / 'cv_summary.csv').drop(columns=['survey']); b['arm'] = a.arm.iloc[0]
        msg, w = cmp_summary(a, b, ['field', 'band', 'sel']); out.append(('cv_summary', msg, w))
        A, B = pd.read_parquet(o / 'cv_rows.parquet'), pd.read_parquet(g / 'cv_rows.parquet')
        out.append(('cv_rows', f'{len(A)} rows', float(np.nanmax(np.abs(A[['r0', 'r1']].values - B[['r0', 'r1']].values)))))
        for fo in sorted(o.glob('instrument_*.npz')):
            P, Q = np.load(fo), np.load(g / fo.name)
            out.append((fo.name, 'Theta', float(np.max(np.abs(P['Theta'] - Q['Theta'])))))
    ok = all(w <= TOL for _, _, w in out)
    for n, m, w in out: print(f'  {n:28s} {m:22s} max |diff| {w:.3e}')
    print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
