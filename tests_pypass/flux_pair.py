#!/usr/bin/env python3
"""Flux repeatability between two exposures of one visit, per arm: the scatter of flux_A/flux_B
(after removing the median ratio) in magnitude bins, for the joint-fit flux and for flux_robust.
Same-visit exposures have the same exposure time and conditions, so the ratio scatter beyond the
quoted errors measures flux systematics (PSF misfit, sky) rather than photon noise alone."""
import argparse
import numpy as np
from astropy.io import fits
from pixel_phase_pair import load, match_sky


def mad(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/psf_field/skyprior_test')
    ap.add_argument('--pair', nargs=2, default=['jbjm01kkq', 'jbjm01kmq']); ap.add_argument('--arms', nargs='+', required=True)
    a = ap.parse_args()
    na, nb = a.pair
    print(f'pair {na}/{nb}: robust scatter of flux ratio A/B about its median, per flux bin, for flux and flux_robust; '
          f'"pull" = ratio scatter / median quoted ratio error')
    bins = [(300, 1e3), (1e3, 3e3), (3e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, 1e9)]
    for arm in a.arms:
        try:
            A = load(a.root, arm, na); B = load(a.root, arm, nb)
        except Exception as e:
            print(f'{arm}: missing ({e})'); continue
        ia, ib = match_sky(A, B); Am, Bm = A[ia], B[ib]
        good = ((Am['qfit'] < 0.5) & (Bm['qfit'] < 0.5) & (Am['n_sat'] == 0) & (Bm['n_sat'] == 0) & (Am['converged'] != 0) & (Bm['converged'] != 0)
                & np.asarray(Am['is_star_candidate'], bool) & np.asarray(Bm['is_star_candidate'], bool))
        Am, Bm = Am[good], Bm[good]
        has_rf = 'flux_robust' in A.dtype.names and np.isfinite(Am['flux_robust']).any()
        print(f'\n[{arm}] {len(Am)} matched stars' + ('' if has_rf else '  (no flux_robust column)'))
        print(f'  {"flux bin":>14s} {"n":>6s} | {"joint: scatter":>14s} {"pull":>6s} | {"robust: scatter":>15s} {"pull":>6s} | {"robust/joint med":>16s}')
        for lo, hi in bins:
            s = (Am['flux'] >= lo) & (Am['flux'] < hi)
            if s.sum() < 20: continue
            r = Am['flux'][s] / Bm['flux'][s]; sc = mad(r / np.median(r))
            qe = np.median(np.sqrt((Am['flux_err'][s] / Am['flux'][s]) ** 2 + (Bm['flux_err'][s] / Bm['flux'][s]) ** 2))
            line = f'  {lo:>6.0f}-{hi:<7.0f} {s.sum():6d} | {sc*100:13.2f}% {sc/qe:6.2f} |'
            if has_rf:
                rr = Am['flux_robust'][s] / Bm['flux_robust'][s]; ok = np.isfinite(rr); scr = mad(rr[ok] / np.median(rr[ok]))
                qer = np.median(np.sqrt((Am['flux_robust_err'][s][ok] / Am['flux_robust'][s][ok]) ** 2 + (Bm['flux_robust_err'][s][ok] / Bm['flux_robust'][s][ok]) ** 2))
                line += f' {scr*100:14.2f}% {scr/qer:6.2f} | {np.median(Am["flux_robust"][s][ok]/Am["flux"][s][ok]):16.4f}'
            print(line)


if __name__ == '__main__':
    main()
