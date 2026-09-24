#!/usr/bin/env python3
"""Pixel-phase heatmap from an intra-visit exposure pair, per arm.

Stars are matched between two dithered exposures of the same visit by sky position, a 6-parameter
linear transform is fitted between their GDC-corrected pixel positions, and the residuals of the
bright, well-fit stars are binned by the sub-pixel phase of exposure A.  The RMS of the binned
mean map (minus its split-half noise) is the phase-pattern amplitude; a PSF/estimator that biases
positions as a function of phase shows up here directly, with no external truth needed.
"""
import argparse
import numpy as np
from astropy.io import fits


def load(root, arm, nm):
    return fits.getdata(f'{root}/{arm}/{nm}/{nm}_flc_catalog.fits', 1)


def match_sky(a, b, tol_arcsec=0.08):
    from scipy.spatial import cKDTree
    ok_a = np.isfinite(a['ra']) & np.isfinite(a['dec']); ok_b = np.isfinite(b['ra']) & np.isfinite(b['dec'])
    dec0 = np.nanmedian(a['dec'][ok_a]); c = np.cos(np.deg2rad(dec0))
    pa = np.column_stack([a['ra'][ok_a] * c, a['dec'][ok_a]]) * 3600; pb = np.column_stack([b['ra'][ok_b] * c, b['dec'][ok_b]]) * 3600
    t = cKDTree(pb); d, j = t.query(pa, distance_upper_bound=tol_arcsec)
    ia = np.flatnonzero(ok_a)[np.isfinite(d)]; ib = np.flatnonzero(ok_b)[j[np.isfinite(d)]]
    return ia, ib


def phase_map(res, ph, w, nb=6):
    iu = np.clip((ph[:, 0] * nb).astype(int), 0, nb - 1); iv = np.clip((ph[:, 1] * nb).astype(int), 0, nb - 1)
    idx = iu * nb + iv
    num = np.bincount(idx, weights=w * res, minlength=nb * nb); den = np.bincount(idx, weights=w, minlength=nb * nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (num / den).reshape(nb, nb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/psf_field/skyprior_test')
    ap.add_argument('--pair', nargs=2, default=['j9gz04tsq', 'j9gz04ttq'])
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--flux-min', type=float, default=3000.0); ap.add_argument('--flux-max', type=float, default=3e5)
    a = ap.parse_args()
    na, nb_ = a.pair
    print(f'pair {na} / {nb_}; residual = B - transform(A) in px of exposure B; phase from exposure A; bins 6x6')
    print(f'{"arm":14s} {"n":>6s} | {"map rms x":>9s} {"noise":>6s} | {"map rms y":>9s} {"noise":>6s} | {"star scatter x,y (mpx)":>22s}')
    for arm in a.arms:
        try:
            A = load(a.root, arm, na); B = load(a.root, arm, nb_)
        except Exception as e:
            print(f'{arm:14s} missing: {e}'); continue
        ia, ib = match_sky(A, B)
        Am, Bm = A[ia], B[ib]
        good = ((Am['flux'] > a.flux_min) & (Am['flux'] < a.flux_max) & (Am['qfit'] < 0.3) & (Bm['qfit'] < 0.3) & (Am['n_sat'] == 0) & (Bm['n_sat'] == 0)
                & (Am['converged'] != 0) & (Bm['converged'] != 0) & (Am['chip_ext'] == Bm['chip_ext']))
        Am, Bm = Am[good], Bm[good]
        xa, ya = Am['x_gdc'], Am['y_gdc']; xb, yb = Bm['x_gdc'], Bm['y_gdc']
        D = np.column_stack([np.ones(len(xa)), xa, ya])
        # 6p fit with two rounds of 3-sigma clipping
        keep = np.ones(len(xa), bool)
        for _ in range(3):
            cx, *_ = np.linalg.lstsq(D[keep], xb[keep], rcond=None); cy, *_ = np.linalg.lstsq(D[keep], yb[keep], rcond=None)
            rx = xb - D @ cx; ry = yb - D @ cy
            s = 1.4826 * np.median(np.abs(np.concatenate([rx[keep], ry[keep]])))
            keep = (np.abs(rx) < 3 * s) & (np.abs(ry) < 3 * s)
        rx, ry = rx[keep], ry[keep]
        ph = np.column_stack([Am['x'][keep] % 1.0, Am['y'][keep] % 1.0])
        w = 1.0 / np.maximum(Am['cov_xx'][keep] + Bm['cov_xx'][keep], 1e-8)
        half = np.random.default_rng(0).integers(0, 2, keep.sum()).astype(bool)
        out = []
        for res in (rx, ry):
            m = phase_map(res, ph, w); m1 = phase_map(res[half], ph[half], w[half]); m2 = phase_map(res[~half], ph[~half], w[~half])
            g = np.isfinite(m) & np.isfinite(m1) & np.isfinite(m2)
            out += [np.sqrt(np.mean(m[g] ** 2)) * 1e3, np.sqrt(np.mean((0.5 * (m1 - m2))[g] ** 2)) * 1e3]
        print(f'{arm:14s} {keep.sum():6d} | {out[0]:8.2f}m {out[1]:5.2f}m | {out[2]:8.2f}m {out[3]:5.2f}m | '
              f'{1.4826*np.median(np.abs(rx))*1e3:9.1f} {1.4826*np.median(np.abs(ry))*1e3:9.1f}')


if __name__ == '__main__':
    main()
