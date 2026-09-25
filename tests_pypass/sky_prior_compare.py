#!/usr/bin/env python3
"""Compare the baseline and sky-prior catalogs of the A/B run: fluxes, positions, sky, errors,
and the residual-image stack around bright stars (the P-shaped 'bowl' test)."""
import argparse, json
import numpy as np
from astropy.io import fits


def load(d, nm):
    cat = fits.getdata(f'{d}/{nm}_flc_catalog.fits', 1)
    return cat


def match(a, b, tol=0.7):
    """nearest neighbour b for each a within tol px (same chip)"""
    from scipy.spatial import cKDTree
    ia = np.arange(len(a)); out = np.full(len(a), -1)
    for ext in np.unique(a['chip_ext']):
        sa = a['chip_ext'] == ext; sb = b['chip_ext'] == ext
        if sb.sum() == 0: continue
        t = cKDTree(np.column_stack([b['x'][sb], b['y'][sb]]))
        dd, jj = t.query(np.column_stack([a['x'][sa], a['y'][sa]]), distance_upper_bound=tol)
        ok = np.isfinite(dd); idx_b = np.flatnonzero(sb)
        out[ia[sa][ok]] = idx_b[jj[ok]]
    return out


def mad(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def stamp_stack(d, nm, cat, sel, half=6):
    """mean (resid - sky)/flux stamp over selected stars, per chip planes"""
    acc = np.zeros((2 * half + 1, 2 * half + 1)); n = 0
    with fits.open(f'{d}/{nm}_flc_residual.fits', memmap=True) as h:
        for ext in (1, 4):
            try:
                sci = h[f'SCI{ext}'].data; msk = h[f'MASK{ext}'].data
            except KeyError:
                continue
            yoff = 2048.0 if ext == 4 else 0.0
            for r in cat[sel & (cat['chip_ext'] == ext)]:
                ix, iy = int(round(r['x'])), int(round(r['y'] - yoff))
                if not (half <= ix < sci.shape[1] - half and half <= iy < sci.shape[0] - half):
                    continue
                st = sci[iy - half:iy + half + 1, ix - half:ix + half + 1]; m = msk[iy - half:iy + half + 1, ix - half:ix + half + 1]
                if (m == 3).mean() < 0.9:
                    continue
                acc += (st - r['sky']) / r['flux']; n += 1
    return acc / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/psf_field/skyprior_test')
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out', default=None); ap.add_argument('--arm-a', default='baseline'); ap.add_argument('--arm-b', default='prior')
    a = ap.parse_args()
    lines = []
    P = lambda s: (print(s), lines.append(s))
    for nm in a.images:
        A = load(f'{a.root}/{a.arm_a}/{nm}', nm); Bc = load(f'{a.root}/{a.arm_b}/{nm}', nm)
        good = lambda c: (c['converged'] != 0) & (c['n_sat'] == 0) & (c['qfit'] < 0.5) & (c['flux'] > 100)
        j = match(A, Bc)
        m = (j >= 0) & good(A); jb = j[m]; Am, Bm = A[m], Bc[jb]
        P(f'\n=== {nm}: baseline {len(A)} sources ({good(A).sum()} good), prior {len(Bc)} ({good(Bc).sum()} good); matched good {m.sum()}')
        P(f'  converged: {np.mean(A["converged"]!=0):.3f} -> {np.mean(Bc["converged"]!=0):.3f};  '
          f'median chi2 {np.nanmedian(A["chi2"][good(A)]):.3f} -> {np.nanmedian(Bc["chi2"][good(Bc)]):.3f};  '
          f'median qfit {np.nanmedian(A["qfit"][good(A)]):.4f} -> {np.nanmedian(Bc["qfit"][good(Bc)]):.4f}')
        sky_med = np.median(Am['sky'])
        P(f'  image sky: baseline median {sky_med:.1f} e- (MAD {mad(Am["sky"]):.1f}); prior arm median {np.median(Bm["sky"]):.1f} (MAD {mad(Bm["sky"]):.1f}); '
          f'prior mean median {np.nanmedian(Bm["sky_prior"]):.1f}, prior sigma median {np.nanmedian(Bm["sky_prior_sig"]):.2f} e-; '
          f'fitted-minus-prior MAD {mad(Bm["sky"]-Bm["sky_prior"]):.2f} e-')
        dflux = (Bm['flux'] - Am['flux']) / Am['flux']; dx = Bm['x'] - Am['x']; dy = Bm['y'] - Am['y']
        rho_a = Am['cov_fs'] / np.sqrt(Am['cov_ff'] * Am['cov_ss']); rho_b = Bm['cov_fs'] / np.sqrt(Bm['cov_ff'] * Bm['cov_ss'])
        P(f'  {"flux bin":>14s} {"n":>6s} | {"dF/F med":>9s} {"MAD":>7s} | {"dx med":>8s} {"MAD":>7s} | {"dy med":>8s} {"MAD":>7s} | '
          f'{"sky MAD b->p":>13s} | {"frac sky<5 b->p":>15s} | {"chi2 b->p":>11s} | {"sig_F/F b->p":>13s} | {"sig_x b->p":>11s} | {"rho(F,s) b->p":>13s}')
        for lo, hi in [(100, 300), (300, 1e3), (1e3, 3e3), (3e3, 1e4), (1e4, 3e4), (3e4, 1e5), (1e5, 1e9)]:
            s = (Am['flux'] >= lo) & (Am['flux'] < hi)
            if s.sum() < 10: continue
            P(f'  {lo:>6.0f}-{hi:<7.0f} {s.sum():6d} | {np.median(dflux[s])*100:+8.3f}% {mad(dflux[s])*100:6.3f}% | '
              f'{np.median(dx[s])*1e3:+7.2f}m {mad(dx[s])*1e3:6.2f}m | {np.median(dy[s])*1e3:+7.2f}m {mad(dy[s])*1e3:6.2f}m | '
              f'{mad(Am["sky"][s]):5.1f}->{mad(Bm["sky"][s]):5.1f} | {np.mean(Am["sky"][s]<5):6.3f}->{np.mean(Bm["sky"][s]<5):6.3f} | '
              f'{np.nanmedian(Am["chi2"][s]):5.2f}->{np.nanmedian(Bm["chi2"][s]):5.2f} | '
              f'{np.nanmedian(Am["flux_err"][s]/Am["flux"][s])*100:5.2f}%->{np.nanmedian(Bm["flux_err"][s]/Bm["flux"][s])*100:5.2f}% | '
              f'{np.nanmedian(np.sqrt(Am["cov_xx"][s]))*1e3:5.1f}m->{np.nanmedian(np.sqrt(Bm["cov_xx"][s]))*1e3:5.1f}m | '
              f'{np.nanmedian(rho_a[s]):+5.2f}->{np.nanmedian(rho_b[s]):+5.2f}')
        # bowl test: stack of bright, isolated, well-fit stars in each arm's residual image
        for arm, c, dd in ((a.arm_a, A, f'{a.root}/{a.arm_a}/{nm}'), (a.arm_b, Bc, f'{a.root}/{a.arm_b}/{nm}')):
            sel = good(c) & (c['flux'] > 3e3) & (c['flux'] < 1e5) & (c['dist_nearest'] > 10)
            st, n = stamp_stack(dd, nm, c, sel)
            r = np.sqrt((np.arange(13)[:, None] - 6) ** 2 + (np.arange(13)[None, :] - 6) ** 2)
            prof = [np.mean(st[(r >= p) & (r < q)]) * 1e4 for p, q in [(0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6.5)]]
            P(f'  residual stack {arm:8s} ({n} stars, 3e3<F<1e5, isolated): radial profile r=0,1,2,3,4,5+ px (1e-4 of flux): '
              + ' '.join(f'{v:+6.1f}' for v in prof) + f'   rms(r<=4) {np.sqrt(np.mean(st[r<=4.5]**2))*1e4:.2f}')
    if a.out:
        open(a.out, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
