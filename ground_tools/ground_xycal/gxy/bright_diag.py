#!/usr/bin/env python3
"""Bright-star excess diagnostic (11-07).  validate_cov (PS1, es1 + parameter term) showed held-out chi2/2 = 2.5-4.2 at G < 17 while
faint stars are calibrated or over-covered: the pooled floor (12 mas in z) fitted with the seeing-scaled pixel errors no longer covers
the bright stars.  Here, on the apply output (calibrators included -- in-sample, so chi2 is slightly low; fine for a structure test):
  r = calibrated position - Gaia (5D at the epoch, stage_a.load), C = cal covariance + Gaia covariance.
Per band and survey-magnitude bin: n, mean chi2/2, excess variance per axis  E = mean(r^2) - mean(C)  [mas^2 -> reported as sqrt],
and what remains of E after subtracting  (a) the per-(visit, detector) mean of the bin's residuals  (correlated within a chip
exposure: a magnitude-dependent per-chip shift, e.g. a residual of PS1's 'Koppenhoefer' bright-star correction),  (b) the per-star mean
over its visits  (static per star: colour / DCR error, photocentre).  Group means use only groups with >= 3 rows and are corrected for
the degrees of freedom (r - mean has variance (1 - 1/n) of the per-row variance).
Also: the bin's residual rotated into the detector frame (sky_rot) -- mean along x and y per bin, to see a readout-direction shift.
+ (11-07) the noise-free cross-bin covariance of per-VD mean residuals (vd_magcov_<sv>_<arm>.csv).
Usage: bright_diag.py <survey> <arm> <field> ..."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy import stage_a as SA
from gxy.specs import SPECS


def rows(sv, arm, f):
    D, Cg, _ = SA.load(sv, f)
    D = D[['sourceId', 'visit', 'detector', 'band', 'source_id', 'gmag', 'xi_g', 'eta_g', 'bore_ra', 'bore_dec', 'sky_rot']].copy()
    D['Cg00'], D['Cg01'], D['Cg11'] = Cg[:, 0, 0], Cg[:, 0, 1], Cg[:, 1, 1]
    Q = pd.read_parquet(SPECS[sv]['root'] / f / f'apply_{arm}' / 'cal.parquet',
                        columns=['sourceId', 'ra_cal', 'dec_cal', 'cxx', 'cxy', 'cyy', 'fitted', 'mag', 'magerr'])
    I = pd.read_parquet(SPECS[sv]['root'] / f / 'img.parquet', columns=['visit', 'detector', 'seeing'])
    D = D.merge(Q, on='sourceId', how='inner', validate='one_to_one').merge(I, on=['visit', 'detector'], how='left')
    D = D[D.fitted.values & np.isfinite(D.ra_cal.values)].reset_index(drop=True)
    xc, yc = CM.gnom(D.ra_cal.values, D.dec_cal.values, D.bore_ra.values, D.bore_dec.values)
    D['rx'], D['ry'] = xc - D.xi_g.values, yc - D.eta_g.values
    D['Cx'], D['Cy'], D['Cxy'] = D.cxx + D.Cg00, D.cyy + D.Cg11, D.cxy + D.Cg01
    det = D.Cx * D.Cy - D.Cxy ** 2
    D['chi2'] = (D.Cy * D.rx ** 2 - 2 * D.Cxy * D.rx * D.ry + D.Cx * D.ry ** 2) / det
    t = np.radians(D.sky_rot.values); D['rpx'] = np.cos(t) * D.rx + np.sin(t) * D.ry; D['rpy'] = -np.sin(t) * D.rx + np.cos(t) * D.ry
    D['field'] = f
    return D


def resid_excess(B, key):
    """excess variance (mas^2, mean of the two axes) after subtracting the group mean over `key` (groups >= 3 rows, dof-corrected)."""
    g = B.groupby(key); n = g.rx.transform('size').values; ok = n >= 3
    if ok.sum() < 50: return np.nan, 0
    out = []
    for ax, cc in (('rx', 'Cx'), ('ry', 'Cy')):
        m = g[ax].transform('mean').values; mc = g[cc].transform('mean').values
        r = (B[ax].values - m)[ok]; c = (B[cc].values * (1 - 1 / n))[ok]
        out.append(np.mean(r ** 2) / np.mean(1 - 1 / n[ok]) - np.mean(c) / np.mean(1 - 1 / n[ok]))
    return float(np.mean(out)), int(ok.sum())


if __name__ == '__main__':
    sv, arm = sys.argv[1], sys.argv[2]; D = pd.concat([rows(sv, arm, f) for f in sys.argv[3:]], ignore_index=True)
    out = CM.ROOT / 'errscale'; D.to_parquet(out / f'bright_diag_{sv}_{arm}.parquet', index=False)
    sq = lambda v: np.sign(v) * np.sqrt(abs(v)) if np.isfinite(v) else np.nan
    res = []
    for b in sorted(D.band.unique()):
        Db = D[D.band == b]; edges = np.r_[np.floor(Db.mag.quantile(0.001)), np.arange(15, 22.5, 1.0)]; edges = np.unique(edges[edges <= np.ceil(Db.mag.max())])
        print(f'\n=== {sv} {b}: {len(Db):,} calibrator detections; sqrt(excess) in mas (negative = over-covered)')
        print(f'{"mag":>11s} {"n":>7s} {"chi2/2":>7s} {"rsd_w":>6s} {"sqrtC":>6s} {"exc":>6s} {"exc|VD":>7s} {"exc|star":>8s} {"<rpx>":>6s} {"<rpy>":>6s} {"seeing r":>8s}')
        for lo, hi in zip(edges[:-1], edges[1:]):
            B = Db[(Db.mag >= lo) & (Db.mag < hi)]
            if len(B) < 100: continue
            exc = 0.5 * (np.mean(B.rx ** 2) - np.mean(B.Cx) + np.mean(B.ry ** 2) - np.mean(B.Cy))
            evd, _ = resid_excess(B, ['visit', 'detector']); est, _ = resid_excess(B, 'source_id')
            w = np.r_[B.rx / np.sqrt(B.Cx), B.ry / np.sqrt(B.Cy)]; rsd = 1.4826 * np.median(np.abs(w - np.median(w)))
            rs = np.corrcoef(B.seeing, B.rx ** 2 + B.ry ** 2)[0, 1]
            row = dict(band=b, lo=lo, hi=hi, n=len(B), chi2_half=B.chi2.mean() / 2, rsd_w=rsd, sqrtC=np.sqrt(0.5 * (B.Cx + B.Cy).mean()),
                       exc=sq(exc), exc_vd=sq(evd), exc_star=sq(est), rpx=B.rpx.mean(), rpy=B.rpy.mean(), corr_seeing=rs)
            res.append(row)
            print(f'{lo:5.1f}-{hi:4.1f} {len(B):7d} {row["chi2_half"]:7.2f} {rsd:6.2f} {row["sqrtC"]:6.1f} {row["exc"]:6.1f} {row["exc_vd"]:7.1f} {row["exc_star"]:8.1f} '
                  f'{row["rpx"]:6.1f} {row["rpy"]:6.1f} {rs:8.2f}')
    pd.DataFrame(res).to_csv(out / f'bright_diag_{sv}_{arm}.csv', index=False)
    # 11-07: the NOISE-FREE per-VD magnitude test (promoted from scratch vd_cov.py): covariance of the per-(visit, detector) mean residuals
    # between two DIFFERENT magnitude bins (disjoint stars -> no noise term), per band, signed sqrt [mas], pooled over the two detector axes.
    # Rows: VDs with >= 2 calibrators in both bins.  Positive = shared offset, negative = opposite offsets within the same chip-exposure.
    MB2 = [(13, 14.5), (14.5, 15.5), (15.5, 16.5), (16.5, 17.5), (17.5, 18.5), (18.5, 19.5), (19.5, 21)]; cov_rows = []
    Dc = D[D.chi2 < 50]
    for b in sorted(Dc.band.unique()):
        Db = Dc[Dc.band == b]; cols = []
        for lo, hi in MB2:
            g = Db[(Db.mag >= lo) & (Db.mag < hi)].groupby(['visit', 'detector']).agg(n=('rpx', 'size'), x=('rpx', 'mean'), y=('rpy', 'mean'))
            g = g[g.n >= 2]; cols.append(pd.concat([g.x, g.y], keys=['x', 'y']).rename(f'{lo:g}-{hi:g}'))
        M = pd.concat(cols, axis=1); names = list(M.columns)
        for i, ci in enumerate(names):
            for cj in names[i + 1:]:
                m = M[[ci, cj]].dropna()
                if len(m) <= 50: continue
                cv = float(np.cov(m[ci], m[cj])[0, 1]); cov_rows.append(dict(band=b, bin_i=ci, bin_j=cj, n_vd_axes=len(m), cov=cv, ssqrt=float(np.sign(cv) * np.sqrt(abs(cv)))))
        T = pd.DataFrame([r for r in cov_rows if r['band'] == b])
        if len(T):
            print(f'\n{sv} {b}: signed sqrt of the cross-bin covariance of per-VD mean residuals [mas]')
            print(T.pivot(index='bin_i', columns='bin_j', values='ssqrt').reindex(index=names, columns=names).dropna(how='all').dropna(axis=1, how='all').round(1).to_string())
    pd.DataFrame(cov_rows).to_csv(out / f'vd_magcov_{sv}_{arm}.csv', index=False)
