"""j34f (12-12, coordinator check 1): what is the long-scale (>= 3000 px) kernel component, i.e. a per exposure x SCA constant?
Pass-1 fit full_1211c1 has terms aff (focal-plane-wide per-exposure affine), cam, ... and NO per-exposure scaoff; every row here is a used
CAL row of that fit (in the ladder).  Per set x filter x SCA x axis, over images with >= 20 rows in each of the bright and faint halves
(split at the cell median mag): image means mb, mf of the residuals (mas) and
  var_img     = cov(mb, mf) across images          (common constant per image x SCA, magnitude-independent: survives a scaoff)
  shift       = mean over images of (mf - mb)      (systematic magnitude-dependent offset, the same in every image)
  var_diff    = var(mf - mb) - noise               (image-to-image scatter of a magnitude-dependent offset)
  corr        = cov(mb, mf) / sqrt(var mb var mf)
usage: j34f_imgconst.py   writes gates/imgconst_1212.csv, figs/imgconst_1212.png"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent; PXMAS = 110.0
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)


def main():
    oc, of = RUN / 'gates' / 'imgconst_1212.csv', RUN / 'figs' / 'imgconst_1212.png'
    for p in (oc, of):
        if p.exists(): raise SystemExit(f'{p} exists')
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'expkey', 'mag', 'rpx', 'rpy'])
    R['rpx'] *= PXMAS; R['rpy'] *= PXMAS
    R['half'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
    out = []
    for (S, f, d), g in R.groupby(['set', 'filt', 'det']):
        for ax in ('x', 'y'):
            A = g.groupby(['expkey', 'half'])[f'rp{ax}'].agg(['mean', 'var', 'size']).unstack('half')
            if A['size'].shape[1] < 2: continue
            A = A[(A['size'][False] >= 20) & (A['size'][True] >= 20)]
            if len(A) < 8: continue
            mb, mf = A['mean'][False].to_numpy(), A['mean'][True].to_numpy()
            nb = np.median(A['var'][False] / A['size'][False]); nf = np.median(A['var'][True] / A['size'][True])
            dd = mf - mb; cv = np.cov(mb, mf)
            out.append(dict(set=S, filt=f, det=int(d), axis=ax, n_img=len(A), var_img=cv[0, 1], var_b=cv[0, 0] - nb, var_f=cv[1, 1] - nf,
                            corr=cv[0, 1] / np.sqrt(cv[0, 0] * cv[1, 1]), shift=dd.mean(), shift_err=dd.std() / np.sqrt(len(dd)),
                            var_diff=dd.var() - nb - nf))
    O = pd.DataFrame(out); O.to_csv(oc, index=False)
    pd.set_option('display.width', 250)
    print('median over SCAs per set x filter x axis [mas^2 / mas]:')
    print(O.groupby(['set', 'filt', 'axis'])[['n_img', 'var_img', 'var_b', 'var_f', 'var_diff', 'corr', 'shift']].median().round(3).to_string())
    print('\nper set (median over filter x SCA x axis):'); print(O.groupby('set')[['var_img', 'var_b', 'var_f', 'var_diff', 'corr', 'shift']].median().round(3).to_string())
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for S, c in zip(['L', 'M', 'Qv', 'P'], ['C2', 'C1', 'C0', 'C4']):
        o = O[O.set == S]
        axs[0].scatter(o.var_img, o.var_diff, s=6, color=c, label=S, alpha=0.6)
        axs[1].scatter(o.var_b, o.var_f, s=6, color=c, label=S, alpha=0.6)
        axs[2].scatter(o.shift, o.var_img, s=6, color=c, label=S, alpha=0.6)
    for a, (xl, yl) in zip(axs, (('common image x SCA constant var_img [mas^2]', 'scatter of bright-faint offset var_diff [mas^2]'),
                                  ('var of bright-half image mean (noise-sub) [mas^2]', 'var of faint-half image mean (noise-sub) [mas^2]'),
                                  ('mean faint - bright offset [mas]', 'var_img [mas^2]'))):
        a.set_xlabel(xl); a.set_ylabel(yl); a.axhline(0, color='k', lw=0.5); a.axvline(0, color='k', lw=0.5); a.legend()
        a.set_xscale('symlog', linthresh=0.05); a.set_yscale('symlog', linthresh=0.05)
    axs[1].plot([0, 20], [0, 20], 'k:', lw=0.8)
    fig.suptitle('j34f: per exposure x SCA constant in pass-1 residuals (no scaoff in the fit); one dot per set x filter x SCA x axis')
    fig.tight_layout(); fig.savefig(of, dpi=110); log(f'wrote {oc.name}, {of.name}')


if __name__ == '__main__':
    main()
