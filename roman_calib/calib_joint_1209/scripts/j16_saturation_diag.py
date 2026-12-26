"""j16 (calib_joint_1209, 12-10): is the Roman bright-end deficit saturation / non-linearity / jumps / brighter-fatter?  Read-only, catalogues only.

Inputs: the pinned M13 (set L) _cat.parquet of every L dataset in match/L_rows.parquet (roman_provenance.check_catalog first, hard error
otherwise); match/L_rows.parquet (our clean matched rows, jump flag); out/<tag>_rows.parquet (CAL in-sample residuals of the camera fit,
Gaia rows = residual against the d4k prior star; LABELLED in-sample).  No peak-pixel column exists in the catalogue, so the peak proxy is
the 1-px-scale core flux aper01_flux scaled per SCA x filter to the core flux at which 50% of PSF-fitted sources carry the SATURATED DQ
bit (image_flags & 2): f_sat = aper01 / aper01(50% SATURATED).  f_sat ~ 1 = saturated core; the onset of trends is read off in f_sat
and in magnitude.  All per SCA (never pooled); medians per 0.25-mag bin.

usage: j16_saturation_diag.py <tag> [--filters F146,F087,...]
Writes figs/satdiag_<tag>_<F>.png and gates/satdiag_<tag>_onset.csv (+ _persca.csv); never overwrites."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog
RUN = Path(__file__).resolve().parent.parent
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal/M13_L/mastDownload/Roman')
RAW = ['label', 'x_psf', 'y_psf', 'x_centroid', 'y_centroid', 'psf_flux', 'aper01_flux', 'aper02_flux', 'image_flags', 'warning_flags',
       'psf_flags', 'is_extended', 'fwhm', 'sharpness', 'psf_gof']
SAT, JUMP = 2, 4
T0 = time.time()


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), f'+{time.time() - T0:6.0f}s', *a, flush=True)


def binmed(m, v, lo=14.0, hi=24.0, w=0.25, nmin=15):
    e = np.arange(lo, hi + w, w); c = (e[:-1] + e[1:]) / 2; out = np.full(len(c), np.nan)
    i = np.digitize(m, e) - 1
    for k in range(len(c)):
        s = (i == k) & np.isfinite(v)
        if s.sum() >= nmin: out[k] = np.median(v[s])
    return c, out


def main():
    A = sys.argv; tag = A[1]
    filters = (A[A.index('--filters') + 1] if '--filters' in A else 'F146,F087').split(',')
    od = RUN / 'figs'; gd = RUN / 'gates'
    X = pd.read_parquet(RUN / 'match' / 'L_rows.parquet', columns=['dataset', 'src', 'det', 'mag', 'jump', 'key', 'expkey', 'x', 'y'])
    dss = sorted(X.dataset.unique())
    raws = []
    for i, ds in enumerate(dss):
        p = CAL / ds / f'{ds}_cat.parquet'
        check_catalog(str(p))
        R = pd.read_parquet(p, columns=RAW)
        R = R[(R.psf_flux > 0) & np.isfinite(R.x_psf) & (R.psf_flags == 0) & ~R.is_extended.astype(bool)]
        raws.append(R.assign(dataset=ds, det=int(ds.split('_wfi')[1][:2]), filt=ds.split('_')[-1].upper()))
        if i % 50 == 0: log(f'{i + 1}/{len(dss)} catalogues read')
    R = pd.concat(raws, ignore_index=True); del raws
    R['mag'] = -2.5 * np.log10(R.psf_flux) + 31.4
    R['core'] = R.aper01_flux / R.psf_flux
    R['sat'] = (R.image_flags.astype(np.int64) & SAT) > 0; R['jmp'] = (R.image_flags.astype(np.int64) & JUMP) > 0
    R['dcx'] = R.x_centroid - R.x_psf; R['dcy'] = R.y_centroid - R.y_psf
    # saturation core level per SCA x filter: aper01 at which 50% of sources are SATURATED-flagged (monotone interpolation in log aper01)
    lev = {}
    for (d, f), h in R.groupby(['det', 'filt']):
        la = np.log10(h.aper01_flux.clip(lower=1e-3)); e = np.linspace(la.quantile(0.5), la.max(), 60); c = (e[:-1] + e[1:]) / 2
        fr = np.array([h.sat[(la >= a) & (la < b)].mean() if ((la >= a) & (la < b)).sum() >= 5 else np.nan for a, b in zip(e[:-1], e[1:])])
        ok = np.isfinite(fr)
        k = np.where(ok & (fr >= 0.5))[0]
        lev[(d, f)] = 10 ** c[k[0]] if len(k) else np.nan
    R['fsat'] = R.aper01_flux / np.array([lev[(d, f)] for d, f in zip(R.det, R.filt)])
    # in-sample CAL residuals of the camera fit, joined to raw rows through match rows (dataset, src)
    Q = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['key', 'expkey', 'x', 'y', 'is_gaia', 'used', 'ex', 'ey', 'filt', 'mag'])
    Q = Q.merge(X[['key', 'expkey', 'x', 'y', 'dataset', 'src', 'jump']].drop_duplicates(subset=['key', 'expkey', 'x', 'y']), on=['key', 'expkey', 'x', 'y'], how='left')
    Q = Q.merge(R[['dataset', 'label', 'fsat', 'core', 'det']].rename(columns={'label': 'src'}), on=['dataset', 'src'], how='left')
    Q = Q.drop_duplicates(subset=['key', 'expkey', 'x', 'y'])
    log(f'raw {len(R):,} PSF-fit sources; residual rows joined {Q.dataset.notna().mean():.3f}')
    ons, per = [], []
    for f in filters:
        out = od / f'satdiag_{tag}_{f}.png'
        if out.exists(): print(f'{out} exists; skipped'); continue
        h = R[R.filt == f]; q = Q[(Q.filt == f) & Q.is_gaia & Q.used & Q.det.notna()]
        if h.empty: print(f'{f}: no rows'); continue
        fig, ax = plt.subplots(2, 4, figsize=(26, 11)); cm = plt.get_cmap('tab20')
        for d in range(1, 19):
            hd = h[h.det == d]
            if hd.empty: continue
            col = cm((d - 1) % 20); kw = dict(color=col, lw=0.9, label=f'WFI{d:02d}')
            m = hd.mag.to_numpy()
            for a, v in ((ax[0, 0], hd.sat.astype(float).to_numpy()), (ax[0, 1], hd.jmp.astype(float).to_numpy()), (ax[0, 2], hd.core.to_numpy()),
                         (ax[0, 3], hd.fwhm.to_numpy()), (ax[1, 0], hd.dcx.to_numpy()), (ax[1, 1], hd.dcy.to_numpy())):
                c, y = binmed(m, v) if a not in (ax[0, 0], ax[0, 1]) else binmed(m, v, nmin=5)
                if a in (ax[0, 0], ax[0, 1]):                      # fractions: mean, not median
                    e = np.arange(14, 24.25, 0.25); i = np.digitize(m, e) - 1
                    y = np.array([v[i == k].mean() if (i == k).sum() >= 5 else np.nan for k in range(len(c))])
                a.plot(c, y, **kw)
            qd = q[q.det == d]
            if len(qd):
                for a, comp in ((ax[1, 2], 'ex'), (ax[1, 3], 'ey')):
                    c, y = binmed(qd.mag.to_numpy(), qd[comp].to_numpy(), w=0.5, nmin=15); a.plot(c, y, **kw)
            # onset: first 0.25-mag bin (from faint to bright) where |median centroid - psf offset| > 0.02 px or core ratio drops 2% below its
            # faint (mag 19-21) level, or SATURATED fraction > 1%
            c, core = binmed(m, hd.core.to_numpy()); ref = np.nanmedian(core[(c > 19) & (c < 21)])
            _, dx = binmed(m, hd.dcx.to_numpy()); _, dy = binmed(m, hd.dcy.to_numpy())
            e = np.arange(14, 24.25, 0.25); i = np.digitize(m, e) - 1
            sf = np.array([hd.sat.to_numpy()[i == k].mean() if (i == k).sum() >= 5 else np.nan for k in range(len(c))])
            def onset(flag):
                k = np.where(flag & (c < 21))[0]
                return float(c[k].max()) if len(k) else np.nan
            fs_at = lambda mm: float(np.nanmedian(hd.fsat[(hd.mag > mm - 0.125) & (hd.mag < mm + 0.125)])) if np.isfinite(mm) else np.nan
            o_core = onset(core < ref * 0.98); o_cen = onset(np.hypot(dx, dy) > 0.02); o_sat = onset(sf > 0.01)
            ons.append(dict(filt=f, det=d, onset_core_mag=o_core, fsat_at_core=fs_at(o_core), onset_centroid_mag=o_cen, fsat_at_centroid=fs_at(o_cen),
                            onset_satflag1pct_mag=o_sat, sat_core_level_nJy=lev.get((d, f), np.nan)))
            b = qd[qd.mag < 18]
            per.append(dict(filt=f, det=d, n_bright=len(b), gaia_mean_ex_mag_lt18=b.ex.mean() if len(b) else np.nan, gaia_mean_ey_mag_lt18=b.ey.mean() if len(b) else np.nan,
                            gaia_mean_ex_19_21=qd[(qd.mag > 19) & (qd.mag < 21)].ex.mean(), gaia_mean_ey_19_21=qd[(qd.mag > 19) & (qd.mag < 21)].ey.mean(),
                            median_fsat_lt18=b.fsat.median() if len(b) else np.nan, jump_frac_lt18=b.jump.mean() if len(b) else np.nan,
                            jump_mean_ex=b[b.jump == True].ex.mean() if len(b) else np.nan, nojump_mean_ex=b[b.jump == False].ex.mean() if len(b) else np.nan,
                            jump_mean_ey=b[b.jump == True].ey.mean() if len(b) else np.nan, nojump_mean_ey=b[b.jump == False].ey.mean() if len(b) else np.nan))
        T = [('SATURATED-flag fraction (all PSF-fit, unflagged-psf sources)', None), ('JUMP_DET fraction', None), ('core ratio aper01 / psf_flux (median)', None),
             ('FWHM [px] (median)', None), ('centroid - psf, x [px] (median)', (-0.1, 0.1)), ('centroid - psf, y [px] (median)', (-0.1, 0.1)),
             (f'Gaia rows, IN-SAMPLE CAL residual x [mas] ({tag})', (-6, 6)), (f'Gaia rows, IN-SAMPLE CAL residual y [mas] ({tag})', (-6, 6))]
        for a, (t, yl) in zip(ax.ravel(), T):
            a.set_title(t, fontsize=10); a.set_xlabel('Roman mag (AB, psf_flux)'); a.grid(alpha=0.3); a.set_xlim(14, 23)
            if yl: a.set_ylim(*yl)
            a.axvline(18, color='0.6', ls=':'); a.axvline(20, color='0.6', ls=':')
        ax[1, 2].axhline(0, color='k', lw=0.5); ax[1, 3].axhline(0, color='k', lw=0.5)
        ax[0, 0].legend(fontsize=7, ncol=3)
        fig.suptitle(f'{f}: M13 (L) saturation / non-linearity / jump / brighter-fatter diagnostics per SCA (one line per SCA; never pooled); '
                     f'0.25-mag medians (residuals 0.5-mag), bins with n >= 15', fontsize=11)
        fig.tight_layout(); fig.savefig(out, dpi=95); plt.close(fig); print(out)
    for nm, L in (('onset', ons), ('persca', per)):
        p = gd / f'satdiag_{tag}_{nm}.csv'
        if not p.exists() and L: pd.DataFrame(L).to_csv(p, index=False); print(p)


if __name__ == '__main__':
    main()
