"""j30 (12-12, cinfo_1212, read-only diagnostic; coordinator request): does the per-row raw pipeline variance C carry information WITHIN a
0.5-mag bin, or only its bin median?  And what drives the faint-end C turnover and the colourless 19-21 mag C bumps?
Rows: out/<tag>_rows.parquet (pass-1 camera fit full_1211c1), Roman-only used rows (the rows j29 fitted); leverage-corrected detector-pixel
residuals rpx, rpy; C = x_err^2, y_err^2 (pipeline x_psf_err / y_psf_err).  Per SCA x filter x colour class x axis x 0.5-mag bin, never pooled.
(1) Bins with n >= NMIN: rows split into terciles of their own C; per tercile robust s2 = median(r^2)/0.45494, median C, s2/C, n; the slope of
    log s2 on log C over the three terciles (OLS), its error from the tercile s2 errors (sd(log s2) ~ 1.66/sqrt(n_t)), and the slope the
    v3_1211d p2 model would predict (same OLS on log V_model at the tercile median C: = k^2 C/(k^2 C + f^2) locally).  Slope ~1: per-row C
    informative; ~0: C is noise around a smooth function of magnitude.
(2) Drivers: rows joined (match rows key, expkey -> dataset, src; roman_provenance.check_catalog on every catalogue) to catalogue columns
    psf_flux, psf_flux_err, psf_gof, psf_flags, image_flags, warning_flags, aper_bkg_flux (local sky), nn_distance, segment_area,
    is_extended, fwhm, x_psf_err; exposure time from extract/<set>_hdr.parquet; set (L / M / Qv / P).  Per cell x bin: medians / fractions,
    the ratio x_err / (fwhm / SNR_psf) (theoretical centroid-error scaling), and the Spearman correlation of C with each driver.
Outputs (never overwritten): gates/cinfo_1212_{terciles,slopes,drivers,setmix}.csv, figs/cinfo_1212_slope_<filt>.png, figs/cinfo_1212_drivers_<filt>.png.
usage: j30_cinfo.py <rows tag> <errmodel /5 json>"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v3 as jerr
sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent
TAG = 'cinfo_1212'; MAD = 0.45494; NMIN = 200; PXMAS = 110.0
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
HDR = {'L': 'L', 'M': 'M', 'Qv': 'Q', 'P': 'P'}
CATCOLS = ['label', 'psf_flux', 'psf_flux_err', 'psf_gof', 'psf_flags', 'image_flags', 'warning_flags', 'aper_bkg_flux', 'nn_distance',
           'segment_area', 'is_extended', 'fwhm', 'x_psf_err', 'y_psf_err']
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def join_catalogue(R):
    parts = []
    for S, g in R.groupby('set'):
        M = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'dataset', 'src'])
        X = g.merge(M, on=['key', 'expkey'], how='left', validate='one_to_one')
        if X.dataset.isna().any(): raise SystemExit(f'{S}: {int(X.dataset.isna().sum())} rows without a match row (no fallback)')
        cats = []; need = X.groupby('dataset').src.apply(lambda v: set(v.astype(np.int64)))
        for i, ds in enumerate(sorted(X.dataset.unique())):
            p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
            C = pd.read_parquet(p, columns=CATCOLS); C = C[C.label.astype(np.int64).isin(need[ds])]; C['dataset'] = ds; cats.append(C)
            if i % 500 == 0: log(f'{S}: catalogues {i + 1}/{X.dataset.nunique()}')
        C = pd.concat(cats, ignore_index=True).rename(columns={'label': 'src'})
        X = X.merge(C, on=['dataset', 'src'], how='left', validate='many_to_one')
        if X.psf_flux.isna().all(): raise SystemExit(f'{S}: catalogue join failed')
        H = pd.read_parquet(RUN / 'extract' / f'{HDR[S]}_hdr.parquet', columns=['dataset', 'exptime'])
        X = X.merge(H.drop_duplicates('dataset'), on='dataset', how='left', validate='many_to_one')
        parts.append(X); log(f'{S}: joined {len(X):,} rows; x_err vs x_psf_err max |d| {np.nanmax(np.abs(X.x_err - X.x_psf_err)):.2e} px')
    return pd.concat(parts, ignore_index=True)


def ols_slope(lx, ly, w=None):
    lx, ly = np.asarray(lx, float), np.asarray(ly, float); w = np.ones_like(lx) if w is None else np.asarray(w, float)
    mx = np.sum(w * lx) / w.sum(); my = np.sum(w * ly) / w.sum(); sxx = np.sum(w * (lx - mx) ** 2)
    return np.sum(w * (lx - mx) * (ly - my)) / sxx if sxx > 0 else np.nan, sxx


def main():
    tag, emp = sys.argv[1], sys.argv[2]
    outs = {k: RUN / 'gates' / f'{TAG}_{k}.csv' for k in ('terciles', 'slopes', 'drivers', 'setmix')}
    if any(o.exists() for o in outs.values()): raise SystemExit('cinfo outputs exist')
    EM = jerr.load(RUN / emp); cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['key', 'expkey', 'set', 'det', 'filt', 'mag', 'col', 'snr', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used & ~R.is_gaia].drop(columns=['used', 'is_gaia']).reset_index(drop=True)
    R['cls'] = jerr.cls_of(R.col); R['mb'] = np.floor(R.mag * 2) / 2; R['mc'] = R.mb + 0.25
    log(f'{tag}: {len(R):,} Roman-only used rows')
    R = join_catalogue(R)
    R['snr_psf'] = R.psf_flux / R.psf_flux_err; R['rho'] = R.x_err / (R.fwhm / R.snr_psf)
    R['flagged'] = (R.psf_flags.fillna(0).astype(np.int64) != 0)
    T, S, D, SM = [], [], [], []
    for (d, f, q), ii in R.groupby(['det', 'filt', 'cls']).indices.items():
        G = R.iloc[ii]
        for a in ('x', 'y'):
            c = EM['cells'][f'WFI{int(d):02d}|{f}|{q}'][a]
            for mb, h in G.groupby('mb'):
                if len(h) < NMIN: continue
                Cv = h[f'{a}_err'].to_numpy() ** 2; r2 = h[f'rp{a}'].to_numpy() ** 2
                qs = np.quantile(Cv, [1 / 3, 2 / 3]); tt = np.digitize(Cv, qs)
                rows = []
                for t in range(3):
                    m = tt == t; n = int(m.sum())
                    if n < 20: continue
                    s2 = float(np.median(r2[m]) / MAD); Cm = float(np.median(Cv[m])); V = float(jerr.k_of_m(mb + 0.25, c['knots'], c['k']) ** 2 * Cm + c['floor_px'] ** 2)
                    rows.append(dict(det=int(d), filt=f, cls=q, axis=a, mb=mb, mc=mb + 0.25, tercile=t, n=n, s2_mas2=s2 * PXMAS ** 2, C_mas2=Cm * PXMAS ** 2, s2_over_C=s2 / Cm, V_model_mas2=V * PXMAS ** 2))
                if len(rows) < 3: continue
                T += rows; tb = pd.DataFrame(rows)
                w = tb.n.to_numpy() / 1.66 ** 2                          # 1 / var(log s2) ~ n / 1.66^2
                sl, sxx = ols_slope(np.log(tb.C_mas2), np.log(tb.s2_mas2), w); slm, _ = ols_slope(np.log(tb.C_mas2), np.log(tb.V_model_mas2), w)
                S.append(dict(det=int(d), filt=f, cls=q, axis=a, mb=mb, mc=mb + 0.25, n=len(h), slope=sl,
                              slope_err_approx=float(1.66 * np.sqrt(3 / len(h)) / np.sqrt(np.sum((np.log(tb.C_mas2) - np.log(tb.C_mas2).mean()) ** 2))),
                              slope_model=slm, C_range_dex=float(np.log10(tb.C_mas2.max() / tb.C_mas2.min())), near_cut=bool(mb + 0.25 < cut[f] + 1.0)))
            # drivers per bin (axis-independent except C): once per cell, on axis x and y C
            for mb, h in G.groupby('mb'):
                if len(h) < NMIN: continue
                rec = dict(det=int(d), filt=f, cls=q, mb=mb, mc=mb + 0.25, n=len(h),
                           C_x_mas2=float(np.median(h.x_err ** 2)) * PXMAS ** 2, C_y_mas2=float(np.median(h.y_err ** 2)) * PXMAS ** 2,
                           snr_psf=float(h.snr_psf.median()), snr_row=float(h.snr.median()), fwhm=float(h.fwhm.median()), rho=float(h.rho.median()),
                           psf_gof=float(h.psf_gof.median()), sky=float(h.aper_bkg_flux.median()), nn_dist=float(h.nn_distance.median()),
                           seg_area=float(h.segment_area.median()), frac_psf_flagged=float(h.flagged.mean()), frac_extended=float(h.is_extended.astype(float).mean()),
                           frac_warn=float((h.warning_flags.fillna(0).astype(np.int64) != 0).mean()), frac_imgflag=float((h.image_flags.fillna(0).astype(np.int64) != 0).mean()),
                           exptime_med=float(h.exptime.median()), n_exptime=int(h.exptime.round(1).nunique()),
                           **{f'frac_set_{s_}': float((h.set == s_).mean()) for s_ in ('L', 'M', 'Qv', 'P')})
                Cx = h.x_err.to_numpy() ** 2
                for col in ('snr_psf', 'fwhm', 'psf_gof', 'aper_bkg_flux', 'nn_distance', 'segment_area', 'exptime', 'mag'):
                    v = h[col].to_numpy(float); ok = np.isfinite(v)
                    rec[f'rho_C_{col}'] = float(pd.Series(Cx[ok]).rank().corr(pd.Series(v[ok]).rank())) if ok.sum() > 20 else np.nan
                D.append(rec)
                for (s_, et), hh in h.groupby(['set', h.exptime.round(1)]):
                    if len(hh) < 30: continue
                    for a in ('x', 'y'):
                        s2 = float(np.median(hh[f'rp{a}'] ** 2) / MAD); Cm = float(np.median(hh[f'{a}_err'] ** 2))
                        SM.append(dict(det=int(d), filt=f, cls=q, axis=a, mb=mb, mc=mb + 0.25, set=s_, exptime=et, n=len(hh), s2_mas2=s2 * PXMAS ** 2, C_mas2=Cm * PXMAS ** 2, s2_over_C=s2 / Cm))
        log(f'cell WFI{int(d):02d}|{f}|{q} done')
    T, S, D, SM = (pd.DataFrame(x) for x in (T, S, D, SM))
    for k, v in zip(('terciles', 'slopes', 'drivers', 'setmix'), (T, S, D, SM)): v.to_csv(outs[k], index=False)
    log('wrote ' + ', '.join(str(o) for o in outs.values()))
    figs(S, D, cut)


def figs(S, D, cut):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fd = RUN / 'figs'
    for f in sorted(S.filt.unique()):
        fo = fd / f'{TAG}_slope_{f}.png'
        if not fo.exists():
            fig, ax = plt.subplots(2, 2, figsize=(18, 11), sharex=True, sharey=True)
            for i, q in enumerate(('col', 'nocol')):
                for j, a in enumerate(('x', 'y')):
                    A_ = ax[i, j]; A_.axhline(1, color='0.6'); A_.axhline(0, color='0.6'); A_.axvspan(cut[f] - 0.3, cut[f] + 1, color='orange', alpha=0.12); A_.axvspan(23.5, 26, color='0.5', alpha=0.08)
                    for d in range(1, 19):
                        s = S[(S.filt == f) & (S.cls == q) & (S.axis == a) & (S.det == d)].sort_values('mc')
                        if len(s): A_.plot(s.mc, s.slope, '-', lw=0.8, color=plt.cm.tab20(d - 1), label=f'WFI{d:02d}')
                    m = S[(S.filt == f) & (S.cls == q) & (S.axis == a)].groupby('mc').slope_model.median()
                    if len(m): A_.plot(m.index, m.values, 'k--', lw=2, label='model-predicted (median over SCAs)')
                    A_.set_title(f'{f} {q} {a}: slope of log s2_rob on log C across C terciles within each 0.5-mag bin (n >= {NMIN})')
                    A_.set_ylim(-1, 2.5)
                    if i == 1: A_.set_xlabel('Roman mag (AB)')
                    if j == 0: A_.set_ylabel('d log s2 / d log C')
            ax[0, 0].legend(fontsize=6, ncol=3)
            fig.suptitle(f'{TAG} {f}: does per-row raw C carry information within a bin? 1 = s2 tracks C; 0 = C uninformative.  Per SCA lines (never pooled); '
                         'dashed = slope the 1211d_p2 model predicts (k^2 C / (k^2 C + f^2)); orange = within 1 mag of the bright cut; grey = m > 23.5', fontsize=11)
            fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
        fo = fd / f'{TAG}_drivers_{f}.png'
        if not fo.exists():
            cols = [('C_x_mas2', 'median C_x [mas^2]', True), ('rho', 'x_err / (fwhm / SNR_psf)', False), ('snr_psf', 'median SNR (psf_flux/err)', True),
                    ('exptime_med', 'median exptime [s]', False), ('frac_set_Qv', 'fraction Qv rows', False), ('frac_psf_flagged', 'fraction psf_flags != 0', False),
                    ('nn_dist', 'median nn_distance [px]', False), ('sky', 'median aper_bkg_flux', False), ('psf_gof', 'median psf_gof', False)]
            fig, ax = plt.subplots(2, len(cols), figsize=(4 * len(cols), 8), sharex=True)
            for i, q in enumerate(('col', 'nocol')):
                for j, (c, lab, lg) in enumerate(cols):
                    A_ = ax[i, j]
                    for d in range(1, 19):
                        s = D[(D.filt == f) & (D.cls == q) & (D.det == d)].sort_values('mc')
                        if len(s): A_.plot(s.mc, s[c], '-', lw=0.8, color=plt.cm.tab20(d - 1))
                    if lg: A_.set_yscale('log')
                    A_.set_title(f'{q}: {lab}', fontsize=9); A_.axvspan(23.5, 26, color='0.5', alpha=0.08)
                    if i == 1: A_.set_xlabel('Roman mag')
            fig.suptitle(f'{TAG} {f}: what drives raw C vs magnitude (per SCA lines, never pooled; Roman-only used rows of full_1211c1)', fontsize=11)
            fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
