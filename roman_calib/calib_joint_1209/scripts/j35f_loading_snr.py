"""j35f (12-12, read-only, coordinator): which abscissa aligns the exposure-coherent offset loading h across filters: AB mag, first-read
instrumental mag m_read1, or per-row S/N = psf_flux / psf_flux_err (match/<S>_rows 'snr', from the catalogue, j05)?  Same held-out construction
as j35e (direction/amplitude from odd SCAs, profile on even SCAs, and reverse).  Alignment metrics per set x abscissa: sd over filters x splits of
the zero-crossing location (in units of the abscissa scaled to mag: log10 S/N x 2.5), and rms over the common range of the curves about their
across-filter median.  usage: j35f_loading_snr.py -> gates/faintoff_1212_loading_snr.csv, gates/faintoff_1212_align.csv, figs/faintoff_1212_loading_snr.png"""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RUN = Path(__file__).resolve().parent.parent
oc, oa, of = RUN / 'gates' / 'faintoff_1212_loading_snr.csv', RUN / 'gates' / 'faintoff_1212_align.csv', RUN / 'figs' / 'faintoff_1212_loading_snr.png'
for p in (oc, oa, of):
    if p.exists(): raise SystemExit(f'{p} exists')
R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'key', 'expkey', 'dataset', 'mag', 'm_read1', 'rpx', 'rpy'])
R = R[R.set.isin(['Qv', 'M'])].copy()
parts = []
for S, g in R.groupby('set'):
    M = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'snr'])
    X = g.merge(M, on=['key', 'expkey'], how='left', validate='one_to_one')
    if X.snr.isna().any(): raise SystemExit(f'{S}: {int(X.snr.isna().sum())} rows without snr (no fallback)')
    parts.append(X)
R = pd.concat(parts, ignore_index=True); R = R[R.snr > 0]
R['lsn'] = -2.5 * np.log10(R.snr)                                   # S/N on a magnitude-like scale (larger = fainter)
R['expo'] = R.dataset.str.replace(r'_wfi\d\d', '', regex=True)
R['rx'], R['ry'] = R.rpx * 110, R.rpy * 110; R['faint'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
res = []
for par in (0, 1):
    tr = R[R.det % 2 == par]; te = R[R.det % 2 != par].copy()
    D = tr.groupby(['set', 'filt', 'expo', 'faint'])[['rx', 'ry']].mean().unstack('faint')
    dx = D[('rx', True)] - D[('rx', False)]; dy = D[('ry', True)] - D[('ry', False)]; a = np.hypot(dx, dy)
    U = pd.DataFrame({'ux': dx / a, 'uy': dy / a, 'a': a}).reset_index()
    te = te.merge(U, on=['set', 'filt', 'expo'], how='inner')
    te['p'] = te.rx * te.ux + te.ry * te.uy; te['p'] -= te.groupby(['set', 'filt', 'expo', 'det']).p.transform('mean')
    for col, w in (('mag', 0.5), ('m_read1', 0.25), ('lsn', 0.25)):
        te['b'] = np.floor(te[col] / w) * w + w / 2
        g = te.groupby(['set', 'filt', 'b']).apply(lambda h: pd.Series({'h': np.sum(h.p * h.a) / np.sum(h.a * h.a), 'n': len(h)}), include_groups=False).reset_index()
        g['split'] = par; g['absc'] = col; res.append(g.rename(columns={'b': 'm'}))
H = pd.concat(res); H = H[H.n >= 200]; H.to_csv(oc, index=False)
al = []
for (S, col), h0 in H.groupby(['set', 'absc']):
    zc = []
    for (f, sp), h in h0.groupby(['filt', 'split']):
        h = h.sort_values('m'); s = np.sign(h.h.values); k = np.flatnonzero(np.diff(s) > 0)
        if len(k): i = k[0]; m0, m1, y0, y1 = h.m.values[i], h.m.values[i + 1], h.h.values[i], h.h.values[i + 1]; zc.append(m0 - y0 * (m1 - m0) / (y1 - y0))
    grid = np.arange(h0.m.min(), h0.m.max() + 1e-9, 0.25); C = []
    for (f, sp), h in h0.groupby(['filt', 'split']):
        h = h.sort_values('m'); C.append(np.where((grid >= h.m.min()) & (grid <= h.m.max()), np.interp(grid, h.m, h.h), np.nan))
    C = np.array(C); ok = np.sum(np.isfinite(C), 0) >= max(2, int(0.8 * len(C)))
    med = np.nanmedian(C[:, ok], 0); rms = float(np.sqrt(np.nanmean((C[:, ok] - med) ** 2))) if ok.any() else np.nan
    al.append(dict(set=S, abscissa=col, n_curves=len(C), zero_cross_mean=float(np.mean(zc)) if zc else np.nan, zero_cross_sd=float(np.std(zc)) if zc else np.nan,
                   rms_about_median=rms, common_range=f'{grid[ok].min():.2f}..{grid[ok].max():.2f}' if ok.any() else ''))
A = pd.DataFrame(al); A.to_csv(oa, index=False); pd.set_option('display.width', 200)
print('alignment of h across filters (smaller = better; zero-crossing in abscissa units, log S/N scaled x 2.5 to magnitudes):'); print(A.round(3).to_string())
print('\nzero-crossing S/N per filter (Qv, mean of splits):')
for (S, f), h0 in H[H.absc == 'lsn'].groupby(['set', 'filt']):
    zc = []
    for sp, h in h0.groupby('split'):
        h = h.sort_values('m'); s = np.sign(h.h.values); k = np.flatnonzero(np.diff(s) > 0)
        if len(k): i = k[0]; zc.append(h.m.values[i] - h.h.values[i] * (h.m.values[i + 1] - h.m.values[i]) / (h.h.values[i + 1] - h.h.values[i]))
    if zc: print(f'  {S} {f}: S/N at crossing {10 ** (-np.mean(zc) / 2.5):.0f}')
fig, axs = plt.subplots(2, 3, figsize=(20, 9))
fl = sorted(H.filt.unique())
for i, S in enumerate(['Qv', 'M']):
    for j, (col, lab) in enumerate((('mag', 'AB mag'), ('m_read1', 'first-read inst mag'), ('lsn', '-2.5 log10(S/N)  [S/N = psf_flux / psf_flux_err]'))):
        a = axs[i, j]
        for (f, sp), h in H[(H.set == S) & (H.absc == col)].groupby(['filt', 'split']):
            h = h.sort_values('m'); a.plot(h.m, h.h, '-' if sp == 0 else '--', lw=0.9, color=f'C{fl.index(f)}', label=f if sp == 0 else None)
        r = A[(A.set == S) & (A.abscissa == col)].iloc[0]
        a.axhline(0, color='k', lw=0.5); a.set_xlabel(lab); a.set_title(f'{S}: zero-crossing sd {r.zero_cross_sd:.2f}, rms about median {r.rms_about_median:.3f}', fontsize=9)
        if j == 0: a.set_ylabel('h: projected residual per mas of held-out faint-bright offset')
        a.legend(fontsize=7)
        if col == 'lsn':
            sec = a.secondary_xaxis('top', functions=(lambda v: 10 ** (-v / 2.5), lambda s: -2.5 * np.log10(np.clip(s, 1e-3, None)))); sec.set_xlabel('S/N', fontsize=8)
fig.suptitle('j35f: exposure-coherent offset loading h vs three abscissae (held-out SCA halves; solid odd->even, dashed even->odd)', fontsize=10)
fig.tight_layout(); fig.savefig(of, dpi=78); print(of)
