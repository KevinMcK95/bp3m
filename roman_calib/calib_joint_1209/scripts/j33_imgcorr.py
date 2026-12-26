"""j33 (12-12, read-only diagnostic; coordinator request after j31): is the set-L (M13) absolute excess at the reference level (~4-5 mas^2 over
1211d_p2) correlated WITHIN an exposure (image-level / spatially correlated) rather than per row?  Same analysis for M, Qv, P.
Rows: out/<rows tag>_rows.parquet, used Roman-only ("self") rows at the reference level cut+1.5 <= mag < cut+2.5 (as j31's reference), residual
rp = star-mean - Roman in detector px (x 110 -> mas); model variance V from the /5 error model (jerr_v3.var_pix).
 1. image level, per set x SCA x filter x axis (image = expkey x SCA, n >= 10 rows): var of the image means [mas^2] minus mean(V_row/n), i.e.
    the image-level variance component s2_img; the per-row excess (median r^2/0.455 - median V); and the within-image excess after
    subtracting each image's mean.
 2. intra-image residual correlation vs separation, per set x SCA (filters pooled within an SCA; <= 120 images x 600 rows per set x SCA):
    xi(r) = mean(r_i r_j) over pairs in the same image [mas^2], for raw and image-mean-subtracted residuals, detector x and y, separation bins
    in detector px.
 3. provenance per set from the catalogue metadata (roman_provenance.check_catalog first): software / CRDS / reference files (epsf, distortion,
    flat, linearity, saturation, dark), MA table, exposure time, dither patterns, visit type, data_problem / engineering_quality / truncated,
    pointing source, file dates.  No jitter keyword exists in these L2 catalogues (reported as such).
usage: j33_imgcorr.py <rows tag> <errmodel /5>
Writes gates/imgcorr_1212_{image,xi,prov}.csv, figs/imgcorr_1212_{image,xi_<set>}.png (never overwrites).  No model change."""
import sys, time, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
import jerr_v3 as jerr
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
TAG = 'imgcorr_1212'; PXMAS = 110.0; MAD = 0.45494; NIMG = 10; SETS = ('L', 'M', 'Qv', 'P'); SETC = {'L': 'C2', 'M': 'C1', 'Qv': 'C0', 'P': 'C4'}
RB = np.array([0, 25, 50, 100, 200, 400, 800, 1600, 4200])
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
rng = np.random.default_rng(1212)


def main():
    tag, emp = sys.argv[1], sys.argv[2]
    outs = {k: RUN / 'gates' / f'{TAG}_{k}.csv' for k in ('image', 'xi', 'prov')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    EM = jerr.load(RUN / emp); cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['expkey', 'set', 'det', 'filt', 'x', 'y', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    c = R.filt.map(cut)
    R = R[R.used & ~R.is_gaia & (R.mag >= c + 1.5) & (R.mag < c + 2.5)].reset_index(drop=True)
    vp = jerr.var_pix(EM, R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    for i, a in enumerate('xy'):
        R[f'r{a}'] = R[f'rp{a}'] * PXMAS; R[f'V{a}'] = vp[:, i] * PXMAS ** 2
    log(f'{len(R):,} Roman-only reference-level rows; per set {R.groupby("set").size().to_dict()}')
    # ---- 1. image level
    im = []
    for (S, d, f), h in R.groupby(['set', 'det', 'filt']):
        g = h.groupby('expkey'); n = g.size(); ok = n[n >= NIMG].index
        if len(ok) < 3: continue
        hh = h[h.expkey.isin(ok)]
        for a in 'xy':
            gm = hh.groupby('expkey')[f'r{a}'].mean(); gn = hh.groupby('expkey').size(); gv = hh.groupby('expkey')[f'V{a}'].mean()
            # expected var of an image mean from per-row scatter (robust within-image scatter) and from the model
            within = hh[f'r{a}'] - hh.expkey.map(gm)
            s2w = float(np.median(within ** 2) / MAD)
            s2_img = float(np.var(gm, ddof=1) - np.mean(s2w / gn))
            r2 = hh[f'r{a}'].to_numpy() ** 2
            im.append(dict(set=S, det=d, filt=f, axis=a, n_img=len(ok), n_rows=len(hh), rows_per_img=float(gn.median()),
                           excess_row=float(np.median(r2) / MAD - np.median(hh[f'V{a}'])), excess_within=float(s2w - np.median(hh[f'V{a}'])),
                           s2_img=s2_img, sd_img_means=float(np.std(gm, ddof=1)), V_med=float(np.median(hh[f'V{a}']))))
    IM = pd.DataFrame(im); IM.to_csv(outs['image'], index=False)
    print('\n1. image-level decomposition [mas^2], per set x axis, median over SCA x filter cells [p10..p90 of s2_img]; per-cell values in the csv:')
    T = IM.groupby(['set', 'axis']).agg(cells=('s2_img', 'size'), excess_row=('excess_row', 'median'), excess_within=('excess_within', 'median'),
                                        s2_img=('s2_img', 'median'), s2_img_p10=('s2_img', lambda v: v.quantile(.1)), s2_img_p90=('s2_img', lambda v: v.quantile(.9)),
                                        V_med=('V_med', 'median'), rows_per_img=('rows_per_img', 'median')).round(2)
    print(T.to_string())
    print('\n   per SCA (median over filters), s2_img x / y [mas^2]:')
    print(IM.groupby(['set', 'det', 'axis']).s2_img.median().round(2).unstack(['set', 'axis']).to_string())
    # ---- 2. intra-image correlation vs separation
    xi = []
    for (S, d), h in R.groupby(['set', 'det']):
        imgs = [g for _, g in h.groupby('expkey') if len(g) >= 20]
        if not imgs: continue
        if len(imgs) > 120: imgs = [imgs[i] for i in rng.choice(len(imgs), 120, replace=False)]
        acc = {(m, a): [np.zeros(len(RB) - 1), np.zeros(len(RB) - 1)] for m in ('raw', 'demean') for a in 'xy'}
        for g in imgs:
            if len(g) > 600: g = g.iloc[rng.choice(len(g), 600, replace=False)]
            xy = g[['x', 'y']].to_numpy(float); iu = np.triu_indices(len(g), 1)
            sep = np.hypot(*(xy[iu[0]] - xy[iu[1]]).T); b = np.digitize(sep, RB) - 1; okb = (b >= 0) & (b < len(RB) - 1)
            for a in 'xy':
                v = g[f'r{a}'].to_numpy()
                for m, vv in (('raw', v), ('demean', v - v.mean())):
                    p = vv[iu[0]] * vv[iu[1]]
                    acc[(m, a)][0] += np.bincount(b[okb], weights=p[okb], minlength=len(RB) - 1)
                    acc[(m, a)][1] += np.bincount(b[okb], minlength=len(RB) - 1)
        for (m, a), (s, n) in acc.items():
            for k in range(len(RB) - 1):
                if n[k] > 0: xi.append(dict(set=S, det=d, mode=m, axis=a, r_lo=RB[k], r_hi=RB[k + 1], n_pairs=int(n[k]), xi_mas2=float(s[k] / n[k]), n_img=len(imgs)))
    XI = pd.DataFrame(xi); XI.to_csv(outs['xi'], index=False)
    print('\n2. intra-image xi(r) [mas^2], raw residuals, median over SCAs, per set x axis x separation bin [px]:')
    print(XI[XI['mode'] == 'raw'].groupby(['set', 'axis', 'r_lo']).xi_mas2.median().round(2).unstack('r_lo').to_string())
    print('   image-mean-subtracted:')
    print(XI[XI['mode'] == 'demean'].groupby(['set', 'axis', 'r_lo']).xi_mas2.median().round(2).unstack('r_lo').to_string())
    # ---- 3. provenance
    pv = []
    keys = {'sdf': 'sdf_software_version', 'calver': 'calibration_software_version', 'crds_ctx': 'ref_file.crds.context', 'epsf': 'ref_file.epsf',
            'distortion': 'ref_file.distortion', 'flat': 'ref_file.flat', 'linearity': 'ref_file.linearity', 'saturation': 'ref_file.saturation',
            'dark': 'ref_file.dark', 'ma': 'exposure.ma_table_name', 'texp': 'exposure.exposure_time', 'dither_p': 'visit.dither.primary_name',
            'dither_s': 'visit.dither.subpixel_name', 'visit_type': 'visit.type', 'program': 'observation.program', 'data_problem': 'exposure.data_problem',
            'eng_quality': 'exposure.engineering_quality', 'truncated': 'exposure.truncated', 'pointing_src': 'pointing.pointing_engineering_source',
            'defocus': 'visit.wfi_acm_z_defocus_size', 'file_date': 'file_date', 'image_date': 'image.file_date'}
    import pyarrow.parquet as pq
    for S in SETS:
        ps = sorted((CAL / CATDIR[S] / 'mastDownload' / 'Roman').glob('*/*_cat.parquet'))
        for p in ps:
            check_catalog(p)
            md = {k.decode(): v.decode() for k, v in pq.ParquetFile(p).schema_arrow.metadata.items() if k.startswith(b'roman.meta.')}
            jit = [k for k in md if re.search('jitter|guide|fgs', k, re.I)]
            rec = dict(set=S, file=p.name, n_jitter_keys=len(jit))
            for k, mk in keys.items(): rec[k] = md.get('roman.meta.' + mk, '')
            pv.append(rec)
        log(f'provenance {S}: {len(ps)} catalogues')
    PV = pd.DataFrame(pv); PV.to_csv(outs['prov'], index=False)
    print('\n3. provenance per set (value: count of catalogues):')
    for k in list(keys) + ['n_jitter_keys']:
        if k in ('file_date', 'image_date'):
            print(f'  {k}: ' + '; '.join(f'{S} {PV[PV.set == S][k].min()[:10]}..{PV[PV.set == S][k].max()[:10]}' for S in SETS if (PV.set == S).any())); continue
        print(f'  {k}: ' + ' | '.join(f'{S} ' + ', '.join(f'{v}:{n}' for v, n in PV[PV.set == S][k].astype(str).value_counts().head(6).items()) for S in SETS if (PV.set == S).any()))
    figs(IM, XI)


def figs(IM, XI):
    fo = RUN / 'figs' / f'{TAG}_image.png'
    if not fo.exists():
        fig, ax = plt.subplots(2, 3, figsize=(22, 10), sharex=True)
        for i, a in enumerate('xy'):
            for j, (col, lab) in enumerate((('s2_img', 'image-level variance s2_img [mas^2]'), ('excess_row', 'per-row excess (r^2 - V) [mas^2]'),
                                            ('excess_within', 'within-image excess (image mean removed) [mas^2]'))):
                A = ax[i, j]
                for k, S in enumerate(SETS):
                    h = IM[(IM.set == S) & (IM.axis == a)]
                    A.scatter(h.det + (k - 1.5) * 0.18, h[col], s=7, color=SETC[S], label=S, alpha=0.7)
                A.axhline(0, color='0.5', lw=0.6); A.set_ylim(-3, 12); A.set_title(f'detector {a}: {lab}'); A.set_xlabel('SCA (one dot per filter)')
        ax[0, 0].legend()
        fig.suptitle('j33: reference-level (cut+1.5..cut+2.5) Roman-only residuals over 1211d_p2, per set x SCA x filter: image-level vs per-row vs within-image excess', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    for S in SETS:
        fo = RUN / 'figs' / f'{TAG}_xi_{S}.png'
        if fo.exists() or not (XI.set == S).any(): continue
        fig, ax = plt.subplots(3, 6, figsize=(26, 12), sharex=True, sharey=True)
        for i, A in enumerate(ax.flat):
            d = i + 1
            for (m, a), ls, c in ((('raw', 'x'), '-', 'C0'), (('raw', 'y'), '-', 'C1'), (('demean', 'x'), '--', 'C0'), (('demean', 'y'), '--', 'C1')):
                h = XI[(XI.set == S) & (XI.det == d) & (XI['mode'] == m) & (XI.axis == a)]
                if len(h): A.plot(np.sqrt(h.r_lo.clip(lower=10) * h.r_hi), h.xi_mas2, ls=ls, color=c, marker='o', ms=2, label=f'{m} {a}')
            A.set_xscale('log'); A.axhline(0, color='0.5', lw=0.6); A.set_title(f'{S} WFI{d:02d}'); A.set_ylim(-2, 8)
            if i >= 12: A.set_xlabel('separation [detector px]')
            if i % 6 == 0: A.set_ylabel('xi = <r_i r_j> same image [mas^2]')
        ax.flat[0].legend(fontsize=7)
        fig.suptitle(f'j33 set {S}: intra-image residual correlation vs separation per SCA (solid raw, dashed image-mean removed; blue x, orange y)', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
