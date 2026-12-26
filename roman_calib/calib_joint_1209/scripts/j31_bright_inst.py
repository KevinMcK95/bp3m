"""j31 (12-12, brightinst_1212, read-only diagnostic; coordinator add-on): the bright-end variance excess over the v3_1211d p2 error model
(robust 3-knot, gates/errmodel_1211d_p2.json) binned in INSTRUMENTAL magnitude, within 2 mag of each filter's bright cut, per SCA x filter x
colour class x axis (never pooled).  Do the filters line up in instrumental magnitude (a shared break -> saturation / non-linearity)?
Rows: out/<tag>_rows.parquet (pass-1 camera fit full_1211c1), Roman-only used rows with AB mag < cut + 2; leverage-corrected detector-pixel
residuals.  Catalogue join (match rows -> dataset, src; roman_provenance.check_catalog): psf_flux, aper01_flux [nJy]; per-catalogue metadata
roman.meta.photometry.conversion_megajanskys (MJy/sr per DN/s), pixel_area [sr], exposure.exposure_time, exposure.frame_time,
exposure.ma_table_name, read_pattern of resultant 0.
  rate [DN/s] = flux_nJy 1e-9 / (conversion_megajanskys 1e6 pixel_area)
  m_tot   = -2.5 log10(rate x exposure_time)       total counts of the exposure (DN)
  m_read1 = -2.5 log10(rate x frame_time x r0)     counts in the first resultant (r0 = last read index of resultant 0): up-the-ramp
  m_cen1  = same with aper01_flux (r = 0.1" ~ 0.92 px, ~35 % EE): central-pixel proxy of the first resultant (no peak column exists)
Per cell x axis x 0.25-mag bin of each scale: n, robust s2 = median(r^2)/0.45494, median model V, excess = s2 - V [mas^2], rz2 = median(r^2/V)/0.455.
Per cell x SET (the error model is pooled over sets; the field-level offset of each set is removed with its own reference level at AB cut+1.5..cut+2:
dex = excess - ref, rz2_rel = rz2 / ref_rz2).  Break per cell x set x axis x scale: scanning from faint to bright, the faint edge of the first bin (n >= 20) with dex > 0.25 mas^2 AND rz2_rel > 1.2
whose next brighter populated bin also qualifies (NaN = none).  Spread of the break across filters per scale (median over SCAs per filter).
satres: SATURATED 50 % onset per set x SCA x filter from gates/satres_1211_rows_<set>.parquet (held-out Gaia rows, image_flags & 2), converted to
each instrumental scale with the median per-row offset (AB - m_scale) of that set x filter in the join.
usage: j31_bright_inst.py <rows tag> <errmodel /5 json> [--satres L,M,Qv]
Per-row crowding candidates (coordinator 12-12): catalogue nn_distance [arcsec], psf_gof, nb6 / nb12 / nb24 = catalogue sources within 6 / 12 / 24 px
(KD-tree on all catalogue x_psf, y_psf, self excluded); gates/brightinst_1212_rows.parquet and gates/brightinst_1212_crowding.csv (excess by nn_distance / nb24 / psf_gof tercile).
Writes gates/brightinst_1212_{bins,breaks,by_filter,offsets}.csv and figs/brightinst_1212_{excess,breaks}.png (never overwrites)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v3 as jerr
sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog
from scipy.spatial import cKDTree

RUN = Path(__file__).resolve().parent.parent
TAG = 'brightinst_1212'; MAD = 0.45494; PXMAS = 110.0; W = 0.25; NB = 20
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
SCALES = ('mag', 'm_tot', 'm_read1', 'm_cen1')
RNB = (6.0, 12.0, 24.0)                # neighbour-count radii [px] (coordinator 12-12: per-row local-crowding candidates)
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def meta(p):
    import pyarrow.parquet as pq
    md = {k.decode(): v.decode() for k, v in pq.ParquetFile(p).schema_arrow.metadata.items() if k.startswith(b'roman.meta.')}
    r0 = [int(v) for k, v in md.items() if k.startswith('roman.meta.exposure.read_pattern.0.')]
    return dict(conv=float(md['roman.meta.photometry.conversion_megajanskys']), pixar=float(md['roman.meta.photometry.pixel_area']),
                texp=float(md['roman.meta.exposure.exposure_time']), tframe=float(md['roman.meta.exposure.frame_time']),
                r0=max(r0) if r0 else np.nan, ma=md.get('roman.meta.exposure.ma_table_name', ''))


def main():
    A = sys.argv; tag, emp = A[1], A[2]
    outs = {k: RUN / 'gates' / f'{TAG}_{k}.csv' for k in ('bins', 'breaks', 'by_filter', 'offsets')}
    if any(o.exists() for o in outs.values()): raise SystemExit('outputs exist')
    EM = jerr.load(RUN / emp); cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['key', 'expkey', 'set', 'det', 'filt', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used & ~R.is_gaia & (R.mag < R.filt.map(cut) + 2.0)].reset_index(drop=True)
    log(f'{tag}: {len(R):,} Roman-only used rows within 2 mag of the bright cut')
    parts = []
    for S, g in R.groupby('set'):
        M = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'dataset', 'src'])
        X = g.merge(M, on=['key', 'expkey'], how='left', validate='one_to_one')
        if X.dataset.isna().any(): raise SystemExit(f'{S}: rows without match (no fallback)')
        need = X.groupby('dataset').src.apply(lambda v: set(v.astype(np.int64))); cats = []
        for ds in sorted(need.index):
            p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
            C = pd.read_parquet(p, columns=['label', 'psf_flux', 'aper01_flux', 'x_psf', 'y_psf', 'nn_distance', 'psf_gof'])
            ok = np.isfinite(C.x_psf.to_numpy()) & np.isfinite(C.y_psf.to_numpy()); tree = cKDTree(np.c_[C.x_psf.to_numpy()[ok], C.y_psf.to_numpy()[ok]])
            C = C[C.label.astype(np.int64).isin(need[ds])].copy()
            xy = np.c_[C.x_psf.to_numpy(), C.y_psf.to_numpy()]
            for rr in RNB: C[f'nb{rr:g}'] = np.array([len(v) - 1 for v in tree.query_ball_point(xy, rr)])   # catalogue neighbours within rr px (self excluded)
            for k, v in meta(p).items(): C[k] = v
            C['dataset'] = ds; cats.append(C)
        C = pd.concat(cats, ignore_index=True).rename(columns={'label': 'src'})
        X = X.merge(C, on=['dataset', 'src'], how='left', validate='many_to_one')
        if X.psf_flux.isna().any(): raise SystemExit(f'{S}: {int(X.psf_flux.isna().sum())} rows without catalogue flux (no fallback)')
        parts.append(X); log(f'{S}: {len(X):,} rows, {len(need)} catalogues; MA tables {sorted(X.ma.unique())}; exptimes {sorted(X.texp.round(2).unique())}')
    R = pd.concat(parts, ignore_index=True)
    rate = R.psf_flux * 1e-9 / (R.conv * 1e6 * R.pixar); rate_c = R.aper01_flux * 1e-9 / (R.conv * 1e6 * R.pixar)
    R['m_tot'] = -2.5 * np.log10(rate * R.texp); R['m_read1'] = -2.5 * np.log10(rate * R.tframe * R.r0); R['m_cen1'] = -2.5 * np.log10(rate_c * R.tframe * R.r0)
    R['cls'] = jerr.cls_of(R.col)
    vp = jerr.var_pix(EM, R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    R['Vx'], R['Vy'] = vp[:, 0], vp[:, 1]
    keep = ['set', 'det', 'filt', 'cls', 'key', 'expkey', 'dataset', 'src', 'mag', 'm_tot', 'm_read1', 'm_cen1', 'texp', 'ma', 'rpx', 'rpy', 'x_err', 'y_err', 'Vx', 'Vy',
            'nn_distance', 'psf_gof'] + [f'nb{rr:g}' for rr in RNB]
    R[keep].to_parquet(RUN / 'gates' / f'{TAG}_rows.parquet', index=False); log(f'wrote per-row table gates/{TAG}_rows.parquet ({len(R):,} rows; crowding: nn_distance, psf_gof, nb6/nb12/nb24)')
    # crowding summary: per set x filter x class x axis, robust excess over the model (mas^2) in terciles of each crowding candidate (tercile 0 = lowest value;
    # for nn_distance that is the MOST crowded), near the cut (AB < cut+1) and at the reference (>= cut+1.5)
    cs = []
    for (st, f, q), h in R.groupby(['set', 'filt', 'cls']):
        if len(h) < 300: continue
        for cv in ('nn_distance', 'nb24', 'psf_gof'):
          tq = pd.qcut(h[cv].rank(method='first'), 3, labels=False)
          for zone, zm in (('near_cut', h.mag < h.filt.map(cut) + 1.0), ('ref', h.mag >= h.filt.map(cut) + 1.5)):
            for t in range(3):
                for a in ('x', 'y'):
                    m = zm & (tq == t); n = int(m.sum())
                    if n < 30: continue
                    r2 = h[f'rp{a}'][m].to_numpy() ** 2; V = h[f'V{a}'][m].to_numpy()
                    cs.append(dict(set=st, filt=f, cls=q, var=cv, zone=zone, tercile=t, axis=a, n=n, var_med=float(h[cv][m].median()), nb24_med=float(h.nb24[m].median()), nn_med=float(h.nn_distance[m].median()),
                                   gof_med=float(h.psf_gof[m].median()), excess_mas2=float((np.median(r2) / MAD - np.median(V)) * PXMAS ** 2), rz2=float(np.median(r2 / V) / MAD)))
    CS = pd.DataFrame(cs); CS.to_csv(RUN / 'gates' / f'{TAG}_crowding.csv', index=False)
    print('excess over 1211d_p2 by crowding-candidate tercile, x axis, medians over filters x class (per var x set x zone; per-cell values in the csv):')
    if len(CS): print(CS[CS.axis == 'x'].groupby(['var', 'set', 'zone', 'tercile'])[['var_med', 'excess_mas2', 'rz2']].median().round(3).to_string())
    O = R.groupby(['set', 'filt']).apply(lambda h: pd.Series({s: float(np.nanmedian(h.mag - h[s])) for s in SCALES[1:]} | dict(n=len(h)))).reset_index()
    O.to_csv(outs['offsets'], index=False)
    Bs, Br = [], []
    for (d, f, q, st), ii in R.groupby(['det', 'filt', 'cls', 'set']).indices.items():
        G = R.iloc[ii]
        for a in ('x', 'y'):
            r2 = G[f'rp{a}'].to_numpy() ** 2; V = G[f'V{a}'].to_numpy()
            rr = G.mag.to_numpy() >= cut[f] + 1.5                         # this cell x set's own reference level (AB cut+1.5..cut+2)
            if rr.sum() < NB: continue
            ref_ex = float((np.median(r2[rr]) / MAD - np.median(V[rr])) * PXMAS ** 2); ref_rz2 = float(np.median(r2[rr] / V[rr]) / MAD)
            for s in SCALES:
                m = G[s].to_numpy(); ok = np.isfinite(m); b = np.floor(m / W) * W
                T = pd.DataFrame(dict(b=b[ok], r2=r2[ok], V=V[ok], z2=r2[ok] / V[ok])).groupby('b').agg(n=('r2', 'size'), s2=('r2', lambda x: np.median(x) / MAD), V=('V', 'median'),
                                                                                                    rz2=('z2', lambda x: np.median(x) / MAD)).reset_index()
                T['excess_mas2'] = (T.s2 - T.V) * PXMAS ** 2; T['dex_mas2'] = T.excess_mas2 - ref_ex; T['rz2_rel'] = T.rz2 / ref_rz2
                for r_ in T.itertuples(index=False):
                    Bs.append(dict(det=int(d), filt=f, cls=q, set=st, axis=a, scale=s, dex_mas2=r_.dex_mas2, rz2_rel=r_.rz2_rel, ref_excess_mas2=ref_ex, ref_rz2=ref_rz2, b=r_.b, mc=r_.b + W / 2, n=r_.n, s2_mas2=r_.s2 * PXMAS ** 2, V_mas2=r_.V * PXMAS ** 2, excess_mas2=r_.excess_mas2, rz2=r_.rz2))
                T = T[T.n >= NB].sort_values('b', ascending=False).reset_index(drop=True)
                qual = (T.dex_mas2 > 0.25) & (T.rz2_rel > 1.2); brk = np.nan
                for i in range(len(T)):
                    if qual[i] and (i + 1 >= len(T) or qual[i + 1]):
                        brk = float(T.b[i] + W); break
                Br.append(dict(det=int(d), filt=f, cls=q, set=st, axis=a, scale=s, ref_excess_mas2=ref_ex, brk=brk, bright_edge=float(T.b.min()) if len(T) else np.nan, n=int(ok.sum())))
    Bs, Br = pd.DataFrame(Bs), pd.DataFrame(Br)
    Bs.to_csv(outs['bins'], index=False); Br.to_csv(outs['breaks'], index=False)
    BF = Br.groupby(['scale', 'set', 'filt', 'cls', 'axis']).agg(n_sca=('brk', 'size'), n_break=('brk', lambda x: int(x.notna().sum())), brk_med=('brk', 'median'),
                                                          brk_p10=('brk', lambda x: x.quantile(.1)), brk_p90=('brk', lambda x: x.quantile(.9)),
                                                          edge_med=('bright_edge', 'median')).reset_index()
    if '--satres' in A:
        so = []
        for S in A[A.index('--satres') + 1].split(','):
            p = RUN / 'gates' / f'satres_1211_rows_{S}.parquet'
            if not p.exists(): log(f'satres {S}: rows absent, skipped'); continue
            X = pd.read_parquet(p, columns=['set', 'det', 'filt', 'mag', 'sat'])
            for (d, f), h in X.groupby(['det', 'filt']):
                bb = np.floor(h.mag / 0.1) * 0.1; fr = h.groupby(bb).sat.agg(['mean', 'size']); fr = fr[fr['size'] >= 10]
                on = float(fr[fr['mean'] >= 0.5].index.max() + 0.1) if (fr['mean'] >= 0.5).any() else np.nan
                rec = dict(set=S, det=int(d), filt=f, sat50_mag=on)
                o = O[(O.set == S) & (O.filt == f)]
                for s in SCALES[1:]: rec[f'sat50_{s}'] = on - float(o[s].iloc[0]) if len(o) and np.isfinite(on) else np.nan
                so.append(rec)
        SO = pd.DataFrame(so); SO.to_csv(RUN / 'gates' / f'{TAG}_satres_onsets.csv', index=False)
        SF = SO.groupby(['set', 'filt']).median(numeric_only=True).reset_index()
        print('SATURATED 50% onset per set x filter (median over SCAs) in each scale:'); print(SF.round(2).to_string())
    BF.to_csv(outs['by_filter'], index=False)
    pd.set_option('display.width', 250)
    print('breaks (median over SCAs [p10..p90]) per scale x filter x class x axis:')
    print(BF.round(2).to_string())
    print('across-filter spread of the per-filter median break (col, x and y pooled only for this one-line summary of per-filter medians):')
    for st in sorted(BF.set.unique()):
        for s in SCALES:
            v = BF[(BF.scale == s) & (BF.set == st)].groupby('filt').brk_med.median().dropna()
            if len(v): print(f'  set {st} {s}: n_filt {len(v)}, range {v.min():.2f}..{v.max():.2f}, sd {v.std():.2f}  {v.round(2).to_dict()}')
    figs(Bs, Br, cut)


def figs(Bs, Br, cut):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fo = RUN / 'figs' / f'{TAG}_excess.png'
    if not fo.exists():
        fl = sorted(Bs.filt.unique()); fig, ax = plt.subplots(len(fl), 4, figsize=(24, 3.2 * len(fl)), sharey=True)
        for i, f in enumerate(fl):
            for j, s in enumerate(SCALES):
                a = ax[i, j]; a.axhline(0, color='0.6')
                for (d, q, st, axn), h in Bs[(Bs.filt == f) & (Bs.scale == s) & (Bs.n >= NB)].groupby(['det', 'cls', 'set', 'axis']):
                    a.plot(h.mc, h.dex_mas2, '-', lw=0.6, color={'L': 'C2', 'M': 'C1', 'Qv': 'C0', 'P': 'C4'}[st], ls='-' if q == 'col' else ':', alpha=0.6)
                if s == 'mag': a.axvline(cut[f], color='k', ls='--', lw=1)
                a.set_ylim(-1.5, 4); a.set_title(f'{f}: excess over 1211d_p2 vs {s}', fontsize=9)
                if j == 0: a.set_ylabel('excess - own ref level [mas^2]')
        fig.suptitle(f'{TAG}: bright-end variance excess over the v3_1211d p2 model minus each cell x set own level at AB cut+1.5..cut+2, per SCA x class x set x axis line (colour = set: L green, M orange, Qv blue, P purple; solid col, dotted nocol; never pooled); '
                     'columns: AB mag (dashed = bright cut), total-count inst mag, first-resultant inst mag, first-resultant central (aper01) inst mag', fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(fo, dpi=65); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'{TAG}_breaks.png'
    if not fo.exists():
        fig, ax = plt.subplots(1, 4, figsize=(22, 6), sharey=False)
        fl = sorted(Br.filt.unique())
        for j, s in enumerate(SCALES):
            a = ax[j]
            for k, f in enumerate(fl):
                for q, mk in (('col', 'o'), ('nocol', 's')):
                    for st, cc in (('L', 'C2'), ('M', 'C1'), ('Qv', 'C0'), ('P', 'C4')):
                        h = Br[(Br.scale == s) & (Br.filt == f) & (Br.cls == q) & (Br.set == st)]
                        a.plot(np.full(len(h), k) + (0.15 if q == 'nocol' else -0.15) + np.random.default_rng(k).uniform(-0.06, 0.06, len(h)), h.brk, mk, ms=3, alpha=0.6, color=cc)
            a.set_xticks(range(len(fl))); a.set_xticklabels(fl); a.set_title(f'break per SCA x axis: {s}'); a.set_ylabel(s)
        fig.suptitle(f'{TAG}: fitted break (faint edge of the bright excess) per SCA x axis (points; colour = set L green / M orange / Qv blue / P purple; circles col, squares nocol) - do filters line up in instrumental magnitude?', fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
