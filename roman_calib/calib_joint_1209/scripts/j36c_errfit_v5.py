"""j36c (12-13, coordinator method fix): j36b with the HIERARCHICAL PREDICTIVE variance for cells without their own fit: 'pooled' (< 3 bins)
and 'pooled_empty' (no rows) cells take p_pred = sqrt(mean over the level's fitted cells of p^2) per parameter (k at knots, f, b), i.e. E[V] =
centre^2 + tau^2 (between-cell spread) instead of the bare median centre.  'partial' cells keep the median as prior centre.  Rest = j36b.

j36b (12-13, option A' approved): diagonal error model with DATA-SET classes (jerr_v5, schema roman_wfi_errmodel/7), fitted on the pass-1
used CAL rows (training only) AFTER removing the per-exposure latent (j36a, gates/latent_<lat>.json + _eta.csv): r_clean = rp - h~ eta_e
(h~ = loading centred per exposure with the j36a weights), so V is the variance GIVEN the latent (no double counting with the marginalised
latent).  Cells: SCA x filter x set (L, M, P, Qv) x row class (gaia/self x col/nocol) x axis; per cell the j34b2 robust binned fit
(V = k(m)^2 C + f^2 + b^2 g(m_read1; m_b)), bright breaks m_b per filter FIXED at errmodel_1211d5_p2 (profiled there).
Hierarchical partial pooling (priors HSK on k, HSF on f, HSB on b):
  col cells with >= NSP bins: free;  nocol cells with >= NSP bins: k, b centred on the median over SCAs of (filter, set, prefix_col);
  sparse cells (< NSP bins): k, f, b centred on the first available median over SCAs of: (filter, set, class) -> (filter, set, prefix_col)
  -> (filter, class) over all sets -> (filter, prefix_col) over all sets; cells with < 3 bins take that centre ('pooled').
usage: j36b_errfit_v5.py <version> <latent tag>   writes gates/errmodel_<version>.json, gates/errfit_<version>_{cells,bins}.csv"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v4, jerr_v5, jerr_v3
import j34b2_errfit_v4 as B

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
NSP = B.NSP


def main():
    ver, lt = sys.argv[1], sys.argv[2]
    outs = [RUN / 'gates' / f'errmodel_{ver}.json', RUN / 'gates' / f'errfit_{ver}_cells.csv', RUN / 'gates' / f'errfit_{ver}_bins.csv']
    for o in outs:
        if o.exists(): raise SystemExit(f'{o} exists (never overwrite)')
    e5 = jerr_v4.load(RUN / 'gates' / 'errmodel_1211d5_p2.json'); MB = {f: float(v) for f, v in e5['bright']['m_b'].items()}
    LAT = json.load(open(RUN / 'gates' / f'latent_{lt}.json')); ETA = pd.read_csv(RUN / 'gates' / f'latent_{lt}_eta.csv')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'expkey', 'mag', 'm_read1', 'rpx', 'rpy', 'x_err', 'y_err'])
    V = jerr_v4.var_pix(e5, R.det.to_numpy(), R.filt.to_numpy(), R.rcls.to_numpy(), R.mag.to_numpy(), R.m_read1.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    wh = (1 / V).mean(1)
    em_lat = dict(latent=dict(form=LAT['form'], loading=LAT['loading']))
    h = jerr_v5.h_lat(em_lat, R.filt.to_numpy(), R.mag.to_numpy())
    ek = R.filt + '|' + R.expkey; ui, ex = np.unique(ek.to_numpy(), return_inverse=True)
    hb = np.bincount(ex, weights=wh * h) / np.bincount(ex, weights=wh); hc = h - hb[ex]
    E = ETA.assign(k=ETA.filt + '|' + ETA.expkey).set_index('k')
    if not set(ui) <= set(E.index): raise SystemExit('latent eta missing for some exposure x filter (no fallback)')
    eta = E.loc[ui, ['eta_x', 'eta_y']].to_numpy()
    R['rcx'] = R.rpx - hc * eta[ex, 0]; R['rcy'] = R.rpy - hc * eta[ex, 1]
    log(f'{len(R):,} CAL used rows; latent {lt} ({LAT["form"]}) removed: weighted rms rp {np.sqrt(np.average(R.rpx ** 2 + R.rpy ** 2, weights=wh)):.5f} -> '
        f'{np.sqrt(np.average(R.rcx ** 2 + R.rcy ** 2, weights=wh)):.5f} px')
    BG, KN = {}, {}
    for (d, f, S, c), ii in R.groupby(['det', 'filt', 'set', 'rcls']).indices.items():
        g = R.iloc[ii]
        for ax in ('x', 'y'):
            Bn = B.bins_of(g.mag.to_numpy(), g.m_read1.to_numpy(), g[f'rc{ax}'].to_numpy() ** 2, g[f'{ax}_err'].to_numpy() ** 2)
            BG[(int(d), f, S, c, ax)] = Bn
            cb = Bn[Bn.lo >= 100]
            bt = np.c_[np.zeros(len(cb)), cb.lo.values - 100 + 0.25] if len(cb) else np.array([[0, cut[f] + 0.25]])
            KN[(int(d), f, S, c, ax)] = jerr_v3.knots_for(cut[f], bt)
    log(f'{len(BG)} cell x axis tables; bins per table median {np.median([len(b) for b in BG.values()]):.0f}')
    out = {}
    pre = lambda c: c.split('_')[0]
    def med(sel):
        P = [out[k][0] for k in out if sel(k) and out[k][3] == 'fit']
        return None if not P else np.median(np.array(P), axis=0)
    def pred(sel):
        P = [out[k][0] for k in out if sel(k) and out[k][3] == 'fit']
        return None if not P else np.sqrt(np.mean(np.array(P) ** 2, axis=0))
    for f in sorted({k[1] for k in BG}):
        keys = [k for k in BG if k[1] == f]
        for stage in ('col', 'nocol'):
            ks = [k for k in keys if k[3].endswith('_' + stage)]
            dense = [k for k in ks if len(BG[k]) >= NSP]; sparse = [k for k in ks if k not in dense]
            for k in dense:
                pr = None
                if stage == 'nocol':
                    c = med(lambda q: q[1] == f and q[2] == k[2] and q[3] == pre(k[3]) + '_col' and q[4] == k[4])
                    if c is None: c = med(lambda q: q[1] == f and q[3] == pre(k[3]) + '_col' and q[4] == k[4])
                    if c is not None: pr = (c[:3], c[4])
                p, chi, nb = B.fit_cell(BG[k], KN[k], MB[f], pr); out[k] = (p, chi, nb, 'fit', 'own')
            for k in sparse:
                c, lvl = None, None
                LV = (('set_class', lambda q, k=k: q[1] == f and q[2] == k[2] and q[3] == k[3] and q[4] == k[4]),
                      ('set_col', lambda q, k=k: q[1] == f and q[2] == k[2] and q[3] == pre(k[3]) + '_col' and q[4] == k[4]),
                      ('allsets_class', lambda q, k=k: q[1] == f and q[3] == k[3] and q[4] == k[4]),
                      ('allsets_col', lambda q, k=k: q[1] == f and q[3] == pre(k[3]) + '_col' and q[4] == k[4]))
                for lv, sel in LV:
                    c = med(sel)
                    if c is not None: lvl = lv; break
                if c is None: raise SystemExit(f'cell {k}: sparse and no pooled centre (no fallback)')
                if len(BG[k]) < 3:
                    for lv, sel in LV:
                        if lv == lvl: out[k] = (pred(sel), np.nan, len(BG[k]), 'pooled', lvl)
                    continue
                p, chi, nb = B.fit_cell(BG[k], KN[k], MB[f], None, (c[:3], c[3], c[4])); out[k] = (p, chi, nb, 'partial', lvl)
        # cells with NO training rows (SCA x class absent from the CAL images of a set x filter, e.g. L WFI16 F062 self_nocol) get the
        # hierarchical centre ('pooled_empty'): the same partial-pooling prior, with zero data (12-13: TEST images may populate them).
        for S in sorted({k[2] for k in keys}):
            for d in range(1, 19):
                for c in ('gaia_col', 'gaia_nocol', 'self_col', 'self_nocol'):
                    for ax in ('x', 'y'):
                        k = (d, f, S, c, ax)
                        if k in out: continue
                        cc, lvl = None, None
                        for lv, sel in (('set_class', lambda q: q[1] == f and q[2] == S and q[3] == c and q[4] == ax),
                                        ('set_col', lambda q: q[1] == f and q[2] == S and q[3] == pre(c) + '_col' and q[4] == ax),
                                        ('allsets_class', lambda q: q[1] == f and q[3] == c and q[4] == ax),
                                        ('allsets_col', lambda q: q[1] == f and q[3] == pre(c) + '_col' and q[4] == ax)):
                            cc = med(sel)
                            if cc is not None: lvl = lv; selq = sel; kq = [KN[q] for q in out if sel(q) and out[q][3] == 'fit']; break
                        if cc is None: raise SystemExit(f'cell {k}: empty and no pooled centre (no fallback)')
                        KN[k] = [float(v) for v in np.median(np.array(kq), axis=0)]; BG[k] = BG[next(q for q in BG if q[1] == f)].iloc[:0]   # knots: median of the pooled cells
                        out[k] = (pred(selq), np.nan, 0, 'pooled_empty', lvl)
        log(f'{f}: {sum(1 for k in out if k[1] == f)} cell x axis fitted / pooled')
    cells, rows, brow = {}, [], []
    for k, (p, chi, nb, flag, lvl) in out.items():
        d, f, S, c, ax = k; key = jerr_v5.cell_key(d, f, S, c)
        cells.setdefault(key, {})[ax] = dict(knots=[float(v) for v in KN[k]], k=[float(v) for v in p[:3]], floor_px=float(p[3]), b_px=float(p[4]),
                                             chi2_bins=chi, n_bins=int(nb), flag=flag, pool_level=lvl, n=int(BG[k].n.sum()))
        rows.append(dict(det=d, filt=f, set=S, rcls=c, axis=ax, k1=p[0], k2=p[1], k3=p[2], floor_mas=110 * p[3], b_mas=110 * p[4], chi2=chi, nbins=nb, flag=flag, pool=lvl))
        Bn = BG[k]
        Vm = jerr_v5.k_of_m(Bn.mk.values, KN[k], p[:3]) ** 2 * Bn.C.values + p[3] ** 2 + p[4] ** 2 * jerr_v5.g_bright(Bn.mi.values, MB[f])
        for r_, v_ in zip(Bn.itertuples(), Vm):
            brow.append(dict(det=d, filt=f, set=S, rcls=c, axis=ax, lo=r_.lo, mk=r_.mk, mi=r_.mi, n=r_.n, s2=r_.s2, C=r_.C, V=v_, z2=r_.s2 / v_))
    for k in cells:
        if set(cells[k]) != {'x', 'y'}: raise SystemExit(f'cell {k}: one axis missing (no fallback)')
    need = {jerr_v5.cell_key(d, f, S, c) for d, f, S, c in R[['det', 'filt', 'set', 'rcls']].drop_duplicates().itertuples(index=False)}
    if need - set(cells): raise SystemExit(f'cells missing: {sorted(need - set(cells))[:10]}')
    C = pd.DataFrame(rows); C.to_csv(outs[1], index=False); BB = pd.DataFrame(brow); BB.to_csv(outs[2], index=False)
    pd.set_option('display.width', 250)
    print('\nmedian over SCAs [mas] per set x filter x class prefix x axis (floor / b), flags:')
    C['pre'] = C.rcls.str.split('_').str[0]
    print(C.groupby(['set', 'filt', 'pre', 'axis']).agg(k2=('k2', 'median'), floor=('floor_mas', 'median'), b=('b_mas', 'median'), n=('det', 'size'),
                                                         partial=('flag', lambda v: int((v == 'partial').sum())), pooled=('flag', lambda v: int((v == 'pooled').sum()))).round(3).to_string())
    print('\nbinned robust z^2 = s2 / V on the training bins, median per set x filter:'); print(BB.groupby(['set', 'filt']).z2.median().round(3).unstack('filt').to_string())
    em = dict(schema=jerr_v5.SCHEMA, version=ver, k_interp=jerr_v5.K_INTERP, rows='gates/errstats_1212_rows.parquet (pass-1 full_1211c1 used CAL rows; training only)',
              form='V_axis = k(m)^2 C + f^2 + b^2 g(m_read1; m_b) per SCA x filter x SET x row class x axis (detector px), GIVEN the per-exposure latent',
              row_classes=['gaia_col', 'gaia_nocol', 'self_col', 'self_nocol'], sets=sorted(R.set.unique().tolist()),
              bright=dict(g=jerr_v5.G_FORM, m_b=MB, source='errmodel_1211d5_p2 (per-filter profile, held fixed)'),
              hier=dict(pooled='predictive: sqrt(mean p^2) over the level fitted cells (centre^2 + tau^2)', HSK=B.HSK, HSF_px=B.HSF, HSB_px=B.HSB, NSP=NSP, order='set_class -> set_col -> allsets_class -> allsets_col'),
              latent=dict(LAT, source=f'gates/latent_{lt}.json (j36a)'), kernel=None, cells=cells,
              weights='A\' (user 12-13): solve weights = inv(M diag(V) M^T) per row + per-exposure latent marginalised (jsolve_v5 lat, prior sigma per set x filter)')
    json.dump(em, open(outs[0], 'w'), indent=1); log(f'wrote {outs[0].name}')


if __name__ == '__main__':
    main()
