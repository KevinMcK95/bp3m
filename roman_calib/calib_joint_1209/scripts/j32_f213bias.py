"""j32 (12-12, read-only diagnostic; coordinator request after satres_1211): the bright-end detector-x bias seen in F213 Qv held-out Gaia
pulls (mu_x -0.9 sigma at cut..cut+0.5, +0.46 at 19-19.75).  Quantified in MAS (detector axes x 110 mas/px), per set x filter x SCA, never pooled.
Residual convention (jprep_v4: r = target - baseline; residual = r - prediction; rp = M^-1 residual): rpx, rpy = REFERENCE - ROMAN in detector px,
reference = Gaia (Gaia rows) or the star's multi-filter mean position (Roman-only "self" rows; keys span 1-8 filters).
 A. Held-out Gaia (gates/satres_1211_rows_<set>.parquet, j27c: camera full_1211c FIXED, 5-fold held-out; unflagged rows; includes rows brighter
    than the cut): median Gaia - Roman [mas] per 0.25-mag bin to 20 mag, per set x filter x SCA x axis.
 B. In-fit rows of out/<rows tag>_rows.parquet (used rows, fainter than the cut only):
    - Gaia rows: near-cut (cut..cut+1) minus reference (19-20) offset per sub-pixel phase quintile (phx for x, phy for y) and per colour class /
      colour tercile, per SCA.
    - self rows (Roman-only): median reference - Roman vs mag, per set x filter x SCA (does the bias appear relative to the star's other filters?)
    - per exposure: near-cut median per expkey (F213 and every filter), scatter of the exposure medians about their mean vs the expected
      (chi2/dof of exposure medians, sigma_med = 1.2533 rsd/sqrt(n)): is the bias common to all exposures or exposure-dependent?
    - orientation: angle of detector +x in the tangent plane per row (atan2(m10, m00)); near-cut offset in detector axes and in tangent-plane
      axes (ex, ey) per 10-deg angle group: detector-tied => constant in detector axes while the tangent-plane offset rotates.
usage: j32_f213bias.py <rows tag>
Writes gates/f213bias_1212_{heldout,phase,colour,self,expo,orient}.csv and figs/f213bias_1212_{heldout_F213,summary,phase_F213,self_F213,expo}.png
(never overwrites).  No model change."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent
TAG = 'f213bias_1212'; PXMAS = 110.0; W = 0.25; NMIN = 10
SETS = ('L', 'M', 'Qv'); SETC = {'L': 'C2', 'M': 'C1', 'Qv': 'C0', 'P': 'C4'}
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
med_err = lambda v: 1.2533 * 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(len(v))


def binstat(h, val, keys, bins):
    out = []
    for k, g in h.groupby(keys + [bins]):
        if len(g) < NMIN: continue
        for a in ('x', 'y'):
            v = g[f'{val}{a}'].to_numpy() * PXMAS
            out.append(dict(zip(keys + ['bin'], k if isinstance(k, tuple) else (k,)), axis=a, n=len(g), med_mas=float(np.median(v)), err_mas=float(med_err(v))))
    return pd.DataFrame(out)


def zone(h, cut):
    c = h.filt.map(cut)
    return np.select([(h.mag >= c) & (h.mag < c + 1.0), (h.mag >= 19.0) & (h.mag < 20.0)], ['near', 'ref'], 'other')


def main():
    A = sys.argv[1:]
    tag = A[0]
    outs = {k: RUN / 'gates' / f'{TAG}_{k}.csv' for k in ('heldout', 'phase', 'colour', 'self', 'expo', 'orient')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    # ---- A: held-out Gaia
    H = []
    for S in SETS:
        X = pd.read_parquet(RUN / 'gates' / f'satres_1211_rows_{S}.parquet', columns=['set', 'det', 'filt', 'mag', 'sat', 'rpx', 'rpy', 'finite'])
        X = X[X.finite & ~X.sat & (X.mag < 20.0)].copy(); X['mb'] = np.floor(X.mag / W) * W + W / 2
        H.append(binstat(X, 'rp', ['set', 'filt', 'det'], 'mb'))
    H = pd.concat(H, ignore_index=True); H.to_csv(outs['heldout'], index=False); log(f'A held-out: {len(H):,} bins')
    # near-cut (cut..cut+0.5) minus reference (19-19.75) per set x filter x SCA x axis
    H['c'] = H.filt.map(cut)
    nr = H[(H.bin >= H.c) & (H.bin < H.c + 0.5)].groupby(['set', 'filt', 'det', 'axis']).med_mas.median()
    rf = H[(H.bin >= 19.0) & (H.bin < 19.75)].groupby(['set', 'filt', 'det', 'axis']).med_mas.median()
    D = (nr - rf).rename('d_mas').reset_index().dropna()
    print('A. held-out Gaia - Roman [mas], near cut (cut..+0.5) minus 19-19.75, median over SCAs [p10..p90] (n_SCA; n_SCA with d<0):')
    T = D.groupby(['set', 'filt', 'axis']).d_mas.agg(med='median', p10=lambda v: v.quantile(.1), p90=lambda v: v.quantile(.9), n='size',
                                                    n_neg=lambda v: int((v < 0).sum())).round(2)
    print(T.unstack('axis').to_string())
    # ---- B: in-fit rows
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['key', 'expkey', 'set', 'det', 'filt', 'mag', 'col', 'phx', 'phy', 'is_gaia', 'used',
                                                                       'ex', 'ey', 'rpx', 'rpy', 'm00', 'm10'])
    R = R[R.used & (R.mag < 20.0)].reset_index(drop=True); R['z'] = zone(R, cut)
    log(f'B in-fit rows: {len(R):,} used rows < 20 mag')
    # phase (Gaia rows), per SCA: near minus ref, per phase quintile of the same axis
    ph = []
    G = R[R.is_gaia & R.z.isin(['near', 'ref'])]
    for (S, f, d), h in G.groupby(['set', 'filt', 'det']):
        for a in ('x', 'y'):
            q = np.clip((h[f'ph{a}'].to_numpy() % 1.0) * 5, 0, 4.999).astype(int)
            for k in range(5):
                n_ = h[(q == k) & (h.z == 'near').to_numpy()][f'rp{a}'].to_numpy() * PXMAS; r_ = h[(q == k) & (h.z == 'ref').to_numpy()][f'rp{a}'].to_numpy() * PXMAS
                if len(n_) < NMIN or len(r_) < NMIN: continue
                ph.append(dict(set=S, filt=f, det=d, axis=a, phase_q=k, n_near=len(n_), n_ref=len(r_), d_mas=float(np.median(n_) - np.median(r_)),
                               err_mas=float(np.hypot(med_err(n_), med_err(r_)))))
    PH = pd.DataFrame(ph); PH.to_csv(outs['phase'], index=False)
    # colour (Gaia rows): nocol + col terciles (per filter x set tercile edges), per SCA
    co = []
    for (S, f), hf in G.groupby(['set', 'filt']):
        cf = hf.col.to_numpy(); fin = np.isfinite(cf)
        e = np.nanquantile(cf[fin], [1 / 3, 2 / 3]) if fin.sum() > 30 else None
        cls = np.where(~fin, 'nocol', 'col?')
        if e is not None: cls = np.where(~fin, 'nocol', np.where(cf < e[0], 'col_blue', np.where(cf < e[1], 'col_mid', 'col_red')))
        hf = hf.assign(cc=cls)
        for (d, c), h in hf.groupby(['det', 'cc']):
            for a in ('x', 'y'):
                n_ = h[h.z == 'near'][f'rp{a}'].to_numpy() * PXMAS; r_ = h[h.z == 'ref'][f'rp{a}'].to_numpy() * PXMAS
                if len(n_) < NMIN or len(r_) < NMIN: continue
                co.append(dict(set=S, filt=f, det=d, cls=c, axis=a, n_near=len(n_), n_ref=len(r_), col_med=float(np.nanmedian(h.col)) if c != 'nocol' else np.nan,
                               d_mas=float(np.median(n_) - np.median(r_)), err_mas=float(np.hypot(med_err(n_), med_err(r_)))))
    CO = pd.DataFrame(co); CO.to_csv(outs['colour'], index=False)
    # self rows vs mag
    Sf = R[~R.is_gaia].copy(); Sf['mb'] = np.floor(Sf.mag / W) * W + W / 2
    SE = binstat(Sf[Sf.mag >= Sf.filt.map(cut)], 'rp', ['set', 'filt', 'det'], 'mb'); SE.to_csv(outs['self'], index=False)
    SE['c'] = SE.filt.map(cut)
    sn = SE[(SE.bin >= SE.c) & (SE.bin < SE.c + 0.5)].groupby(['set', 'filt', 'det', 'axis']).med_mas.median()
    sr = SE[(SE.bin >= 19.0) & (SE.bin < 19.75)].groupby(['set', 'filt', 'det', 'axis']).med_mas.median()
    SD = (sn - sr).rename('d_mas').reset_index().dropna()
    # per exposure, near zone, Gaia and self separately
    ex = []
    for (S, f, d, gq), h in R[R.z == 'near'].groupby(['set', 'filt', 'det', 'is_gaia']):
        rows = []
        for ek, g in h.groupby('expkey'):
            if len(g) < NMIN: continue
            rows.append((ek, len(g), np.median(g.rpx) * PXMAS, med_err(g.rpx.to_numpy() * PXMAS), np.median(g.rpy) * PXMAS, med_err(g.rpy.to_numpy() * PXMAS)))
        if len(rows) < 3: continue
        a = np.array([r[1:] for r in rows], float)
        for j, ax in ((1, 'x'), (3, 'y')):
            m = np.average(a[:, j], weights=1 / a[:, j + 1] ** 2)
            ex.append(dict(set=S, filt=f, det=d, ref='gaia' if gq else 'self', axis=ax, n_exp=len(rows), mean_mas=float(m), sd_exp_mas=float(np.std(a[:, j])),
                           med_err_mas=float(np.median(a[:, j + 1])), chi2_dof=float(np.sum(((a[:, j] - m) / a[:, j + 1]) ** 2) / (len(rows) - 1))))
    EX = pd.DataFrame(ex); EX.to_csv(outs['expo'], index=False)
    # orientation: angle of detector +x in the tangent plane, 10-deg groups; near minus ref in detector and tangent axes (Gaia rows)
    G = G.assign(ang=(np.round(np.degrees(np.arctan2(G.m10, G.m00)) / 10) * 10).astype(int))
    orr = []
    for (S, f, d, an), h in G.groupby(['set', 'filt', 'det', 'ang']):
        nz, rz = h[h.z == 'near'], h[h.z == 'ref']
        if len(nz) < NMIN or len(rz) < NMIN: continue
        orr.append(dict(set=S, filt=f, det=d, ang=an, n_near=len(nz), d_detx=float((nz.rpx.median() - rz.rpx.median()) * PXMAS), d_dety=float((nz.rpy.median() - rz.rpy.median()) * PXMAS),
                        d_tanx=float(nz.ex.median() - rz.ex.median()), d_tany=float(nz.ey.median() - rz.ey.median())))
    OR = pd.DataFrame(orr); OR.to_csv(outs['orient'], index=False)
    # ---- printed summaries (medians over SCAs; per-SCA values in the csvs)
    print('\nB1. in-fit self (reference = star multi-filter mean) - Roman [mas], cut..+0.5 minus 19-19.75, median over SCAs [n_SCA, n_SCA d<0]:')
    print(SD.groupby(['set', 'filt', 'axis']).d_mas.agg(med='median', n='size', n_neg=lambda v: int((v < 0).sum())).round(2).unstack('axis').to_string())
    print('\nB2. Gaia in-fit, near (cut..+1) minus ref (19-20) [mas] per sub-pixel phase quintile of the same axis, median over SCAs:')
    if len(PH): print(PH.groupby(['set', 'filt', 'axis', 'phase_q']).d_mas.median().round(2).unstack('phase_q').to_string())
    print('\nB3. Gaia in-fit, near minus ref [mas] per colour class, median over SCAs:')
    if len(CO): print(CO.groupby(['set', 'filt', 'axis', 'cls']).d_mas.median().round(2).unstack('cls').to_string())
    print('\nB4. per-exposure near-zone medians: weighted mean [mas], sd over exposures, median per-exposure error, chi2/dof; median over SCAs:')
    if len(EX): print(EX.groupby(['set', 'filt', 'ref', 'axis'])[['n_exp', 'mean_mas', 'sd_exp_mas', 'med_err_mas', 'chi2_dof']].median().round(2).to_string())
    print('\nB5. orientation groups (angle of detector +x in tangent plane), Gaia near minus ref [mas], median over SCAs:')
    if len(OR): print(OR.groupby(['set', 'filt', 'ang'])[['n_near', 'd_detx', 'd_dety', 'd_tanx', 'd_tany']].median().round(2).to_string())
    figs(H, D, PH, CO, SE, SD, EX, cut)


def figs(H, D, PH, CO, SE, SD, EX, cut):
    fo = RUN / 'figs' / f'{TAG}_heldout_F213.png'
    if not fo.exists():
        fig, ax = plt.subplots(3, 6, figsize=(26, 12), sharex=True, sharey=True)
        for i, a in enumerate(ax.flat):
            d = i + 1
            for S in SETS:
                for axn, ls in (('x', '-'), ('y', '--')):
                    h = H[(H.set == S) & (H.filt == 'F213') & (H.det == d) & (H.axis == axn)].sort_values('bin')
                    if len(h): a.errorbar(h.bin, h.med_mas, h.err_mas, ls=ls, color=SETC[S], lw=1, ms=0, label=f'{S} det {axn}')
            a.axvline(cut['F213'], color='g', ls='-.'); a.axhline(0, color='0.6', lw=0.6); a.set_title(f'WFI{d:02d}'); a.set_ylim(-15, 15)
            if i >= 12: a.set_xlabel('Roman mag (AB)')
            if i % 6 == 0: a.set_ylabel('median Gaia - Roman [mas]')
        ax.flat[0].legend(fontsize=7)
        fig.suptitle('j32 F213: held-out Gaia - Roman (satres_1211, camera full_1211c fixed, unflagged) in DETECTOR axes [mas] vs mag, per SCA; solid x, dashed y; green = adopted cut', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'{TAG}_summary.png'
    if not fo.exists():
        fl = sorted(D.filt.unique()); fig, ax = plt.subplots(2, len(fl), figsize=(3.2 * len(fl), 7), sharey=True)
        for j, f in enumerate(fl):
            for i, axn in enumerate(('x', 'y')):
                a = ax[i, j]
                for k, S in enumerate(SETS):
                    h = D[(D.set == S) & (D.filt == f) & (D.axis == axn)]
                    a.plot(h.det + (k - 1) * 0.2, h.d_mas, 'o', ms=3, color=SETC[S], label=f'{S} held-out Gaia')
                    s = SD[(SD.set == S) & (SD.filt == f) & (SD.axis == axn)]
                    a.plot(s.det + (k - 1) * 0.2, s.d_mas, 'x', ms=4, color=SETC[S], label=f'{S} self (in-fit)')
                a.axhline(0, color='0.6', lw=0.6); a.set_title(f'{f} detector {axn}'); a.set_xlabel('SCA')
                if j == 0: a.set_ylabel('near cut (cut..+0.5) - (19-19.75) [mas]')
        ax[0, 0].legend(fontsize=6); ax[0, 0].set_ylim(-15, 15)
        fig.suptitle('j32: bright-end offset change per SCA x filter x axis [mas]: dots = held-out Gaia - Roman, crosses = self (star multi-filter mean - Roman)', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'{TAG}_phase_F213.png'
    if not fo.exists() and len(PH):
        fig, ax = plt.subplots(2, 4, figsize=(22, 9), sharey=True)
        for r, axn in enumerate(('x', 'y')):
            for c, S in enumerate(SETS):
                a = ax[r, c]
                for d, h in PH[(PH.set == S) & (PH.filt == 'F213') & (PH.axis == axn)].groupby('det'):
                    a.plot(h.phase_q, h.d_mas, '-o', ms=2, lw=0.7, alpha=0.7)
                a.axhline(0, color='0.6', lw=0.6); a.set_title(f'{S} F213 detector {axn}: by phase quintile of {axn} (one line per SCA)'); a.set_xlabel(f'sub-pixel phase {axn} quintile')
                if c == 0: a.set_ylabel('Gaia in-fit near (cut..+1) - ref (19-20) [mas]')
            a = ax[r, 3]
            for d, h in CO[(CO.filt == 'F213') & (CO.axis == axn) & (CO.set == 'Qv')].groupby('det'):
                o = h.set_index('cls').reindex(['nocol', 'col_blue', 'col_mid', 'col_red'])
                a.plot(range(4), o.d_mas, '-o', ms=2, lw=0.7, alpha=0.7)
            a.set_xticks(range(4)); a.set_xticklabels(['nocol', 'blue', 'mid', 'red']); a.axhline(0, color='0.6', lw=0.6)
            a.set_title(f'Qv F213 detector {axn}: by colour class (F087-F146 terciles; one line per SCA)')
        fig.suptitle('j32 F213: near-cut offset change [mas] vs sub-pixel phase and colour (in-fit Gaia rows, fainter than the cut only)', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'{TAG}_self_F213.png'
    if not fo.exists():
        fig, ax = plt.subplots(3, 6, figsize=(26, 12), sharex=True, sharey=True)
        for i, a in enumerate(ax.flat):
            d = i + 1
            for S in SETS:
                for axn, ls in (('x', '-'), ('y', '--')):
                    h = SE[(SE.set == S) & (SE.filt == 'F213') & (SE.det == d) & (SE.axis == axn)].sort_values('bin')
                    if len(h): a.errorbar(h.bin, h.med_mas, h.err_mas, ls=ls, color=SETC[S], lw=1, label=f'{S} det {axn}')
            a.axhline(0, color='0.6', lw=0.6); a.set_title(f'WFI{d:02d}'); a.set_ylim(-15, 15)
            if i >= 12: a.set_xlabel('Roman mag (AB)')
            if i % 6 == 0: a.set_ylabel('median self (star mean) - Roman [mas]')
        ax.flat[0].legend(fontsize=7)
        fig.suptitle('j32 F213: in-fit Roman-only self residuals (star multi-filter mean - Roman) in DETECTOR axes [mas] vs mag (fainter than the cut), per SCA; solid x, dashed y', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'{TAG}_expo.png'
    if not fo.exists() and len(EX):
        fl = sorted(EX.filt.unique()); fig, ax = plt.subplots(1, 2, figsize=(18, 6))
        for k, (ref, a) in enumerate(zip(('gaia', 'self'), ax)):
            for j, S in enumerate(SETS):
                h = EX[(EX.ref == ref) & (EX.set == S) & (EX.axis == 'x')]
                xs = h.filt.map({f: i for i, f in enumerate(fl)}) + (j - 1) * 0.22 + (h.det - 9.5) * 0.008
                a.scatter(xs, h.chi2_dof, s=8, color=SETC[S], label=S)
            a.set_xticks(range(len(fl))); a.set_xticklabels(fl); a.set_yscale('log'); a.axhline(1, color='0.5', lw=0.6)
            a.set_ylabel('chi2/dof of per-exposure near-cut medians (detector x)'); a.set_title(f'{ref}: scatter of the near-cut x offset between exposures (one dot per SCA)'); a.legend(fontsize=7)
        fig.suptitle('j32: is the near-cut detector-x offset common to all exposures (chi2/dof ~ 1) or exposure-dependent?', fontsize=11)
        fig.tight_layout(); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
