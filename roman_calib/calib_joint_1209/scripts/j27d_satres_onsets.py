"""j27d (12-11, satres_1211, read-only): bright-end astrometric degradation vs the SATURATED flag and the adopted bright cut, per
set x SCA x filter (never pooled over SCAs), from gates/satres_1211_rows_<set>.parquet (j27c: held-out Gaia residuals, camera fixed,
full ladder fitted on the standard domain only).
Per 0.25-mag bin from the brightest populated bin to 20 mag, for classes all / unflagged (no SATURATED bit) / SATURATED / JUMP_DET:
  n, robust rms per axis [mas] (1.4826 MAD), pull mu per axis (mean of |pull| < 10), pull robust sigma per axis, SATURATED and JUMP fractions.
Reference level = the 18-20 mag rows of the class.  Degradation onset (per class all / unflagged): scanning from 18 mag toward bright,
the faint edge of the first bin (n >= 15) where, on either detector axis, robust sigma > 1.1 x reference OR |mu - mu_ref| > 0.1, and the
next brighter populated bin departs too (or none is left); NaN = no departure down to the brightest bin (reported as '<= brightest').
Flag onset (own) = faintest 0.1-mag bin (n >= 10) with SATURATED fraction >= 0.5 among these Gaia rows (j20 rule); j20's CAL value
(gates/bright_cut_1211.csv) and j16's onset_core_mag (gates/satdiag_test5_L_onset.csv, set L) are listed where they exist.
Rows a per-SCA residual-based cut would add (TEST Gaia rows) = rows with onset <= mag < adopted cut (unflagged-only and all).
usage: j27d_satres_onsets.py L,M,Qv
Writes gates/satres_1211_bins.csv, gates/satres_1211_onsets.csv, gates/satres_1211_by_filter.csv, figs/satres_1211_<set>_<filt>.png,
figs/satres_1211_summary.png; never overwrites."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent
W = 0.25; NMIN = 15


def rs(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if len(a) >= 5 else np.nan


def stats(h):
    px, py = h.px.to_numpy(), h.py.to_numpy()
    mx = float(np.mean(px[np.abs(px) < 10])) if (np.abs(px) < 10).sum() >= 5 else np.nan
    my = float(np.mean(py[np.abs(py) < 10])) if (np.abs(py) < 10).sum() >= 5 else np.nan
    return dict(n=len(h), rms_x_mas=rs(h.rx_mas), rms_y_mas=rs(h.ry_mas), mu_x=mx, mu_y=my, sig_x=rs(px), sig_y=rs(py),
                frac_sat=float(h.sat.mean()) if len(h) else np.nan, frac_jump=float(h.jump.mean()) if len(h) else np.nan)


def onset(B, ref):
    """B: bins of one class sorted by centre descending (faint -> bright), centre < 18."""
    dep = []
    for _, b in B.iterrows():
        if b.n < NMIN or not np.isfinite(b.sig_x):
            continue
        d = any([b.sig_x > 1.1 * ref['sig_x'], b.sig_y > 1.1 * ref['sig_y'], abs(b.mu_x - ref['mu_x']) > 0.1, abs(b.mu_y - ref['mu_y']) > 0.1])
        dep.append((b.lo + W, d))
    for i, (edge, d) in enumerate(dep):
        if d and (i + 1 == len(dep) or dep[i + 1][1]):
            return edge, dep[-1][0] - W
    return np.nan, (dep[-1][0] - W) if dep else np.nan


def onset50(m, sat):
    e = np.arange(13.0, 23.0, 0.1); i = np.digitize(m, e) - 1
    for k in range(len(e) - 2, -1, -1):
        s = i == k
        if s.sum() >= 10 and sat[s].mean() >= 0.5:
            return float(e[k] + 0.05)
    return np.nan


def main():
    sets = sys.argv[1].split(',')
    outs = [RUN / 'gates' / f'satres_1211_{t}.csv' for t in ('bins', 'onsets', 'by_filter')] + [RUN / 'figs' / 'satres_1211_summary.png']
    if any(o.exists() for o in outs): raise SystemExit('satres_1211 outputs exist')
    R = pd.concat([pd.read_parquet(RUN / 'gates' / f'satres_1211_rows_{s}.parquet') for s in sets], ignore_index=True)
    R = R[R.finite & (R.mag < 20)].copy()
    j20 = pd.read_csv(RUN / 'gates' / 'bright_cut_1211.csv').rename(columns={'onset50': 'flag_onset_j20_cal'})
    j16 = pd.read_csv(RUN / 'gates' / 'satdiag_test5_L_onset.csv')[['filt', 'det', 'onset_core_mag']].assign(set='L')
    bins, ons = [], []
    CL = {'all': lambda h: h, 'unflagged': lambda h: h[~h.sat], 'saturated': lambda h: h[h.sat], 'jump': lambda h: h[h.jump]}
    for (s, f, d), h in R.groupby(['set', 'filt', 'det']):
        lo0 = np.floor(h.mag.min() / W) * W
        edges = np.arange(lo0, 20.0 + 1e-9, W)
        i = np.digitize(h.mag.to_numpy(), edges) - 1
        cut = float(h.cut.iloc[0])
        row = dict(set=s, filt=f, det=int(d), cut=cut, flag_onset_own=onset50(h.mag.to_numpy(), h.sat.to_numpy()), brightest_mag=float(h.mag.min()))
        for cl, fn in CL.items():
            for k in range(len(edges) - 1):
                hk = fn(h[i == k])
                if len(hk):
                    bins.append(dict(set=s, filt=f, det=int(d), cls=cl, lo=edges[k], centre=edges[k] + W / 2, **stats(hk)))
        Bh = pd.DataFrame([b for b in bins if (b['set'], b['filt'], b['det']) == (s, f, int(d))])
        for cl in ('all', 'unflagged'):
            ref = stats(CL[cl](h[(h.mag >= 18) & (h.mag < 20)]))
            Bc = Bh[(Bh.cls == cl) & (Bh.centre < 18)].sort_values('centre', ascending=False)
            o, reach = onset(Bc, ref)
            row[f'degr_onset_{cl}'] = o; row[f'checked_to_{cl}'] = reach
            row.update({f'ref_{cl}_{k}': ref[k] for k in ('n', 'sig_x', 'sig_y', 'mu_x', 'mu_y')})
        u = h[~h.sat]
        on_u = row['degr_onset_unflagged'] if np.isfinite(row['degr_onset_unflagged']) else row['checked_to_unflagged']
        on_a = row['degr_onset_all'] if np.isfinite(row['degr_onset_all']) else row['checked_to_all']
        row['n_add_unflagged'] = int(((u.mag >= on_u) & (u.mag < cut)).sum()) if np.isfinite(on_u) else 0
        row['n_add_all'] = int(((h.mag >= on_a) & (h.mag < cut)).sum()) if np.isfinite(on_a) else 0
        row['n_domain'] = int(h.in_domain.sum())
        ons.append(row)
    B = pd.DataFrame(bins); O = pd.DataFrame(ons)
    O = O.merge(j20[['set', 'filt', 'det', 'flag_onset_j20_cal']], on=['set', 'filt', 'det'], how='left').merge(j16, on=['set', 'filt', 'det'], how='left')
    B.to_csv(outs[0], index=False); O.to_csv(outs[1], index=False)
    agg = []
    for (s, f), q in O.groupby(['set', 'filt']):
        def mr(c):
            v = q[c].dropna(); return f'{v.median():.2f} [{v.min():.2f}..{v.max():.2f}] (n={len(v)})' if len(v) else 'n/a'
        agg.append(dict(set=s, filt=f, n_sca=len(q), cut=q.cut.iloc[0], flag_onset_own=mr('flag_onset_own'), flag_onset_j20_cal=mr('flag_onset_j20_cal'),
                        degr_onset_unflagged=mr('degr_onset_unflagged'), n_sca_no_degr_unflagged=int(q.degr_onset_unflagged.isna().sum()),
                        checked_to_unflagged=mr('checked_to_unflagged'), degr_onset_all=mr('degr_onset_all'), n_sca_no_degr_all=int(q.degr_onset_all.isna().sum()),
                        j16_onset_core=mr('onset_core_mag'), n_add_unflagged=int(q.n_add_unflagged.sum()), n_add_all=int(q.n_add_all.sum()),
                        n_domain=int(q.n_domain.sum())))
    A = pd.DataFrame(agg); A.to_csv(outs[2], index=False)
    pd.set_option('display.width', 250); print(A.to_string(index=False))
    # per set x filter figures: one panel per SCA
    for (s, f), q in O.groupby(['set', 'filt']):
        fo = RUN / 'figs' / f'satres_1211_{s}_{f}.png'
        if fo.exists(): print(f'{fo} exists; skipped'); continue
        fig, ax = plt.subplots(3, 6, figsize=(30, 14), sharex=True, sharey=True); ax = ax.ravel()
        for d in range(1, 19):
            a = ax[d - 1]; a.set_title(f'WFI{d:02d}', fontsize=10); a.axhline(1, color='0.8', lw=0.8); a.axhline(0, color='0.8', lw=0.8)
            b = B[(B.set == s) & (B.filt == f) & (B.det == d) & (B.n >= 5)]
            if b.empty: a.text(0.5, 0.5, 'no rows', transform=a.transAxes, ha='center'); continue
            for cl, ls in (('unflagged', '-'), ('saturated', '--')):
                bc = b[b.cls == cl]
                a.plot(bc.centre, bc.sig_x, ls, color='C0', lw=1.2, label=f'sigma x {cl}'); a.plot(bc.centre, bc.sig_y, ls, color='C1', lw=1.2, label=f'sigma y {cl}')
                a.plot(bc.centre, bc.mu_x, ls, color='C2', lw=1.0, label=f'mu x {cl}'); a.plot(bc.centre, bc.mu_y, ls, color='C3', lw=1.0, label=f'mu y {cl}')
            ba = b[b.cls == 'all']; a2 = a.twinx(); a2.plot(ba.centre, ba.frac_sat, ':', color='k', lw=0.9); a2.set_ylim(0, 1.05)
            if d % 6 == 0: a2.set_ylabel('SATURATED fraction (dotted)')
            else: a2.set_yticklabels([])
            r = q[q.det == d]
            if len(r):
                r = r.iloc[0]
                for v, c, lab in ((r.flag_onset_own, 'k', 'flag onset (50% SATURATED)'), (r.degr_onset_unflagged, 'm', 'degradation onset (unflagged)'),
                                  (r.cut, 'g', 'adopted cut')):
                    if np.isfinite(v): a.axvline(v, color=c, lw=1.3, ls='-.', label=lab)
            a.set_ylim(-1.5, 4); a.set_xlim(B[(B.set == s) & (B.filt == f)].lo.min() - 0.1, 20)
            if d == 1: a.legend(fontsize=7, loc='upper right')
        for a in ax[12:]: a.set_xlabel('Roman mag (AB)')
        for a in ax[::6]: a.set_ylabel('held-out Gaia pull: robust sigma / mean (detector axes)')
        fig.suptitle(f'satres_1211 set {s} {f}: held-out Gaia pulls vs magnitude per SCA (TEST images; camera fixed, full ladder fitted on '
                     f'unflagged rows fainter than the cut only); solid = unflagged, dashed = SATURATED; 0.25-mag bins, n >= 5', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    # summary: per filter, per SCA onsets
    fl = sorted(O.filt.unique()); fig, ax = plt.subplots(1, len(fl), figsize=(4 * len(fl), 6), sharey=True)
    for a, f in zip(np.atleast_1d(ax), fl):
        q = O[O.filt == f]
        for k, (s, mk) in enumerate((('L', 'o'), ('M', 's'), ('Qv', '^'))):
            z = q[q.set == s]
            if z.empty: continue
            xo = z.det + (k - 1) * 0.2
            a.scatter(xo, z.flag_onset_own, marker=mk, color='k', s=18, label=f'{s} flag onset')
            a.scatter(xo, z.degr_onset_unflagged, marker=mk, color='m', s=18, label=f'{s} degradation onset (unflagged)')
            nd = z.degr_onset_unflagged.isna()
            a.scatter(xo[nd], z.checked_to_unflagged[nd], marker=mk, facecolors='none', edgecolors='m', s=30, label=f'{s} no degradation down to (open)')
        a.axhline(q.cut.iloc[0], color='g', lw=1.5, label='adopted cut'); a.set_title(f); a.set_xlabel('SCA'); a.invert_yaxis()
    np.atleast_1d(ax)[0].set_ylabel('Roman mag (AB); brighter = up'); np.atleast_1d(ax)[0].legend(fontsize=6)
    fig.suptitle('satres_1211: per-SCA SATURATED-flag onset, astrometric degradation onset (held-out Gaia pulls) and the adopted bright cut', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(outs[3], dpi=90); plt.close(fig); print(outs[3])


if __name__ == '__main__':
    main()
