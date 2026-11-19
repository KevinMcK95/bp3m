"""11-02 late: GD-1 v4 (5D Gaia propagation in every calibration) vs v3 / v3ps1 (PM-only), side by side.  Read-only on both builds.
Outputs full/compare_v4_v3/: frames.csv (per frame: v3 / v4 bright-calibrator residual rms and floors from the .qa.csv, the v4 calibrators'
median L21-corrected parallax and parallax displacement varpi' f, the frame-centre parallax factors, and the median / CCD-rms of the
v4 - v3 calibrated position difference = the frame offset the PM-only maps had absorbed), errdiag.csv, errmodel.csv, sdss_validation.csv,
ps1_validation.csv, pm_validation.csv (held-out Gaia PM pull sd per PM-source class x span x r), gaiacmp_G.csv (held-out Gaia stars per G:
sigma_ground, pull robust sd, true error = sigma x pull sd), dpm.csv (v4 - v3 PM of held-out Gaia stars, in units of sigma), selection.csv
(held-out excess / S/N / purity / efficiency, arms p0 / p1 / p2), summary.json, fig_v4_vs_v3.png.  Usage: gd1_v4_compare.py [NPROC]"""
import sys, glob, json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; F = G / 'full'; OUT = F / 'compare_v4_v3'; OUT.mkdir(exist_ok=True); MAS = 3.6e6
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rs = lambda z: 1.4826 * np.median(np.abs(z - np.median(z))) if len(z) else np.nan
S = {}

def frame(exp):
    a3, a4 = G / f'astrom_v3/{exp}.fits', G / f'astrom_v4/{exp}.fits'
    q3, q4 = pd.read_csv(G / f'astrom_v3/{exp}.qa.csv'), pd.read_csv(G / f'astrom_v4/{exp}.qa.csv')
    r = dict(exp=exp)
    if not len(q4): return None
    r.update(band=q4.band[0], year=float(q4.year[0]), n_ccd=len(q4))
    for v, q in (('v3', q3), ('v4', q4)):
        for c in ('rms_bright_x_mas', 'rms_bright_y_mas', 'floor_x_mas', 'floor_y_mas'): r[f'{c}_{v}'] = float(q[c].median()) if len(q) else np.nan
    for c in ('cal_plx_med', 'cal_dplx_x_med', 'cal_dplx_y_med', 'pf_a', 'pf_d'): r[c] = float(q4[c].median())
    t3 = Table.read(a3, memmap=True); t4 = Table.read(a4, memmap=True); h = t4.meta
    r.update(mjd=float(h['MJD']), gaia_mjd=float(h['GAIA_MJD']), n_src_v3=len(t3), n_src_v4=len(t4), dcr_tanz=float(h.get('DCR_TANZ', np.nan)))
    for i in range(8):                                                       # joint DCR spline knots (LS g-z 0.27 ... 3.89; B4 = 0)
        r[f'dcr_b{i}_v3'] = float(t3.meta.get(f'DCR_B{i}', np.nan)); r[f'dcr_b{i}_v4'] = float(h.get(f'DCR_B{i}', np.nan))
    if len(t3) == len(t4) and len(t4):
        nat = lambda t, c: np.asarray(t[c]).astype(np.float64 if c != 'ccd' else np.int64)     # FITS columns are big-endian
        cd = np.cos(np.radians(nat(t4, 'dec')))
        dx = (nat(t4, 'ra') - nat(t3, 'ra')) * cd * MAS; dy = (nat(t4, 'dec') - nat(t3, 'dec')) * MAS
        ccd = nat(t4, 'ccd'); d = pd.DataFrame(dict(ccd=ccd, dx=dx, dy=dy)).groupby('ccd').median()
        r.update(dpos_x_med=float(np.median(dx)), dpos_y_med=float(np.median(dy)), dpos_x_ccd_rms=float(d.dx.std()), dpos_y_ccd_rms=float(d.dy.std()),
                 dpos_abs_p99=float(np.quantile(np.hypot(dx, dy), 0.99)))
    return r

def pm_strip(f):
    cols = ['gaia_id', 'gaia_fit_half', 'gaia_astrometric_params_solved', 'gaia_ruwe', 'gaia_phot_g_mean_mag', 'gaia_parallax', 'pmra', 'pmdec',
            'pm_cxx', 'pm_cyy', 'pm_cxy', 'gaia_pmra', 'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'pm_src', 'span']
    t = pd.read_parquet(f, columns=cols)
    t = t[(t.gaia_id > 0) & (t.gaia_astrometric_params_solved >= 31) & (t.gaia_ruwe < 1.4) & np.isfinite(t.gaia_pmra) & np.isfinite(t.pmra) & np.isfinite(t.pm_cxx)]
    return t

def gaiacmp(T):
    T = T.drop_duplicates('gaia_id'); T = T[~T.gaia_fit_half.astype(bool)]
    cxx = T.pm_cxx + T.gaia_pmra_error ** 2; cyy = T.pm_cyy + T.gaia_pmdec_error ** 2
    T = T.assign(G=T.gaia_phot_g_mean_mag, sg=np.sqrt((T.pm_cxx + T.pm_cyy) / 2), zx=(T.pmra - T.gaia_pmra) / np.sqrt(cxx), zy=(T.pmdec - T.gaia_pmdec) / np.sqrt(cyy))
    rows = []
    for lo in np.arange(15, 21, 0.5):
        x = T[(T.G >= lo) & (T.G < lo + 0.5)]
        if len(x) < 20: continue
        sd = 0.5 * (rs(x.zx.values) + rs(x.zy.values))
        rows.append(dict(G_lo=lo, n=len(x), sig_ground_med=x.sg.median(), pull_sd_ra=rs(x.zx.values), pull_sd_dec=rs(x.zy.values), pull_mu_ra=x.zx.median(),
                         pull_mu_dec=x.zy.median(), true_err_med=x.sg.median() * sd))
    return pd.DataFrame(rows), T

if __name__ == '__main__':
    exps = sorted(Path(p).name[:-7] for p in glob.glob(str(G / 'astrom_v4/*.qa.csv')))
    with ProcessPoolExecutor(NPROC) as ex: FR = pd.DataFrame([r for r in ex.map(frame, exps, chunksize=8) if r is not None])
    FR['doy'] = ((FR.mjd - 51544.5) % 365.25); FR.to_csv(OUT / 'frames.csv', index=False)
    ok = np.isfinite(FR.dpos_x_med)
    sx = np.polyfit(FR.cal_dplx_x_med[ok], FR.dpos_x_med[ok], 1); sy = np.polyfit(FR.cal_dplx_y_med[ok], FR.dpos_y_med[ok], 1)
    S['frames'] = dict(n=int(len(FR)), n_same_rows=int(ok.sum()), dpos_x_med_abs_med=float(FR.dpos_x_med.abs().median()), dpos_y_med_abs_med=float(FR.dpos_y_med.abs().median()),
                       dpos_max=float(np.nanmax(np.hypot(FR.dpos_x_med, FR.dpos_y_med))), slope_dpos_vs_caldplx=[float(sx[0]), float(sy[0])],
                       cal_plx_med_median=float(FR.cal_plx_med.median()),
                       rms_bright_v3=[float(FR.rms_bright_x_mas_v3.median()), float(FR.rms_bright_y_mas_v3.median())],
                       rms_bright_v4=[float(FR.rms_bright_x_mas_v4.median()), float(FR.rms_bright_y_mas_v4.median())],
                       d_rms2_median=[float(np.median(FR.rms_bright_x_mas_v4 ** 2 - FR.rms_bright_x_mas_v3 ** 2)), float(np.median(FR.rms_bright_y_mas_v4 ** 2 - FR.rms_bright_y_mas_v3 ** 2))])
    S['frames']['dcr_knot_change_median_v4_minus_v3'] = {f'b{i}': float(np.nanmedian(FR[f'dcr_b{i}_v4'] - FR[f'dcr_b{i}_v3'])) for i in range(8)}
    S['frames']['dcr_knot_change_by_band'] = {b_: {f'b{i}': float(np.nanmedian((FR[f'dcr_b{i}_v4'] - FR[f'dcr_b{i}_v3'])[FR.band == b_])) for i in (0, 6, 7)} for b_ in sorted(FR.band.unique())}
    hiplx = FR.cal_plx_med > FR.cal_plx_med.quantile(0.9)
    S['frames']['rms_bright_top10pct_plx'] = dict(v3=[float(FR.rms_bright_x_mas_v3[hiplx].median()), float(FR.rms_bright_y_mas_v3[hiplx].median())],
                                                  v4=[float(FR.rms_bright_x_mas_v4[hiplx].median()), float(FR.rms_bright_y_mas_v4[hiplx].median())])
    # CFHT held-out per-detection diagnostic + error model
    E = []
    for v, p in (('v3', G / 'calib_sdss/errdiag_v3full/errdiag_bins.csv'), ('v4', G / 'calib_sdss_v4/errdiag_v4full/errdiag_bins.csv')):
        if p.exists(): E.append(pd.read_csv(p).assign(ver=v))
    if E: pd.concat(E).to_csv(OUT / 'errdiag.csv', index=False)
    M = {}
    for v, d in (('v3', G / 'calib_sdss/errmodel'), ('v4', G / 'calib_sdss_v4/errmodel')):
        if (d / 'scale_model.json').exists(): M[v] = dict(scale=json.load(open(d / 'scale_model.json')), night=json.load(open(d / 'night_model.json')),
                                                           pairs=pd.read_csv(d / 'pairs_validation.csv').to_dict('records'), scale_bins=pd.read_csv(d / 'scale_bins.csv').to_dict('records'))
    json.dump(M, open(OUT / 'errmodel.json', 'w'), indent=1, default=float); S['errmodel_a'] = {v: m['scale']['a'] for v, m in M.items()}
    for nm, pv3, pv4 in (('sdss', G / 'calib_sdss/validation.csv', G / 'calib_sdss_v4/validation.csv'), ('ps1', G / 'calib_ps1_full/validation.csv', G / 'calib_ps1_full_v4/validation.csv')):
        if pv4.exists(): pd.concat([pd.read_csv(pv3).assign(ver='v3'), pd.read_csv(pv4).assign(ver='v4')]).to_csv(OUT / f'{nm}_validation.csv', index=False)
    for nm, p3, p4 in (('sdss_apply', G / 'calib_sdss/apply_summary.csv', G / 'calib_sdss_v4/apply_summary.csv'), ('ps1_apply', G / 'calib_ps1_full/apply_summary.csv', G / 'calib_ps1_full_v4/apply_summary.csv')):
        if p4.exists(): S[nm] = dict(v3=pd.read_csv(p3).to_dict('records'), v4=pd.read_csv(p4).to_dict('records'))
    for nm, p3, p4 in (('ps1_season', G / 'calib_ps1_full/season_model.json', G / 'calib_ps1_full_v4/season_model.json'),):
        if p4.exists(): S[nm] = dict(v3=json.load(open(p3)), v4=json.load(open(p4)))
    # PM validation (held-out Gaia)
    PV = []
    for v in ('v3ps1', 'v4ps1'):
        p = F / f'pm_scale_{v}.csv'
        if p.exists(): PV.append(pd.read_csv(p).assign(ver=v))
    if PV:
        PV = pd.concat(PV); PV.to_csv(OUT / 'pm_validation.csv', index=False)
        S['pm_pull_sd_median'] = {v: {f'{k[0]}|{k[1]}': x for k, x in d.items()} for v, d in PV.groupby(['ver', 'src', 'span_lo']).scale.median().unstack(['src', 'span_lo']).round(3).to_dict('index').items()}   # 11-03: JSON needs string keys
    # held-out Gaia per G + PM differences
    GC, TT = [], {}
    for v in ('v3ps1', 'v4ps1'):
        fs = sorted(glob.glob(str(F / f'strips_{v}/strip_*.parquet')))
        if len(fs) != 76: continue
        with ProcessPoolExecutor(NPROC) as ex: T = pd.concat(list(ex.map(pm_strip, fs)), ignore_index=True)
        g_, TT[v] = gaiacmp(T); GC.append(g_.assign(ver=v))
    if GC: pd.concat(GC).to_csv(OUT / 'gaiacmp_G.csv', index=False)
    if len(TT) == 2:
        A = TT['v3ps1'].set_index('gaia_id'); B = TT['v4ps1'].set_index('gaia_id'); ix = A.index.intersection(B.index); A, B = A.loc[ix], B.loc[ix]
        zx = (B.pmra - A.pmra) / np.sqrt(A.pm_cxx); zy = (B.pmdec - A.pmdec) / np.sqrt(A.pm_cyy)
        D = pd.DataFrame(dict(G=A.G, plx=A.gaia_parallax, dpmra=B.pmra - A.pmra, dpmdec=B.pmdec - A.pmdec, zx=zx, zy=zy, pm_src=A.pm_src))
        D.describe().to_csv(OUT / 'dpm.csv')
        S['dpm_heldout'] = dict(n=int(len(D)), med_abs_dpm=[float(D.dpmra.abs().median()), float(D.dpmdec.abs().median())],
                                med_dpm=[float(D.dpmra.median()), float(D.dpmdec.median())], p99_abs_z=[float(np.quantile(zx.abs(), .99)), float(np.quantile(zy.abs(), .99))])
    # selection
    SEL = []
    for v in ('v3ps1', 'v4ps1'):
        for arm, sfx in (('p0', ''), ('p1', '_ps1p'), ('p2', '_ps1p2')):
            p = F / f'select_final_{v}{sfx}/scores.csv'
            if not p.exists(): continue
            s_ = pd.read_csv(p); s_ = s_[(s_.norm == 'area') & (s_.pm == 'tbox') & (s_.phot == 'all') & (s_.subset == 'all')]
            n_mem = len(pd.read_csv(F / f'select_final_{v}{sfx}/members.csv')) if (F / f'select_final_{v}{sfx}/members.csv').exists() else np.nan
            SEL.append(s_.assign(ver=v, arm=arm, n_members=n_mem))
    if SEL:
        SEL = pd.concat(SEL); SEL.to_csv(OUT / 'selection.csv', index=False)
        S['selection'] = SEL[['ver', 'arm', 'score', 'N_on', 'excess', 'sE', 'SN', 'purity', 'eff', 'E_pm', 'sE_pm', 'n_members']].round(3).to_dict('records')
    json.dump(S, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    # ---- figure
    fig, ax = plt.subplots(2, 3, figsize=(19, 11)); ax = ax.ravel()
    for c, k, lab in (('C0', 'x', 'RA*'), ('C3', 'y', 'Dec')):
        ax[0].plot(FR.doy, FR[f'dpos_{k}_med'], '.', ms=3, c=c, alpha=0.6, label=f'{lab}: v4 - v3 calibrated position (median per frame)')
        ax[0].plot(FR.doy, FR[f'cal_dplx_{k}_med'], 'x', ms=3, c='k' if k == 'x' else 'grey', alpha=0.5, label=f"{lab}: median varpi' f of the calibrators")
    ax[0].set_xlabel('day of year (MJD - 51544.5 mod 365.25)'); ax[0].set_ylabel('mas'); ax[0].axhline(0, c='k', lw=0.5); ax[0].legend(fontsize=7)
    ax[0].set_title('frame offsets absorbed by the PM-only (v3) maps vs time of year', fontsize=10)
    ax[1].plot(FR.cal_dplx_x_med, FR.dpos_x_med, '.', ms=3, c='C0', label=f'RA* slope {sx[0]:.2f}'); ax[1].plot(FR.cal_dplx_y_med, FR.dpos_y_med, '.', ms=3, c='C3', label=f'Dec slope {sy[0]:.2f}')
    lim = np.nanmax(np.abs(np.r_[FR.cal_dplx_x_med, FR.cal_dplx_y_med])); ax[1].plot([-lim, lim], [-lim, lim], 'k:', lw=0.8)
    ax[1].set_xlabel("median parallax displacement of the frame's calibrators (mas)"); ax[1].set_ylabel('v4 - v3 frame offset (mas)'); ax[1].legend(fontsize=8)
    ax[1].set_title('the frame offset is the calibrators\' mean parallax displacement', fontsize=10)
    for c, k in (('C0', 'x'), ('C3', 'y')):
        ax[2].plot(FR.cal_plx_med, FR[f'rms_bright_{k}_mas_v4'] ** 2 - FR[f'rms_bright_{k}_mas_v3'] ** 2, '.', ms=3, c=c, alpha=0.6, label=f'{"RA*" if k == "x" else "Dec"}')
    ax[2].axhline(0, c='k', lw=0.5); ax[2].set_xlabel("median corrected parallax of the frame's calibrators (mas)"); ax[2].set_ylabel('rms_bright^2 (v4) - rms_bright^2 (v3)  (mas^2, median over CCDs)')
    ax[2].set_title(f"bright-calibrator residual variance change (median {S['frames']['d_rms2_median'][0]:.2f} / {S['frames']['d_rms2_median'][1]:.2f} mas^2)", fontsize=10); ax[2].legend(fontsize=8)
    if len(PV):
        for i, (v, mk) in enumerate((('v3ps1', 'o'), ('v4ps1', 's'))):
            w = PV[PV.ver == v].groupby(['src', 'span_lo']).scale.median().reset_index()
            for j, (src, ww) in enumerate(w.groupby('src')):
                ax[3].plot(ww.span_lo + 0.15 * i, ww.scale, mk + ('-' if i else '--'), c=f'C{j}', label=f'{v} {src}' if True else None)
        ax[3].axhline(1, c='k', lw=0.5); ax[3].set_xlabel('span class (yr, lower edge)'); ax[3].set_ylabel('held-out Gaia PM pull sd (median over r bins)'); ax[3].legend(fontsize=7, ncol=2)
        ax[3].set_title('held-out PM pulls by PM-source x span class', fontsize=10)
    if GC:
        GCd = pd.concat(GC)
        for v, mk in (('v3ps1', 'o--'), ('v4ps1', 's-')):
            w = GCd[GCd.ver == v]; x = w.G_lo + 0.25
            ax[4].plot(x, 0.5 * (w.pull_sd_ra + w.pull_sd_dec), mk, c='C2', label=f'{v} pull sd'); ax[4].plot(x, w.true_err_med, mk, c='C1', label=f'{v} true error (mas/yr)')
        ax[4].axhline(1, c='k', lw=0.5); ax[4].set_xlabel('Gaia G'); ax[4].legend(fontsize=8); ax[4].set_title('held-out Gaia stars: ground PM pull sd and true error', fontsize=10)
    if len(SEL):
        lab = [f'{r.ver}\n{r.arm}' for r in SEL[SEL.score == 'heldout_half'].itertuples()] if (SEL.score == 'heldout_half').any() else []
        w = SEL[SEL.score == 'heldout_half'] if lab else SEL[SEL.score == 'full']
        lab = [f'{r.ver}\n{r.arm}' for r in w.itertuples()]
        ax[5].bar(np.arange(len(w)), w.excess, yerr=w.sE, color=['C0' if v == 'v3ps1' else 'C3' for v in w.ver]); ax[5].set_xticks(np.arange(len(w))); ax[5].set_xticklabels(lab, fontsize=8)
        for i, r in enumerate(w.itertuples()): ax[5].text(i, r.excess * 0.5, f'S/N {r.SN:.1f}\npur {r.purity:.3f}\neff {r.eff:.3f}', ha='center', fontsize=7, color='w')
        ax[5].set_ylabel(f'stream excess ({w.score.iloc[0]})'); ax[5].set_title('selection (area norm, tbox PM): v3ps1 (blue) vs v4ps1 (red)', fontsize=10)
    fig.suptitle('GD-1 v4 (5D Gaia propagation, L21 zero point) vs v3 / v3ps1 (PM-only)', fontsize=12); fig.tight_layout(); fig.savefig(OUT / 'fig_v4_vs_v3.png', dpi=110)
    print(json.dumps(S, indent=1, default=float)[:6000])
