#!/usr/bin/env python3
"""11-02 diag (user: "I don't really see the spur in the new star panel ... gap near phi1=-40 filled, new gap at -32, much wider
track from -20 to -10"): coverage / depth / PM-error properties along the track and at the spur, background-ratio dependence
on per-star PM error, and the across-track width per magnitude and class, all on the PRODUCTION background model
(rho(b5, r0 bin) = (sel_off + 1/2) / control_off, spur box masked; gd1_talk_maps_gaia_vs_new.py), rebuilt from the per-star
extraction (gd1_faint_track_extract.py) and checked against select_final_v3ps1 (pm_rows / control_cells).
Outputs full/diag_faint_track_1102/: pm_stars.parquet (sig < 2.5 point sources in the footprint, |dphi2| < 3, with tboxe and the
production photometric flags joined), allcounts.parquet (all point sources per 0.05-deg cell x r0 bin), coverage_phi1.csv,
spur_*.csv, rho_sigma_class.csv, width_fits.csv, fig_cov_track.png, fig_spur_props.png, fig_rho_sigma.png, fig_width_profiles.png."""
import sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
D = L.DIAG; CELL = 0.05; SKY = 3.0; ON = 0.25; OFF = (0.75, 3.0)
cols = ['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'rr', 'sig', 's1', 's2', 'dmu1', 'dmu2', 'plx_ok', 'useg', 'gaia_id',
        'gaia_astrometric_params_solved', 'n_season_cfht', 'span_cfht', 'n_det_sdss', 'n_det_ps1', 'n_det_cfis', 'n_det_early', 'n_det_mid', 'pm_src', 'span']

def geo(df):
    p1 = (df.cell1.values + 0.5) * CELL; p2 = (df.cell2.values + 0.5) * CELL; d2 = p2 - np.polyval(L.PHI2, p1)
    df['p1c'], df['d2c'] = p1, d2; df['b5c'] = (np.floor(p1 / 5) * 5).astype(int)
    df['offc'] = (np.abs(d2) > OFF[0]) & (np.abs(d2) < OFF[1]) & ~L.spur_mask(p1, d2)
    df['i'] = np.floor(p1 / 0.5).astype(int); df['j'] = np.floor(d2 / 0.1).astype(int); return df

if not (D / 'pm_stars.parquet').exists() or not (D / 'allcounts.parquet').exists():
    PM, AC = [], []
    for f in sorted(glob.glob(str(D / 'stars/strip_*.parquet'))):
        s = pd.read_parquet(f, columns=cols)
        if not len(s): continue
        s = s[L.in_fp(s.cell1.values, s.cell2.values)]
        s['mb'] = L.mbin(s.rr.values)
        a = s.assign(pm=(s.sig < L.SIGMAX), bright=s.rr.between(19, 21)).groupby(['cell1', 'cell2', 'mb'])
        AC.append(pd.DataFrame(dict(n_all=a.size(), n_pm=a.pm.sum())).reset_index())
        PM.append(s[s.sig < L.SIGMAX]); print(Path(f).name, len(s), flush=True)
    PM = pd.concat(PM, ignore_index=True); AC = pd.concat(AC, ignore_index=True).groupby(['cell1', 'cell2', 'mb']).sum().reset_index()
    PM['tboxe'] = L.tboxe(PM.dmu1.values, PM.dmu2.values, PM.sig.values, PM.plx_ok.values.astype(bool), PM.rr.values)
    PM['ctrl'] = (np.abs(PM.dmu1) > 5) | (np.abs(PM.dmu2) > 5)
    R = pd.read_parquet(L.SEL / 'pm_rows.parquet', columns=['ra', 'dec', 'pm_tboxe', 'sky', 'p_tol1u_all', 'p_tol1u_held', 'p_tol1u_A', 'p_tol1u_B', 'half'])
    R = R[R.sky]
    PM = PM.merge(R, on=['ra', 'dec'], how='left', validate='many_to_one')   # 11-03: many_to_one (strip-boundary duplicates, L.dedup_keys); R is unique
    # checks: tboxe & |d2| < 3 rows = pm_rows sky rows with pm_tboxe (exact keys), control counts = control_cells.csv
    mine = PM[PM.tboxe & (np.abs(PM.d2) < SKY)]
    print(f'CHECK tboxe: mine {len(mine)}, pm_rows sky & pm_tboxe {int(R.pm_tboxe.sum())}, mine without pm_rows flag {int(mine.pm_tboxe.isna().sum())}, '
          f'flag disagreement {int((mine.pm_tboxe == False).sum())}', flush=True)
    if mine.pm_tboxe.isna().any() or len(mine) != int(R.pm_tboxe.sum()): raise RuntimeError('tboxe reconstruction does not match pm_rows')
    CS = pd.read_csv(L.SEL / 'control_cells.csv')
    mc = PM[PM.ctrl & (np.abs(PM.d2) < SKY)].groupby(['cell1', 'cell2', 'mb']).size().rename('mine')
    cmp_ = CS.set_index(['cell1', 'cell2', 'mb']).n.to_frame().join(mc, how='outer').fillna(0)
    print(f'CHECK control: control_cells {int(cmp_.n.sum())} vs mine {int(cmp_.mine.sum())}, cells differing {int((cmp_.n != cmp_.mine).sum())}', flush=True)
    print(cmp_[cmp_.n != cmp_.mine].to_string(), flush=True)
    if (cmp_.n != cmp_.mine).sum() > 2 or cmp_.n.sum() != cmp_.mine.sum(): raise RuntimeError('control reconstruction does not match control_cells.csv')
    for c in ('p_tol1u_all', 'p_tol1u_held', 'p_tol1u_A', 'p_tol1u_B', 'pm_tboxe'): PM[c] = PM[c].fillna(False).astype(bool)
    PM['half'] = np.where((np.floor(PM.phi1 / 5).astype(int)) % 2 == 0, 'A', 'B')
    PM.to_parquet(D / 'pm_stars.parquet', index=False); AC.to_parquet(D / 'allcounts.parquet', index=False)
PM = geo(pd.read_parquet(D / 'pm_stars.parquet')); AC = geo(pd.read_parquet(D / 'allcounts.parquet'))
PM = PM[np.abs(PM.d2c) < SKY]; AC = AC[np.abs(AC.d2c) < SKY]
PM['gaia_pm'] = (PM.gaia_id > 0) & PM.gaia_astrometric_params_solved.isin([31, 95])
PM['sel'] = PM.tboxe & PM.p_tol1u_all & (np.abs(PM.d2) < SKY)
S = PM[PM.sel]; CT = PM[PM.ctrl]
print(f'selected {len(S)} (v3ps1 talk figure 8,710), on-track |d2|<0.25 {int((np.abs(S.d2) < ON).sum())}; control {len(CT)}', flush=True)

def rho_table(Ssel, CT, keys, offm_s=None, offm_c=None):
    offm_s = Ssel.offc if offm_s is None else offm_s; offm_c = CT.offc if offm_c is None else offm_c
    so = Ssel[offm_s].groupby(keys).size().rename('n_sel'); co = CT[offm_c].groupby(keys).size().rename('n_ctl')
    RH = pd.concat([so, co], axis=1).fillna(0); RH = RH[RH.n_ctl >= 10]
    RH['rho'] = (RH.n_sel + 0.5) / RH.n_ctl; RH['vrho'] = (RH.n_sel + 0.5) / RH.n_ctl ** 2 + RH.rho ** 2 / RH.n_ctl; return RH
def bkg(CT, RH, keys):
    c = CT[list(dict.fromkeys(keys + ['i', 'j', 'cell1', 'cell2', 'p1c', 'd2c', 'mb', 'offc', 'rr', 'sig']))].merge(RH[['rho', 'vrho']], left_on=keys, right_index=True, how='left')
    c['B'] = c.rho; c['nanr'] = c.rho.isna(); return c
CLS = dict(gaia_pm=(lambda d: d.gaia_pm & (d.rr < 21)), new=(lambda d: ~d.gaia_pm))
def class_bkg(cls, keys=('b5c', 'mb')):
    keys = list(keys); s = S[CLS[cls](S)]; ct = CT[CT.rr < 21] if cls == 'gaia_pm' else CT
    RH = rho_table(s, ct, keys); return s, bkg(ct, RH, keys), RH
def grid(s, c, by):
    N = s.groupby(by).size().rename('N'); g = c.groupby(by).agg(B=('B', 'sum'), vB=('vrho', 'sum'), nan=('nanr', 'sum'), ctl=('B', 'size'))
    T = pd.concat([N, g], axis=1).fillna({'N': 0}); return T
# vB above sums vrho per control star = Var(B) only if all stars share one rho -> correct form: sum over keys n_k^2 vrho_k
def grid_v(s, c, by, keys=('b5c', 'mb')):
    keys = list(keys); N = s.groupby(by).size().rename('N')
    gg = c.groupby(by + keys).agg(n=('B', 'size'), rho=('rho', 'first'), vrho=('vrho', 'first'), nan=('nanr', 'sum'))
    gg['B'] = gg.n * gg.rho; gg['vB'] = gg.n ** 2 * gg.vrho
    g = gg.groupby(level=list(range(len(by)))).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan=('nan', 'sum'), ctl=('n', 'sum'))
    return pd.concat([N, g], axis=1).fillna({'N': 0})

# ---------------- coverage along the track (Q2) ----------------
s_g, c_g, RH_g = class_bkg('gaia_pm'); s_n, c_n, RH_n = class_bkg('new')
for d_ in (s_g, s_n, c_g, c_n): d_['on'] = np.abs(d_.d2c) < ON
on_g = grid_v(s_g[s_g.on], c_g[c_g.on], ['i']); on_n = grid_v(s_n[s_n.on], c_n[c_n.on], ['i'])
AC['on'] = np.abs(AC.d2c) < ON
cov = []
area = AC[AC.mb == AC.mb].groupby(['i', 'cell1', 'cell2']).size().reset_index().assign(on=lambda x: np.abs((x.cell2 + 0.5) * CELL - np.polyval(L.PHI2, (x.cell1 + 0.5) * CELL)) < ON)
A_on = area[area.on].groupby('i').size() * CELL ** 2
PMon = PM[np.abs(PM.d2c) < ON]
for i in sorted(set(AC.i)):
    a = AC[(AC.i == i) & AC.on]; p = PMon[PMon.i == i]; row = dict(phi1=(i + 0.5) * 0.5, area_on=float(A_on.get(i, 0)))
    for lo, hi, nm in ((19, 21, '19_21'), (21, 22, '21_22'), (22, 23, '22_23'), (23, 24.5, '23_245')):
        mbs = [k for k in range(9) if L.MBE[k] >= lo and L.MBE[k + 1] <= hi]; aa = a[a.mb.isin(mbs)]
        row[f'n_all_{nm}'] = int(aa.n_all.sum()); row[f'n_pm_{nm}'] = int(aa.n_pm.sum())
        pp = p[(p.rr >= lo) & (p.rr < hi)]; row[f'medsig_{nm}'] = float(pp.sig.median()) if len(pp) else np.nan
        row[f'nseas_{nm}'] = float(pp.n_season_cfht.median()) if len(pp) else np.nan
        row[f'span_{nm}'] = float(pp.span.median()) if len(pp) else np.nan
        row[f'fsdss_{nm}'] = float((pp.n_det_sdss > 0).mean()) if len(pp) else np.nan
        row[f'fps1_{nm}'] = float((pp.n_det_ps1 > 0).mean()) if len(pp) else np.nan
    for nm, T in (('gaia', on_g), ('new', on_n)):
        if i in T.index: row[f'N_{nm}'], row[f'B_{nm}'], row[f'vB_{nm}'], row[f'ctl_{nm}'] = T.loc[i, ['N', 'B', 'vB', 'ctl']]
    cov.append(row)
COV = pd.DataFrame(cov); COV.to_csv(D / 'coverage_phi1.csv', index=False)
fig, ax = plt.subplots(5, 1, figsize=(14, 14), sharex=True, layout='constrained')
for nm, c in (('gaia', 'C0'), ('new', 'C3')):
    e = COV[f'N_{nm}'] - COV[f'B_{nm}']; se = np.sqrt(COV[f'N_{nm}'] + 0.75 + COV[f'vB_{nm}'])
    ax[0].errorbar(COV.phi1, e, yerr=se, fmt='o-', ms=3, lw=0.6, c=c, label=f'{"Gaia-PM (r0<21)" if nm == "gaia" else "new"}: N - B on track (production model)')
ax[0].axhline(0, c='k', lw=0.5); ax[0].set_ylabel('excess per 0.5 deg'); ax[0].legend(fontsize=8)
for nm, c in (('19_21', 'k'), ('21_22', 'C0'), ('22_23', 'C1'), ('23_245', 'C3')):
    ax[1].semilogy(COV.phi1, COV[f'n_all_{nm}'] / COV.area_on.clip(1e-9), '-', c=c, lw=1, label=f'r0 {nm.replace("_", "-").replace("245", "24.5")}: all point sources')
    ax[1].semilogy(COV.phi1, COV[f'n_pm_{nm}'] / COV.area_on.clip(1e-9), '--', c=c, lw=1)
    ax[2].plot(COV.phi1, COV[f'n_pm_{nm}'] / COV[f'n_all_{nm}'].clip(1), '-', c=c, lw=1, label=f'r0 {nm}')
    ax[3].plot(COV.phi1, COV[f'medsig_{nm}'], '-', c=c, lw=1)
    ax[4].plot(COV.phi1, COV[f'nseas_{nm}'], '-', c=c, lw=1)
ax[1].set_ylabel('on-track stars / deg$^2$\n(solid all, dashed with PM)'); ax[1].legend(fontsize=7, ncol=4)
ax[2].set_ylabel('fraction with a PM\n(sigma < 2.5)'); ax[3].set_ylabel('median sigma_mu\n(PM stars)'); ax[4].set_ylabel('median CFHT seasons\n(PM stars)')
ax[4].set_xlabel('$\\varphi_1$ (deg)')
for a in ax:
    for x in (-40, -32, -20): a.axvline(x, c='0.6', lw=0.6, ls=':')
    a.axvspan(-36, -26, color='C2', alpha=0.06, lw=0)
fig.suptitle(f'GD-1 on-track (|dphi2| < 0.25) coverage per 0.5 deg, {L.FT_BUILD}; dotted -40 / -32 / -20, green = spur phi1 range', fontsize=10)
fig.savefig(D / 'fig_cov_track.png', dpi=110); plt.close(fig)

# ---------------- spur (Q1) ----------------
SB = dict(p1=(-36, -26), d2=(0.5, 1.6))
def region(df, kind, p1=SB['p1']):
    m = (df.p1c >= p1[0]) & (df.p1c < p1[1])
    if kind == 'spur': return m & (df.d2c >= SB['d2'][0]) & (df.d2c < SB['d2'][1])
    if kind == 'on': return m & (np.abs(df.d2c) < ON)
    if kind == 'off': return m & df.offc
    if kind == 'mirror': return m & (df.d2c <= -SB['d2'][0]) & (df.d2c > -SB['d2'][1])
rows = []
for kind in ('spur', 'on', 'mirror', 'off'):
    a = AC[region(AC, kind)]; p = PM[region(PM, kind)]; ar = len(a.groupby(['cell1', 'cell2'])) * CELL ** 2
    for lo, hi in ((16, 21), (21, 22), (22, 23), (23, 24.5)):
        mbs = [k for k in range(9) if L.MBE[k] >= lo and L.MBE[k + 1] <= hi]; aa = a[a.mb.isin(mbs)]; pp = p[(p.rr >= lo) & (p.rr < hi)]
        rows.append(dict(region=kind, r0=f'{lo}-{hi}', area=ar, dens_all=aa.n_all.sum() / ar, dens_pm=aa.n_pm.sum() / ar, f_pm=aa.n_pm.sum() / max(aa.n_all.sum(), 1),
                         sig_q25=pp.sig.quantile(.25), sig_med=pp.sig.median(), sig_q75=pp.sig.quantile(.75), nseas_med=pp.n_season_cfht.median(),
                         span_med=pp.span.median(), f_sdss=(pp.n_det_sdss > 0).mean(), f_ps1=(pp.n_det_ps1 > 0).mean(), f_gaia_used=pp.useg.mean()))
SP = pd.DataFrame(rows); SP.to_csv(D / 'spur_coverage.csv', index=False); print(SP.round(3).to_string(index=False))
# excess in the spur box and on-track, per class, production model
ex = []
for cls, (s_, c_) in dict(gaia_pm=(s_g, c_g), new=(s_n, c_n)).items():
    for kind in ('spur', 'on', 'mirror'):
        ss = s_[region(s_, kind)]; cc = c_[region(c_, kind)]
        g = grid_v(ss.assign(k=0), cc.assign(k=0), ['k']); N, B, vB = (g.N.sum(), g.B.sum(), g.vB.sum()) if len(g) else (0, 0, 0)
        ex.append(dict(cls=cls, region=kind, N=int(N), B=B, excess=N - B, err=np.sqrt(N + vB), ctl=int(len(cc))))
EX = pd.DataFrame(ex); EX.to_csv(D / 'spur_excess_production.csv', index=False); print(EX.round(2).to_string(index=False))

# ---------------- rho vs per-star PM error at fixed r0 (Q1b, Q4) ----------------
SIGE = np.array([0, 0.3, 0.75, 1.25, 1.75, 2.5])
for d_ in (S, CT): d_['sc'] = np.digitize(d_.sig.values, SIGE) - 1
rr_ = []
for cls in ('gaia_pm', 'new'):
    s = S[CLS[cls](S)]; ct = CT[CT.rr < 21] if cls == 'gaia_pm' else CT
    T = rho_table(s, ct, ['mb', 'sc']); T = T.reset_index(); T['cls'] = cls; rr_.append(T)
RS = pd.concat(rr_); RS.to_csv(D / 'rho_sigma_class.csv', index=False)
print(RS[RS.cls == 'new'].pivot(index='mb', columns='sc', values='rho').round(4).to_string())
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
for k in range(9):
    t = RS[(RS.cls == 'new') & (RS.mb == k)]
    if len(t): ax[0].errorbar(0.5 * (SIGE[t.sc] + SIGE[t.sc + 1]) + 0.01 * k, t.rho, yerr=np.sqrt(t.vrho), fmt='o-', ms=3, lw=0.8, label=f'r0 {L.MBE[k]}-{L.MBE[k + 1]}')
ax[0].set_xlabel('per-star sigma_mu (mas/yr)'); ax[0].set_ylabel('rho = selected / control (off-stream, all phi1)'); ax[0].set_yscale('log'); ax[0].legend(fontsize=7, ncol=2)
ax[0].set_title('new class: background ratio vs PM error at fixed r0', fontsize=9)
# fraction of control stars per sigma class: spur box vs its 5-deg bins' off-stream region vs on-track
for kind, c in (('spur', 'C3'), ('on', 'k'), ('off', 'C0')):
    ct = CT[region(CT, kind) & (CT.rr >= 21)]; h = np.bincount(ct.sc, minlength=5) / max(len(ct), 1)
    ax[1].plot(0.5 * (SIGE[:-1] + SIGE[1:]), h, 'o-', c=c, label=f'{kind} (r0 >= 21 control, n={len(ct)})')
ax[1].set_xlabel('sigma_mu class'); ax[1].set_ylabel('fraction of control stars'); ax[1].legend(fontsize=8); ax[1].set_title('phi1 -36..-26: PM-error mix of faint control stars', fontsize=9)
fig.savefig(D / 'fig_rho_sigma.png', dpi=120); plt.close(fig)

# ---------------- across-track width (Q3) ----------------
def gfit(x, y, e):
    f = lambda x, A, mu, s, c: A * np.exp(-0.5 * ((x - mu) / s) ** 2) + c
    try:
        p, C = curve_fit(f, x, y, p0=[max(y.max(), 1), 0, 0.15, 0], sigma=e, absolute_sigma=True, bounds=([0, -0.5, 0.03, -50], [1e4, 0.5, 1.5, 50]))
        return p, np.sqrt(np.diag(C)), float((((y - f(x, *p)) / e) ** 2).sum()), len(x) - 4
    except Exception as ex_: return [np.nan] * 4, [np.nan] * 4, np.nan, 0
W = []; PROF = {}
for (p1lo, p1hi) in ((-50, -40), (-40, -30), (-30, -20), (-20, -10), (-10, 0)):
    for cls, (s_, c_), mags in (('gaia_pm', (s_g, c_g), [(16, 21)]), ('new', (s_n, c_n), [(16, 21), (21, 22), (22, 23), (23, 24.5), (21, 24.5)])):
        for lo, hi in mags:
            for sgl, sgh in ((0, 2.5), (0, 1.0), (1.0, 2.5)):
                if (sgl, sgh) != (0, 2.5) and not (cls == 'new' and (lo, hi) == (21, 24.5)): continue
                ss = s_[(s_.p1c >= p1lo) & (s_.p1c < p1hi) & (s_.rr >= lo) & (s_.rr < hi) & (s_.sig >= sgl) & (s_.sig < sgh)]
                cc = c_[(c_.p1c >= p1lo) & (c_.p1c < p1hi) & (c_.mb.isin([k for k in range(9) if L.MBE[k] >= lo and L.MBE[k + 1] <= hi]))]
                # background for a PM-error sub-class: production rho (all sigma) applied to all control -> biased; so only the full sigma range uses B
                g = grid_v(ss, cc, ['j']).reindex(range(-30, 30)).fillna({'N': 0})
                if (sgl, sgh) != (0, 2.5):   # sigma split: background from the class's own off-stream rho(b5, mb) on control of the same sigma range
                    ct2 = CT[(CT.sig >= sgl) & (CT.sig < sgh) & ((CT.rr < 21) if cls == 'gaia_pm' else True)]
                    sall = S[CLS[cls](S) & (S.sig >= sgl) & (S.sig < sgh)]; RH2 = rho_table(sall, ct2, ['b5c', 'mb']); c2 = bkg(ct2, RH2, ['b5c', 'mb'])
                    c2 = c2[(c2.p1c >= p1lo) & (c2.p1c < p1hi) & (c2.mb.isin([k for k in range(9) if L.MBE[k] >= lo and L.MBE[k + 1] <= hi]))]
                    g = grid_v(ss, c2, ['j']).reindex(range(-30, 30)).fillna({'N': 0})
                x = (g.index.values + 0.5) * 0.1; y = (g.N - g.B).values; e = np.sqrt(g.N.values + 0.75 + g.vB.fillna(0).values)
                ok = np.isfinite(y); p, pe, chi, dof = gfit(x[ok], y[ok], e[ok])
                core = np.abs(x) < 0.25; wing = (np.abs(x) > 0.3) & (np.abs(x) < 1.0)
                W.append(dict(phi1=f'{p1lo}..{p1hi}', cls=cls, r0=f'{lo}-{hi}', sig=f'{sgl}-{sgh}', N=int(g.N.sum()), excess_core=float(np.nansum(y[core & ok])),
                              excess_wing_0p3_1=float(np.nansum(y[wing & ok])), err_wing=float(np.sqrt(np.nansum(e[wing & ok] ** 2))),
                              A=p[0], mu=p[1], sigma=p[2], e_sigma=pe[2], c=p[3], chi2=chi, dof=dof))
                PROF[(p1lo, cls, lo, hi, sgl, sgh)] = (x, y, e)
WT = pd.DataFrame(W); WT.to_csv(D / 'width_fits.csv', index=False); print(WT.round(3).to_string(index=False))
fig, ax = plt.subplots(2, 5, figsize=(22, 8), layout='constrained', sharex=True)
for c_, p1lo in enumerate((-50, -40, -30, -20, -10)):
    for (cls, lo, hi, sgl, sgh), col in ((('gaia_pm', 16, 21, 0, 2.5), 'C0'), (('new', 21, 22, 0, 2.5), 'C1'), (('new', 22, 23, 0, 2.5), 'C2'), (('new', 23, 24.5, 0, 2.5), 'C3')):
        x, y, e = PROF[(p1lo, cls, lo, hi, sgl, sgh)]; ax[0, c_].errorbar(x, y, yerr=e, fmt='o-', ms=2, lw=0.6, c=col, label=f'{cls} r0 {lo}-{hi}')
    for (sgl, sgh), col in (((0, 1.0), 'C4'), ((1.0, 2.5), 'C5')):
        x, y, e = PROF[(p1lo, 'new', 21, 24.5, sgl, sgh)]; ax[1, c_].errorbar(x, y, yerr=e, fmt='o-', ms=2, lw=0.6, c=col, label=f'new r0 21-24.5, sigma {sgl}-{sgh}')
    for a in ax[:, c_]: a.axhline(0, c='k', lw=0.5); a.axvspan(-ON, ON, color='0.9', lw=0); a.set_title(f'phi1 {p1lo}..{p1lo + 10}', fontsize=9)
    ax[1, c_].set_xlabel('$\\Delta\\varphi_2$ (deg)')
ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7); ax[0, 0].set_ylabel('N - B per 0.1 deg (production rho)'); ax[1, 0].set_ylabel('N - B per 0.1 deg (rho per sigma class)')
fig.suptitle('Across-track excess profiles (production background), per 10-deg phi1 range; grey = on-track band', fontsize=10)
fig.savefig(D / 'fig_width_profiles.png', dpi=100); plt.close(fig)
print('done', flush=True)
