#!/usr/bin/env python3
"""11-02 follow-up arm "sf2" (user ~21:25): (1) a Gaia-only PM arm, (2) the selection-level gain over Gaia alone on held-out Gaia stars,
(3) the new-star map extended to r0 24.5 and the Gaia-PM class widened to every Gaia-PM star.  Background model = Csd of
gd1_faint_track_arm.py (rho(phi1 2.5-deg kernel, r0 bin, sigma class x depth class), shrinkage to rho_bar, spur box masked), plus P for
reference.  Selection function = injections v2 (gd1_faint_track_ext.py) on 0.25-deg blocks:
  gaia_pm   (best-of PM, Gaia 5p/6p)         cls 1 x D                r0 16-24.5 (was 16-21)
  gaia_only (Gaia DR3 PM only, gok)          cls 2 x D                r0 16-24.5; selected tboxe_Gaia & tol1u; control = gok, sigma_Gaia < 2.5,
                                                                      |dmu_Gaia| > 5; sigma class from sigma_Gaia
  new       (no Gaia 5p/6p)                  cls 0 x D (r0 < 23), cls 11 (r0 23-24.5: strict CFHT-morphology templates)
Parents (selected, control and templates alike): r0 < 23 LS-PSF; r0 >= 23 strict CFHT star (|spread| < 2.5 spreaderr + 0.0005,
spreaderr < 0.003, >= 2 CFHT r detections).  The cls 11 choice for r0 >= 23 was fixed before looking at its validation; the 22-23
overlap compares cls 10 / 11 / 12 with cls 0 x D per block.
Outputs full/diag_faint_track_1102/arm_sf2/ and analysis/fig_gd1_talk_maps_gaia_vs_new_v3ps1_sf2{,_dark}.png,
analysis/fig_gd1_talk_maps_gaiaonly_v3ps1_sf2{,_dark}.png (new names)."""
import sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from functools import partial
from scipy.ndimage import gaussian_filter, gaussian_filter1d
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
D = L.DIAG; OUT = D / 'arm_sf2'; OUT.mkdir(exist_ok=True); AN = L.G['G'] / 'analysis'
CELL, SKY, ON, OFF, B1, B2, S_MIN, KSIG = 0.05, 3.0, 0.25, (0.75, 3.0), 0.5, 0.1, 0.10, 2.5
SIGE = np.array([0, 0.3, 0.75, 1.25, 1.75, 2.5]); NSC = len(SIGE) - 1
MASK = dict(p1=(-36, -24), d2=(0.4, 2.0))
def offmask(p1, d2): return (np.abs(d2) > OFF[0]) & (np.abs(d2) < OFF[1]) & ~L.spur_mask(p1, d2, MASK)
def geo(df):
    p1 = (df.cell1.values + 0.5) * CELL; d2 = (df.cell2.values + 0.5) * CELL - np.polyval(L.PHI2, p1)
    df['p1c'], df['d2c'] = p1, d2; df['b5c'] = (np.floor(p1 / 5) * 5).astype(int); df['h05'] = np.floor(p1 / 0.5).astype(int)
    df['i'] = np.floor(p1 / B1).astype(int); df['j'] = np.floor(d2 / B2).astype(int); df['k1'] = np.floor(df.cell1 / 5).astype(int); df['k2'] = np.floor(df.cell2 / 5).astype(int); return df
# ---------------- master table: pm_stars + Gaia-only columns + parent flags ----------------
PM = geo(pd.read_parquet(D / 'pm_stars.parquet')); PM = PM[np.abs(PM.d2c) < SKY].reset_index(drop=True)
GX = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'ext/gaia_strip_*.parquet'))) if len(pd.read_parquet(f, columns=None).columns)], ignore_index=True)
GX = GX[['ra', 'dec', 'gok', 'gsig', 'gdmu1', 'gdmu2', 'tboxe_g', 'ctrl_g', 'tboxe_b', 'p_all', 'p_held', 'gaia_fit_half', 'gaia_phot_g_mean_mag']]
FL = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'ext/flags_strip_*.parquet'))) if len(pd.read_parquet(f).columns)], ignore_index=True)
ST = []; KEY = PM[['ra', 'dec']].drop_duplicates()   # 11-03: strip-boundary duplicates (no-op on v3ps1)
for f in sorted(glob.glob(str(L.G['O'] / L.STRIPS / 'strip_*.parquet'))):
    x = pd.read_parquet(f, columns=['ra', 'dec', 'spreaderr', 'n_det_r']); ST.append(x.merge(KEY, on=['ra', 'dec'], how='inner'))
ST = pd.concat(ST, ignore_index=True)
PM = PM.merge(L.dedup_keys(FL, 'arm2 FL'), on=['ra', 'dec'], how='left', validate='many_to_one').merge(L.dedup_keys(GX, 'arm2 GX'), on=['ra', 'dec'], how='left', validate='many_to_one')   # 11-03: strip-boundary duplicates
PM = PM.merge(L.dedup_keys(ST, 'arm2 ST'), on=['ra', 'dec'], how='left', validate='many_to_one'); del ST
if PM.ls_psf.isna().any(): raise RuntimeError('PM rows without parent flags')
for c in ('ls_psf', 'cfht_star', 'gok', 'tboxe_g', 'ctrl_g', 'tboxe_b', 'p_all', 'p_held', 'gaia_fit_half'): PM[c] = PM[c].fillna(False).astype(bool)
chk = PM[PM.tboxe]; bad = int((chk.p_all != chk.p_tol1u_all).sum()) + int((chk.p_held != chk.p_tol1u_held).sum()) + int((PM.tboxe != PM.tboxe_b).sum())
print(f'CHECK ext phot / tboxe flags vs production: {bad} disagreements', flush=True)
if bad: raise RuntimeError('ext flags disagree with production')
PM['strict'] = PM.cfht_star & (PM.spreaderr < 0.003) & (PM.n_det_r.fillna(0) >= 2)
PM['parent'] = (PM.ls_psf & (PM.rr < 23)) | (PM.strict & (PM.rr >= 23))
PM['gaia_pm'] = (PM.gaia_id > 0) & PM.gaia_astrometric_params_solved.isin([31, 95])
# depth class (as arm Csd) and sigma classes
AC = pd.read_parquet(D / 'allcounts.parquet'); AC['k1'] = np.floor(AC.cell1 / 5).astype(int); AC['k2'] = np.floor(AC.cell2 / 5).astype(int)
ncell = AC[['k1', 'k2', 'cell1', 'cell2']].drop_duplicates().groupby(['k1', 'k2']).size()
DEP = (AC[AC.mb == 7].groupby(['k1', 'k2']).n_pm.sum().reindex(ncell.index).fillna(0) / (ncell * CELL ** 2)).rename('pm_dens_22_23')
PM = PM.merge(DEP, left_on=['k1', 'k2'], right_index=True, how='left'); PM['dc'] = np.digitize(PM.pm_dens_22_23.fillna(0).values, [100, 300])
PM['sc_b'] = np.clip(np.digitize(PM.sig.values, SIGE) - 1, 0, NSC - 1); PM['sc_g'] = np.clip(np.digitize(PM.gsig.fillna(9).values, SIGE) - 1, 0, NSC - 1)
PM['side'] = np.sign(PM.d2c).astype(int); inb = np.abs(PM.d2) < SKY
PM['sel_b'] = PM.tboxe & PM.p_tol1u_all & inb; PM['selh_b'] = PM.tboxe & PM.p_tol1u_held & inb; PM['pm_b'] = PM.tboxe & inb
PM['sel_g'] = PM.tboxe_g & PM.p_all & inb; PM['selh_g'] = PM.tboxe_g & PM.p_held & inb; PM['pm_g'] = PM.tboxe_g & inb
print(f'PM stars {len(PM)}; parent {int(PM.parent.sum())}; best-of selected {int(PM.sel_b.sum())} (parent {int((PM.sel_b & PM.parent).sum())}; r0>=23 {int((PM.sel_b & (PM.rr >= 23)).sum())}, of which strict {int((PM.sel_b & PM.parent & (PM.rr >= 23)).sum())}); '
      f'Gaia-only selected {int(PM.sel_g.sum())}; Gaia-PM best-of selected {int((PM.sel_b & PM.gaia_pm).sum())} (ground PM used {int((PM.sel_b & PM.gaia_pm & ~PM.useg).sum())}; r0>=21 {int((PM.sel_b & PM.gaia_pm & (PM.rr >= 21)).sum())})', flush=True)
H05 = np.arange(int(np.floor(-65 / 0.5)) - 12, int(np.ceil(3 / 0.5)) + 13)
def rho_P(s, c, offs, offc, col=None, ncls=None):
    so = s[offs].groupby(['b5c', 'mb']).size().rename('n_sel'); co = c[offc].groupby(['b5c', 'mb']).size().rename('n_ctl')
    R = pd.concat([so, co], axis=1).fillna(0); R = R[R.n_ctl >= 10]
    R['rho'] = (R.n_sel + 0.5) / R.n_ctl; R['vrho'] = (R.n_sel + 0.5) / R.n_ctl ** 2 + R.rho ** 2 / R.n_ctl
    return lambda d: d[['b5c', 'mb']].merge(R[['rho', 'vrho']], left_on=['b5c', 'mb'], right_index=True, how='left')[['rho', 'vrho']].values
def rho_Cs(s, c, offs, offc, col='scd', ncls=NSC * 3):
    ns = np.zeros((len(H05), 9, ncls)); nc = np.zeros_like(ns)
    for arr, d in ((ns, s[offs]), (nc, c[offc])): np.add.at(arr, (d.h05.values - H05[0], d.mb.values, d[col].values), 1)
    rb = (ns.sum(0) + 0.5) / np.clip(nc.sum(0), 1, None)
    sk = gaussian_filter1d(ns, KSIG / 0.5, axis=0, mode='constant'); ck = gaussian_filter1d(nc, KSIG / 0.5, axis=0, mode='constant')
    kmax = gaussian_filter1d(np.eye(len(H05))[len(H05) // 2], KSIG / 0.5, mode='constant').max(); se, ce = sk / kmax, ck / kmax
    den = ce + 1 / rb[None]; rho = (se + 1) / den; vrho = (se + 1) / den ** 2 + rho ** 2 / den
    def f(d):
        h = np.clip(d.h05.values - H05[0], 0, len(H05) - 1); return np.stack([rho[h, d.mb.values, d[col].values], vrho[h, d.mb.values, d[col].values]], 1)
    return f
MODELS = dict(P=rho_P, Csd=rho_Cs)
# class definitions: (selected flag, held-out selected flag, PM-only flag, control mask, sigma-class column, template cls, r0 range)
CL = {'gaia_pm': dict(sel='sel_b', selh='selh_b', pm='pm_b', cls=lambda d: d.gaia_pm, ctl=lambda d: d.ctrl, sc='sc_b', t=1, lab='Gaia DR3 stars (best single PM)'),
      'gaia_only': dict(sel='sel_g', selh='selh_g', pm='pm_g', cls=lambda d: d.gok, ctl=lambda d: d.ctrl_g, sc='sc_g', t=2, lab='Gaia DR3 stars, Gaia PM only'),
      'new': dict(sel='sel_b', selh='selh_b', pm='pm_b', cls=lambda d: ~d.gaia_pm, ctl=lambda d: d.ctrl, sc='sc_b', t=0, lab='No Gaia proper motion (new)')}
def sets(cname, selcol, extra=None):
    C = CL[cname]; base = PM.parent & (extra if extra is not None else True)
    s = PM[base & PM[C[selcol]] & C['cls'](PM)].copy(); c = PM[base & C['ctl'](PM)].copy()
    for d in (s, c): d['scd'] = d[C['sc']] * 3 + d.dc
    return s, c
def with_rho(c, f):
    rv = f(c); return c.assign(rho=rv[:, 0], vrho=rv[:, 1], nan=~np.isfinite(rv[:, 0]))
def bgrid(c, by):
    g = c.groupby(by + ['mb', 'scd', 'h05'], observed=True).agg(n=('rho', 'size'), rho=('rho', 'first'), vrho=('vrho', 'first'), nan=('nan', 'sum'))
    g['B'] = g.n * g.rho; g['vB'] = g.n ** 2 * g.vrho
    return g.groupby(level=list(range(len(by)))).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan=('nan', 'sum'), ctl=('n', 'sum'))
def cell_table(cname, mname, selcol, extra=None):
    s, c = sets(cname, selcol, extra); f = MODELS[mname](s, c, offmask(s.p1c.values, s.d2c.values), offmask(c.p1c.values, c.d2c.values))
    c = with_rho(c, f); N = s.groupby(['cell1', 'cell2', 'mb']).size().rename('N'); Bc = bgrid(c, ['cell1', 'cell2', 'mb'])
    T = pd.concat([N, Bc], axis=1).fillna({'N': 0, 'B': 0, 'vB': 0, 'ctl': 0, 'nan': 0}); T.index.names = ['cell1', 'cell2', 'mb']; return T.reset_index()

# ---------------- selection function v2 on 0.25-deg blocks ----------------
INJ = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'inject_v2/S_*.parquet'))) if len(pd.read_parquet(f).columns)], ignore_index=True)
INJ['k1'] = np.floor(INJ.cell1 / 5).astype(int); INJ['k2'] = np.floor(INJ.cell2 / 5).astype(int)
LD = pd.read_parquet(D / 'ls_detection.parquet'); LD['k1'] = np.floor(LD.cell1 / 5).astype(int); LD['k2'] = np.floor(LD.cell2 / 5).astype(int)
DB = LD.groupby(['k1', 'k2', 'mb'])[['n_ls', 'n_parent']].sum(); DB['D'] = (DB.n_parent / DB.n_ls.replace(0, np.nan)).clip(upper=1.0)
BL = INJ.groupby(['k1', 'k2', 'mb', 'cls'])[['w', 'w2', 'pm', 'prod', 'held', 'n']].sum()
for a in ('pm', 'prod', 'held'): BL[f'S_{a}'] = BL[a] / BL.w.clip(1e-12)
BL = BL.join(DB[['D']], on=['k1', 'k2', 'mb'])
lsc = BL.index.get_level_values('cls').isin([0, 1, 2]); BL['Dx'] = np.where(lsc, BL.D.fillna(0.0), 1.0)    # CFHT templates: parent = CFHT detections
for a in ('prod', 'held', 'pm'): BL[f'S_{a}_tot'] = BL[f'S_{a}'] * BL.Dx
BL.to_parquet(OUT / 'selection_blocks.parquet')
# validation of the CFHT-template S at r0 22-23 (mb 7) against LS-template S x D, per block (blocks with >= 30 templates in both)
V = []
B7 = BL.xs(7, level='mb')
ref = B7.xs(0, level='cls')
for k in (10, 11, 12):
    if k not in B7.index.get_level_values('cls'): continue
    x = B7.xs(k, level='cls').join(ref, lsuffix='_c', rsuffix='_ls', how='inner'); x = x[(x.n_c >= 30) & (x.n_ls >= 30)]
    for lab, m in (('all', np.ones(len(x), bool)), ('S_ls>=0.1', x.S_prod_tot_ls >= 0.1), ('S_ls<0.1', x.S_prod_tot_ls < 0.1)):
        y = x[m]
        if not len(y): continue
        V.append(dict(cls=k, blocks=lab, n_blocks=len(y), S_cfht_wmean=np.average(y.S_prod_tot_c, weights=y.w_ls), S_ls_D_wmean=np.average(y.S_prod_tot_ls, weights=y.w_ls),
                      ratio=np.average(y.S_prod_tot_c, weights=y.w_ls) / max(np.average(y.S_prod_tot_ls, weights=y.w_ls), 1e-9),
                      corr=float(np.corrcoef(y.S_prod_tot_c, y.S_prod_tot_ls)[0, 1]) if len(y) > 2 else np.nan,
                      median_logratio=float(np.median(np.log10((y.S_prod_tot_c + 1e-3) / (y.S_prod_tot_ls + 1e-3))))))
V = pd.DataFrame(V); V.to_csv(OUT / 'cfht_template_validation_r22_23.csv', index=False); print(V.round(3).to_string(index=False), flush=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
for a, k in zip(ax, (10, 11, 12)):
    if k not in B7.index.get_level_values('cls'): continue
    x = B7.xs(k, level='cls').join(ref, lsuffix='_c', rsuffix='_ls', how='inner'); x = x[(x.n_c >= 30) & (x.n_ls >= 30)]
    a.scatter(x.S_prod_tot_ls, x.S_prod_tot_c, s=4, c=np.log10(x.n_ls), cmap='viridis'); a.plot([0, 1], [0, 1], 'k--', lw=0.8)
    a.set_xlabel('S (LS-PSF templates x D), r0 22-23'); a.set_ylabel(f'S (CFHT templates, cls {k}), r0 22-23'); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_title({10: 'CFHT morphology (loose)', 11: 'CFHT strict (used for r0 23-24.5)', 12: 'CFHT morphology & LS-PSF'}[k], fontsize=10)
fig.suptitle('Selection function per 0.25-deg block at r0 22-23: CFHT-only templates vs LS-PSF templates x detection completeness', fontsize=10)
fig.savefig(OUT / 'fig_sf2_cfht_validation.png', dpi=110); plt.close(fig)
CELLS = INJ[['cell1', 'cell2', 'k1', 'k2']].drop_duplicates(); ncb = CELLS.groupby(['k1', 'k2']).size().rename('ncb')
def S_cells(tcls, mbs, Scol):
    """per footprint cell x mb: block S of template class tcls; new class at mb 8 from cls 11."""
    rows = []
    for m in mbs:
        k = 11 if (tcls == 0 and m == 8) else tcls
        b = BL.xs((m, k), level=('mb', 'cls'), drop_level=True) if (m, k) in set(zip(BL.index.get_level_values('mb'), BL.index.get_level_values('cls'))) else None
        x = CELLS.assign(mb=m)
        if b is not None: x = x.merge(b[['w', 'w2', Scol]], left_on=['k1', 'k2'], right_index=True, how='left')
        else: x = x.assign(w=0.0, w2=0.0, **{Scol: 0.0})
        rows.append(x)
    X = pd.concat(rows, ignore_index=True).merge(ncb, left_on=['k1', 'k2'], right_index=True).fillna({'w': 0.0, 'w2': 0.0, Scol: 0.0})
    X['w'] = X.w / X.ncb; X['w2'] = X.w2 / X.ncb ** 2; return X

i0, i1 = int(np.floor(-65 / B1)), int(np.ceil(3 / B1)) - 1; j0, j1 = int(np.floor(-SKY / B2)), int(np.ceil(SKY / B2)) - 1; NI, NJ = i1 - i0 + 1, j1 - j0 + 1
def to_img(df, col):
    a = np.zeros((NJ, NI)); ok = df.i.between(i0, i1) & df.j.between(j0, j1); np.add.at(a, (df.j[ok] - j0, df.i[ok] - i0), df[col][ok].values); return a
ext = (i0 * B1, (i1 + 1) * B1, j0 * B2, (j1 + 1) * B2)
def smooth_maps(cg):
    ex, va, aS, ar, df_ = (to_img(cg, k) for k in ('ex', 'var', 'area_S', 'area', 'defd'))
    sm = gaussian_filter(ex, 1.0, mode='constant'); sv = gaussian_filter(va, 1 / np.sqrt(2), mode='constant') / (4 * np.pi)
    sa = gaussian_filter(aS, 1.0, mode='constant'); sar = gaussian_filter(ar, 1.0, mode='constant'); sdf = gaussian_filter(df_, 1.0, mode='constant')
    Sbar = np.where(sar > 0, sa / np.clip(sar, 1e-12, None), 0); good = (sdf > 0.5 * B1 * B2) & (Sbar >= S_MIN)
    return dict(dens=np.where(good, sm / np.clip(sa, 1e-12, None), np.nan), Z=np.where(good & (sv > 0), sm / np.sqrt(np.clip(sv, 1e-12, None)), np.nan))
REG = dict(on=lambda c: np.abs(c.d2c) < ON, spur=lambda c: (c.p1c >= -36) & (c.p1c < -26) & (c.d2c >= 0.5) & (c.d2c < 1.6),
           on_m36_m26=lambda c: (c.p1c >= -36) & (c.p1c < -26) & (np.abs(c.d2c) < ON), wing_m20_m10=lambda c: (c.p1c >= -20) & (c.p1c < -10) & (np.abs(c.d2c) >= 0.3) & (np.abs(c.d2c) < 1.0))
RES, ROWS, LF = {}, [], {}
def run(cname, mname, selcol, extra=None, tag=''):
    C = CL[cname]; mbs = list(range(9)); Scol = dict(sel='S_prod_tot', selh='S_held_tot', pm='S_pm_tot')[selcol]
    T = cell_table(cname, mname, selcol, extra); inj = S_cells(C['t'], mbs, Scol)
    T = T.merge(inj[['cell1', 'cell2', 'mb', 'w', 'w2', Scol]], on=['cell1', 'cell2', 'mb'], how='outer').fillna({'N': 0, 'B': 0, 'vB': 0, 'ctl': 0, 'nan': 0, 'w': 0, 'w2': 0, Scol: 0})
    T = geo(T); T['bad'] = T.nan > 0
    on = T[(np.abs(T.d2c) < ON) & ~T.bad]
    lam = on.groupby('mb').apply(lambda x: (x.N - x.B).sum() / max((x[Scol] * CELL ** 2).sum(), 1e-9), include_groups=False).clip(lower=0)
    lam = lam.where(on.groupby('mb')[Scol].mean() > 0.02, 0.0)          # no LF weight where S is ~0 everywhere on track
    LF[(cname, mname, selcol, tag)] = lam; T['lam'] = T.mb.map(lam).fillna(0); ls_ = max(float(lam.sum()), 1e-12); T['lS'] = T.lam * T[Scol]
    cg = T.groupby(['cell1', 'cell2']).agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), bad=('bad', 'any'), lS=('lS', 'sum'), w=('w', 'sum'), ctl=('ctl', 'sum')).reset_index()
    cg = geo(cg); cg['Seff'] = cg.lS / ls_; cg['area'] = CELL ** 2 * (cg.w > 0); cg['area_S'] = CELL ** 2 * cg.Seff
    cg['ex'] = np.where(cg.bad, 0, cg.N - cg.B); cg['var'] = np.where(cg.bad, 0, np.maximum(cg.N, cg.B) + cg.vB); cg['defd'] = CELL ** 2 * (~cg.bad & (cg.w > 0))
    RES[(cname, mname, selcol, tag)] = dict(smooth_maps(cg), cell=cg)
    for reg, fn in REG.items():
        x = cg[fn(cg) & ~cg.bad]; e = (x.N - x.B).sum(); err = np.sqrt((x.N + x.vB).sum())
        ROWS.append(dict(cls=cname, model=mname, sel=selcol, subset=tag or 'all', region=reg, N=x.N.sum(), B=x.B.sum(), excess=e, err=err, SN=e / max(err, 1e-9),
                         purity=e / max(x.N.sum(), 1), area=x.area.sum(), area_S=x.area_S.sum(), S_mean=x.area_S.sum() / max(x.area.sum(), 1e-12),
                         members_corr=e / max(x.area_S.sum(), 1e-12) * x.area.sum()))
    return cg
for cname in CL:
    for mname in ('P', 'Csd'):
        for selcol in ('sel', 'selh', 'pm'):
            if selcol == 'pm' and mname == 'P': continue
            run(cname, mname, selcol)
# held-out Gaia stars only (task 2: the ground PMs of these stars never saw their own Gaia astrometry)
HG = ~PM.gaia_fit_half
for cname in ('gaia_pm', 'gaia_only'):
    for selcol in ('sel', 'selh', 'pm'): run(cname, 'Csd', selcol, extra=HG & PM.gok, tag='heldout_gaia')
    for selcol in ('sel', 'selh', 'pm'): run(cname, 'Csd', selcol, extra=PM.gok, tag='gok_all')
for selcol in ('sel', 'selh'): run('new', 'Csd', selcol, extra=PM.rr < 23, tag='r23')   # new class without the CFHT-template r0 23-24.5 bin (sf-arm range)
SC = pd.DataFrame(ROWS); SC.to_csv(OUT / 'integrated.csv', index=False)
pd.set_option('display.width', 250); print(SC[SC.region.isin(['on', 'spur'])].round(3).to_string(index=False), flush=True)
pd.concat({'|'.join(k): v for k, v in LF.items()}, axis=1).to_csv(OUT / 'member_lf.csv')
# comparison table: excess, S/N, purity, phot efficiency (held-out loci) = E(PM & phot_held) / E(PM), mean S on track
CMP = []
for tag in ('all', 'gok_all', 'heldout_gaia'):
    for cname in CL:
        q = SC[(SC.cls == cname) & (SC.model == 'Csd') & (SC.subset == tag) & (SC.region == 'on')]
        if not len(q): continue
        h = q[q.sel == 'selh'].iloc[0]; p = q[q.sel == 'pm'].iloc[0]
        CMP.append(dict(subset=tag, cls=cname, excess_heldout=h.excess, err=h.err, SN=h.SN, purity=h.purity, N_on=h.N, eff_phot=h.excess / max(p.excess, 1e-9), S_mean_on=h.S_mean, members_corr=h.members_corr))
CMP = pd.DataFrame(CMP)
for tag in ('all', 'gok_all', 'heldout_gaia'):
    a = CMP[(CMP.subset == tag) & (CMP.cls == 'gaia_pm')]; n = CMP[(CMP.subset == 'all') & (CMP.cls == 'new')]
    if len(a) and len(n):
        CMP = pd.concat([CMP, pd.DataFrame([dict(subset=tag, cls='gaia_pm+new', excess_heldout=a.excess_heldout.iloc[0] + n.excess_heldout.iloc[0],
                                                  err=np.hypot(a.err.iloc[0], n.err.iloc[0]), N_on=a.N_on.iloc[0] + n.N_on.iloc[0])])], ignore_index=True)
CMP['SN'] = CMP.excess_heldout / CMP.err; CMP['purity'] = CMP.excess_heldout / CMP.N_on
CMP.to_csv(OUT / 'comparison_heldout.csv', index=False); print(CMP.round(3).to_string(index=False), flush=True)
# profiles + shape agreement (Csd, sel)
PR = []
for k, r in RES.items():
    if k[1] != 'Csd' or k[3] not in ('', 'r23'): continue
    c = r['cell']; c = c[(np.abs(c.d2c) < ON) & ~c.bad].assign(b=lambda x: np.floor(x.p1c).astype(int))
    g = c.groupby('b').agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), aS=('area_S', 'sum'), a=('area', 'sum'), ctl=('ctl', 'sum')).reset_index()
    e = np.sqrt(g.N + 0.75 + g.vB); g['dens'] = (g.N - g.B) / g.aS.clip(1e-12); g['edens'] = e / g.aS.clip(1e-12); g['S'] = g.aS / g.a.clip(1e-12)
    PR.append(g.assign(cls=k[0] + ('_r23' if k[3] == 'r23' else ''), sel=k[2]))
PR = pd.concat(PR, ignore_index=True); PR.to_csv(OUT / 'profile_phi1.csv', index=False)
AG = []
for a_, b_ in (('gaia_pm', 'new'), ('gaia_only', 'new'), ('gaia_only', 'gaia_pm'), ('gaia_pm', 'new_r23'), ('gaia_only', 'new_r23')):
    for sel in ('sel', 'selh'):
        x = PR[(PR.cls == a_) & (PR.sel == sel)].set_index('b'); y = PR[(PR.cls == b_) & (PR.sel == sel)].set_index('b'); j_ = x.index.intersection(y.index); x, y = x.loc[j_], y.loc[j_]
        m = (x.S >= S_MIN) & (y.S >= S_MIN) & (x.a > 0.1) & (y.a > 0.1); x, y = x[m], y[m]
        kk = np.sum(x.dens * y.dens) / max(np.sum(x.dens ** 2), 1e-12)
        for _ in range(10):
            w = 1 / (y.edens ** 2 + kk ** 2 * x.edens ** 2); kk = np.sum(w * x.dens * y.dens) / np.sum(w * x.dens ** 2)
        chi = float(np.sum((y.dens - kk * x.dens) ** 2 / (y.edens ** 2 + kk ** 2 * x.edens ** 2)))
        AG.append(dict(pair=f'{b_}/{a_}', sel=sel, ratio=kk, chi2=chi, dof=len(x) - 1, chi2_dof=chi / max(len(x) - 1, 1)))
AG = pd.DataFrame(AG); AG.to_csv(OUT / 'shape_agreement.csv', index=False); print(AG.round(3).to_string(index=False), flush=True)
# ---------------- figures (talk style as gd1_talk_maps_gaia_vs_new.py) ----------------
def talk(fname, panels):
    for dark in (False, True):
        fg, bg = ('w', 'k') if dark else ('k', 'w')
        with plt.rc_context({'axes.facecolor': bg, 'figure.facecolor': bg, 'savefig.facecolor': bg, 'text.color': fg, 'axes.labelcolor': fg,
                             'xtick.color': fg, 'ytick.color': fg, 'axes.edgecolor': fg, 'font.size': 13}):
            fig, ax = plt.subplots(len(panels), 1, figsize=(15, 3.75 * len(panels)), sharex=True, layout='constrained')
            for a, (key, lab) in zip(np.atleast_1d(ax), panels):
                r = RES[key]; q = r['dens']; vm = np.nanpercentile(np.abs(q), 99)
                im = a.imshow(q, origin='lower', aspect='auto', extent=ext, cmap='RdBu_r', vmin=-vm, vmax=vm)
                a.contour(np.nan_to_num(r['Z'], nan=0), levels=[3, 5], colors=[fg, fg], linewidths=[0.6, 1.2], extent=ext, origin='lower')
                fig.colorbar(im, ax=a, pad=0.01, label='members per deg$^2$\n(corrected)'); a.set_title(lab, loc='left', fontsize=13)
                a.set_ylabel('$\\Delta\\varphi_2$ (deg)'); a.set_ylim(-SKY, SKY)
                for y in (ON, -ON): a.axhline(y, c=fg, lw=0.4, ls=':', alpha=0.6)
            np.atleast_1d(ax)[-1].set_xlabel('$\\varphi_1$ (deg)'); np.atleast_1d(ax)[-1].set_xlim(-65, 3)
            fig.savefig(AN / f'{fname}{"_dark" if dark else ""}.png', dpi=150); plt.close(fig)
e = lambda c: SC[(SC.cls == c) & (SC.model == 'Csd') & (SC.sel == 'sel') & (SC.subset == 'all') & (SC.region == 'on')].iloc[0]
talk(f'fig_gd1_talk_maps_gaia_vs_new{L.FIGSFX}_sf2', [(('gaia_pm', 'Csd', 'sel', ''), f'With Gaia DR3 proper motions (all r$_0$): completeness-corrected, on-stream excess {e("gaia_pm").excess:,.0f} $\\pm$ {e("gaia_pm").err:.0f}'),
                                              (('new', 'Csd', 'sel', ''), f'No Gaia proper motion (new), r$_0$ < 24.5: completeness-corrected, excess {e("new").excess:,.0f} $\\pm$ {e("new").err:.0f}')])
talk(f'fig_gd1_talk_maps_gaiaonly{L.FIGSFX}_sf2', [(('gaia_only', 'Csd', 'sel', ''), f'Gaia DR3 proper motions only: completeness-corrected, on-stream excess {e("gaia_only").excess:,.0f} $\\pm$ {e("gaia_only").err:.0f}'),
                                              (('gaia_pm', 'Csd', 'sel', ''), f'Same Gaia stars, best single PM (Gaia or ours): excess {e("gaia_pm").excess:,.0f} $\\pm$ {e("gaia_pm").err:.0f}')])
fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True, layout='constrained')
for cname, col in (('gaia_only', 'C2'), ('gaia_pm', 'C0'), ('new', 'C3'), ('new_r23', 'C1')):
    g = PR[(PR.cls == cname) & (PR.sel == 'sel')]; g2 = g[(g.S >= S_MIN) & (g.a > 0.1)]
    ax[0].errorbar(g2.b + 0.5, g2.dens, yerr=g2.edens, fmt='o-', ms=3, lw=0.8, c=col, label=cname); ax[1].plot(g.b + 0.5, g.S, '-', c=col, label=cname)
ax[0].axhline(0, c='k', lw=0.5); ax[0].set_ylabel('S-corrected members / deg$^2$ (on track)'); ax[0].legend(fontsize=8); ax[1].set_ylabel('on-track S_eff'); ax[1].set_xlabel('$\\varphi_1$ (deg)'); ax[1].legend(fontsize=8)
for a in ax:
    a.axvspan(-36, -26, color='C2', alpha=0.06, lw=0)
fig.suptitle('sf2 arm (Csd background, injection S v2): on-track densities and selection function per class', fontsize=10)
fig.savefig(OUT / 'fig_sf2_profiles.png', dpi=110); plt.close(fig)
print('done', flush=True)
