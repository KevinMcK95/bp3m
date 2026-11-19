#!/usr/bin/env python3
"""11-02 new map arms (user: faint GD-1 track; "the closest we can get to a proper selection function").  Read-only on every
production output.  Outputs full/diag_faint_track_1102/arm_sf/ and NEW talk-style figures
analysis/fig_gd1_talk_maps_gaia_vs_new_v3ps1_cs{,_dark}.png (coverage-class background, per 1000 control, = the existing figure's
quantity with a different background) and analysis/fig_gd1_talk_maps_gaia_vs_new_v3ps1_sf{,_dark}.png (selection-function intensity).
The existing figures and their scripts are untouched.

Samples: full  = production parents (every footprint point source with sigma_mu < 2.5, r0 16-24.5);
         lspsf = the subset with an LS DR10 type-PSF counterpart and r0 < 23 (the injection template parent, gd1_faint_track_inject.py).
Background models (fixed before any score; spur box phi1 -36..-24, dphi2 0.4..2.0 masked from every off-stream estimate, as production):
  P   production: rho(b5, mb) = (sel_off + 1/2) / ctl_off per 5-deg phi1 bin and r0 bin.
  Cs  coverage class: rho(phi1, mb, sc), sc = per-star PM-error class (edges 0, 0.3, 0.75, 1.25, 1.75, 2.5 mas/yr), Gaussian-smoothed
      along phi1 (kernel sigma 2.5 deg on 0.5-deg sums, = the production 5-deg scale), Jeffreys 1/2 x peak kernel weight on selected.
  B(cell) = sum over control stars of rho(key).  Var(B) = sum over (cell, key) groups n^2 var(rho).
  Csd Cs x depth class (dc: PM stars at r0 22-23 per deg^2 in the 0.25-deg block, edges 100 / 300; added 11-02 after the wing test,
      rho(deep) / rho(shallow) = 3.2 at fixed (r0, sigma class)) = the MAIN arm.  Mask test: Csd_nomask (no spur mask), Csd_bigmask (phi1 -40..-20, dphi2 0.3..2.5).
Held-out background score (never used to choose a model): fit rho on one side of the track (off-stream dphi2 > 0), predict the
selected off-stream counts on the other side, and vice versa: Poisson deviance per (1-deg, r0 bin) and pull sd in 0.5 x 0.1-deg bins.
Selection function S_X(cell, mb) per class X from the injections; member LF lambda_X(mb) = on-track excess / on-track sum(CELL^2 S);
S_eff = sum lambda S / sum lambda.  Intensity: density = smooth(N - B) / smooth(sum CELL^2 S_eff) [members per deg^2, class r0
range, completeness-corrected], masked where smoothed S_eff < S_MIN = 0.10 or < half the kernel has a defined background."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import curve_fit
from functools import partial
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
D = L.DIAG; OUT = D / 'arm_sf'; OUT.mkdir(exist_ok=True); AN = L.G['G'] / 'analysis'
CELL, SKY, ON, OFF, B1, B2, S_MIN, KSIG = 0.05, 3.0, 0.25, (0.75, 3.0), 0.5, 0.1, 0.10, 2.5
SIGE = np.array([0, 0.3, 0.75, 1.25, 1.75, 2.5]); NSC = len(SIGE) - 1
MASKS = dict(prod=dict(p1=(-36, -24), d2=(0.4, 2.0)), none=None, big=dict(p1=(-40, -20), d2=(0.3, 2.5)))
def offmask(p1, d2, mask):
    o = (np.abs(d2) > OFF[0]) & (np.abs(d2) < OFF[1])
    return o if mask is None else o & ~L.spur_mask(p1, d2, mask)
def geo(df):
    p1 = (df.cell1.values + 0.5) * CELL; d2 = (df.cell2.values + 0.5) * CELL - np.polyval(L.PHI2, p1)
    df['p1c'], df['d2c'] = p1, d2; df['b5c'] = (np.floor(p1 / 5) * 5).astype(int); df['h05'] = np.floor(p1 / 0.5).astype(int)
    df['offc'] = offmask(p1, d2, MASKS['prod']); df['i'] = np.floor(p1 / B1).astype(int); df['j'] = np.floor(d2 / B2).astype(int); return df
PM = geo(pd.read_parquet(D / 'pm_stars.parquet')); PM = PM[np.abs(PM.d2c) < SKY].reset_index(drop=True)
LP = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'inject/lspsf_*.parquet')))], ignore_index=True)
PM = PM.merge(L.dedup_keys(LP, 'arm LP'), on=['ra', 'dec'], how='left', validate='many_to_one')   # 11-03: strip-boundary duplicates
if PM.ls_psf.isna().any(): raise RuntimeError(f'{int(PM.ls_psf.isna().sum())} PM rows without an LS-type flag')
PM['ls_psf'] = PM.ls_psf.astype(bool)
PM['gaia_pm'] = (PM.gaia_id > 0) & PM.gaia_astrometric_params_solved.isin([31, 95]); PM['sc'] = np.clip(np.digitize(PM.sig.values, SIGE) - 1, 0, NSC - 1)
# depth class (11-02, after gd1_faint_track_wing.py found rho(deep) / rho(shallow) = 3.2 +- 0.07 at FIXED (r0, sigma class)): PM stars at
# r0 22-23 per deg^2 in the star's 0.25-deg block (all footprint point sources, any PM), edges 0 / 100 / 300 -> dc 0 / 1 / 2
AC = pd.read_parquet(D / 'allcounts.parquet'); AC['k1'] = np.floor(AC.cell1 / 5).astype(int); AC['k2'] = np.floor(AC.cell2 / 5).astype(int)
ncell = AC[['k1', 'k2', 'cell1', 'cell2']].drop_duplicates().groupby(['k1', 'k2']).size()
DEP = (AC[AC.mb == 7].groupby(['k1', 'k2']).n_pm.sum().reindex(ncell.index).fillna(0) / (ncell * CELL ** 2)).rename('pm_dens_22_23')
PM['k1'] = np.floor(PM.cell1 / 5).astype(int); PM['k2'] = np.floor(PM.cell2 / 5).astype(int)
PM = PM.merge(DEP, left_on=['k1', 'k2'], right_index=True, how='left'); PM['dc'] = np.digitize(PM.pm_dens_22_23.fillna(0).values, [100, 300])
PM['side'] = np.sign(PM.d2c).astype(int); PM['sel'] = PM.tboxe & PM.p_tol1u_all & (np.abs(PM.d2) < SKY); PM['sel_held'] = PM.tboxe & PM.p_tol1u_held & (np.abs(PM.d2) < SKY)
PM['scd'] = PM.sc * 3 + PM.dc
SAMPLES = dict(full=np.ones(len(PM), bool), lspsf=(PM.ls_psf & (PM.rr < 23)).values)
print(f'PM stars {len(PM)}; selected full {int(PM.sel.sum())}, lspsf {int((PM.sel & SAMPLES["lspsf"]).sum())} '
      f'(r0 < 23: {int((PM.sel & (PM.rr < 23)).sum())}; LS-PSF fraction of selected r0<23 {(PM.ls_psf[PM.sel & (PM.rr < 23)]).mean():.3f})', flush=True)
CLS = {'gaia_pm': dict(sel=lambda d: d.gaia_pm & (d.rr < 21), ctl=lambda d: d.rr < 21, lab='With Gaia DR3 proper motions', tcls=1, r0=(16, 21)),
       'new': dict(sel=lambda d: ~d.gaia_pm, ctl=lambda d: pd.Series(np.ones(len(d), bool), index=d.index), lab='No Gaia proper motion (new)', tcls=0, r0=(16, 24.5))}
H05 = np.arange(int(np.floor(-65 / 0.5)) - 12, int(np.ceil(3 / 0.5)) + 13)

def rho_P(s, c, offs, offc):
    so = s[offs].groupby(['b5c', 'mb']).size().rename('n_sel'); co = c[offc].groupby(['b5c', 'mb']).size().rename('n_ctl')
    R = pd.concat([so, co], axis=1).fillna(0); R = R[R.n_ctl >= 10]
    R['rho'] = (R.n_sel + 0.5) / R.n_ctl; R['vrho'] = (R.n_sel + 0.5) / R.n_ctl ** 2 + R.rho ** 2 / R.n_ctl
    def f(d):
        return d[['b5c', 'mb']].merge(R[['rho', 'vrho']], left_on=['b5c', 'mb'], right_index=True, how='left')[['rho', 'vrho']].values
    return f
def rho_Cs(s, c, offs, offc, col='sc', ncls=NSC):
    """v1 (after the v0 run, see LAB): v0 used a Jeffreys +1/2 per (0.5-deg, mb, sc) key and left sparse keys undefined; with ~5x more
    keys than P the +1/2 terms biased the predicted off-stream total by +12.6 % (new class; P +4.0 %).  v1 shrinks each key to the
    class's global off-stream ratio rho_bar(mb, sc) with ONE pseudo-selected star: rho = (s_eff + 1) / (c_eff + 1 / rho_bar), defined
    everywhere (sparse keys -> rho_bar).  rho_bar = (sum sel + 1/2) / sum ctl over all phi1."""
    ns = np.zeros((len(H05), 9, ncls)); nc = np.zeros_like(ns)
    for arr, d in ((ns, s[offs]), (nc, c[offc])): np.add.at(arr, (d.h05.values - H05[0], d.mb.values, d[col].values), 1)
    rb = (ns.sum(0) + 0.5) / np.clip(nc.sum(0), 1, None)                                    # (mb, sc)
    sk = gaussian_filter1d(ns, KSIG / 0.5, axis=0, mode='constant'); ck = gaussian_filter1d(nc, KSIG / 0.5, axis=0, mode='constant')
    kmax = gaussian_filter1d(np.eye(len(H05))[len(H05) // 2], KSIG / 0.5, mode='constant').max()   # weight of the central 0.5-deg bin
    se, ce = sk / kmax, ck / kmax                                                           # counts within one kernel width
    den = ce + 1 / rb[None]; rho = (se + 1) / den; vrho = (se + 1) / den ** 2 + rho ** 2 / den
    def f(d):
        h = np.clip(d.h05.values - H05[0], 0, len(H05) - 1); return np.stack([rho[h, d.mb.values, d[col].values], vrho[h, d.mb.values, d[col].values]], 1)
    return f
CSD = partial(rho_Cs, col='scd', ncls=NSC * 3)   # Csd: coverage class = sigma class x depth class
MODELS = dict(P=(rho_P, 'prod'), Cs=(rho_Cs, 'prod'), Csd=(CSD, 'prod'), Csd_nomask=(CSD, 'none'), Csd_bigmask=(CSD, 'big'))
def with_rho(c, f):
    rv = f(c); return c.assign(rho=rv[:, 0], vrho=rv[:, 1], nan=~np.isfinite(rv[:, 0]))
def bgrid(c, by):
    g = c.groupby(by + ['mb', 'scd', 'h05'], observed=True).agg(n=('rho', 'size'), rho=('rho', 'first'), vrho=('vrho', 'first'), nan=('nan', 'sum'))
    g['B'] = g.n * g.rho; g['vB'] = g.n ** 2 * g.vrho
    return g.groupby(level=list(range(len(by)))).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan=('nan', 'sum'), ctl=('n', 'sum'))
def sets(sample, cname, selcol='sel'):
    C = CLS[cname]; m = SAMPLES[sample]
    s = PM[m & PM[selcol].values & C['sel'](PM).values]; c = PM[m & PM.ctrl.values & C['ctl'](PM).values]
    lo, hi = C['r0']; return s[(s.rr >= lo) & (s.rr < hi)], c[(c.rr >= lo) & (c.rr < hi)]

# ---------------- held-out background score (side split) ----------------
# every model predicts the SAME bins: (side, 1-deg phi1, r0 bin) and (side, 0.5 x 0.1-deg) bins where all four models are defined
HB = []
for sample in SAMPLES:
    for cname in CLS:
        s, c = sets(sample, cname)
        so = offmask(s.p1c.values, s.d2c.values, MASKS['prod']); co = offmask(c.p1c.values, c.d2c.values, MASKS['prod'])   # scored region
        coarse, fine = {}, {}
        for mname, (mk, mask) in MODELS.items():
            fo = offmask(s.p1c.values, s.d2c.values, MASKS[mask]); fc = offmask(c.p1c.values, c.d2c.values, MASKS[mask])   # fitted region
            cc, ff = [], []
            for side in (1, -1):
                f = mk(s, c, fo & (s.side.values == side), fc & (c.side.values == side))
                ct = with_rho(c[co & (c.side.values == -side)].assign(p1b=lambda x: np.floor(x.p1c).astype(int)), f)
                cc.append(ct.groupby(['p1b', 'mb']).agg(B=('rho', 'sum'), nan=('nan', 'sum')).assign(side=-side).set_index('side', append=True))
                ff.append(ct.groupby(['i', 'j']).agg(B=('rho', 'sum'), nan=('nan', 'sum')).assign(side=-side).set_index('side', append=True))
            coarse[mname] = pd.concat(cc); fine[mname] = pd.concat(ff)
        st = s[so].assign(p1b=lambda x: np.floor(x.p1c).astype(int))
        Nc = st.groupby(['p1b', 'mb', 'side']).size().rename('N'); Nf = st.groupby(['i', 'j', 'side']).size().rename('N')
        okc = np.logical_and.reduce([coarse[m].nan.values == 0 for m in MODELS]); okf = np.logical_and.reduce([fine[m].reindex(fine['P'].index).nan.fillna(1).values == 0 for m in MODELS])
        for mname in MODELS:
            T = coarse[mname].join(Nc.reorder_levels(['p1b', 'mb', 'side']), how='left').fillna({'N': 0}); T = T[okc]
            n_, b_ = T.N.values, np.clip(T.B.values, 1e-9, None)
            dev = float(2 * np.sum(np.where(n_ > 0, n_ * np.log(np.where(n_ > 0, n_, 1) / b_), 0) - (n_ - b_)))
            Tf = fine[mname].reindex(fine['P'].index).join(Nf.reorder_levels(['i', 'j', 'side']), how='left').fillna({'N': 0}); Tf = Tf[okf]
            pl = ((Tf.N - Tf.B) / np.sqrt(Tf.B.clip(1e-2))).values
            HB.append(dict(sample=sample, cls=cname, model=mname, deviance=dev, nbins=len(T), dev_per_bin=dev / max(len(T), 1), N_scored=int(T.N.sum()),
                           B_scored=float(T.B.sum()), N_offstream=int(Nc.sum()), pull_mean=float(pl.mean()), pull_sd=float(pl.std()), n_pull=len(pl)))
HB = pd.DataFrame(HB); HB.to_csv(OUT / 'heldout_background_side_split.csv', index=False); print(HB.round(4).to_string(index=False), flush=True)

# ---------------- selection function from injections ----------------
INJ = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / 'inject/S_*.parquet'))) if len(pd.read_parquet(f))], ignore_index=True)
INJ = INJ.groupby(['cell1', 'cell2', 'mb', 'cls']).sum().reset_index()
INJ = geo(INJ)
for a in ('pm', 'prod', 'held', 'ph'): INJ[f'S_{a}'] = INJ[a] / INJ.w.clip(1e-12)
# detection completeness of the template parent (gd1_faint_track_lsdet.py): D = parent / LS-PSF counts on 0.25-deg blocks (5 x 5 cells) per
# r0 bin, capped at 1; S_total = D x S_template.  Template-only S kept as the Cs_tmpl variant.
LD = pd.read_parquet(D / 'ls_detection.parquet'); LD['k1'] = np.floor(LD.cell1 / 5).astype(int); LD['k2'] = np.floor(LD.cell2 / 5).astype(int)
DB = LD.groupby(['k1', 'k2', 'mb'])[['n_ls', 'n_parent']].sum(); DB['D'] = (DB.n_parent / DB.n_ls.replace(0, np.nan)).clip(upper=1.0)
INJ['k1'] = np.floor(INJ.cell1 / 5).astype(int); INJ['k2'] = np.floor(INJ.cell2 / 5).astype(int)
INJ = INJ.merge(DB[['D']], left_on=['k1', 'k2', 'mb'], right_index=True, how='left')
print(f'detection completeness: injection rows without an LS-PSF block count {int(INJ.D.isna().sum())} of {len(INJ)} (D set to 0 there)', flush=True)
INJ['D'] = INJ.D.fillna(0.0)
for a in ('prod', 'held'): INJ[f'S_{a}_tot'] = INJ[f'S_{a}'] * INJ.D
# S on 0.25-deg blocks (v2 fix: per 0.05-deg cell most (cell, r0 bin, class) combinations hold no template at all, and a missing
# template is not S = 0): block sums of the weighted template passes per (block, mb, class); every footprint cell with any template
# gets its block's S (0 only where the whole 0.25-deg block has no template of that class and r0 bin); per-cell w / w2 = block share.
BL = INJ.groupby(['k1', 'k2', 'mb', 'cls'])[['w', 'w2', 'pm', 'prod', 'held']].sum()
for a in ('pm', 'prod', 'held'): BL[f'S_{a}'] = BL[a] / BL.w.clip(1e-12)
BL = BL.join(DB[['D']], on=['k1', 'k2', 'mb']); BL['D'] = BL.D.fillna(0.0)
for a in ('prod', 'held'): BL[f'S_{a}_tot'] = BL[f'S_{a}'] * BL.D
CELLS = INJ[['cell1', 'cell2', 'k1', 'k2']].drop_duplicates(); ncb = CELLS.groupby(['k1', 'k2']).size().rename('ncb')
INJC = pd.concat([CELLS.assign(mb=m, cls=k) for m in range(8) for k in (0, 1)], ignore_index=True)
INJC = INJC.merge(BL.reset_index(), on=['k1', 'k2', 'mb', 'cls'], how='left').merge(ncb, left_on=['k1', 'k2'], right_index=True)
INJC = INJC.fillna({c: 0.0 for c in ('w', 'w2', 'pm', 'prod', 'held', 'S_pm', 'S_prod', 'S_held', 'S_prod_tot', 'S_held_tot', 'D')})
INJC['w'] = INJC.w / INJC.ncb; INJC['w2'] = INJC.w2 / INJC.ncb ** 2
print(f'block S: {len(BL)} (block, mb, class) groups, {len(CELLS)} template cells', flush=True)
i0, i1 = int(np.floor(-65 / B1)), int(np.ceil(3 / B1)) - 1; j0, j1 = int(np.floor(-SKY / B2)), int(np.ceil(SKY / B2)) - 1; NI, NJ = i1 - i0 + 1, j1 - j0 + 1
def to_img(df, col):
    a = np.zeros((NJ, NI)); ok = df.i.between(i0, i1) & df.j.between(j0, j1); np.add.at(a, (df.j[ok] - j0, df.i[ok] - i0), df[col][ok].values); return a
ext = (i0 * B1, (i1 + 1) * B1, j0 * B2, (j1 + 1) * B2)

def cell_table(sample, cname, mname, selcol='sel'):
    mk, mask = MODELS[mname]; s, c = sets(sample, cname, selcol)
    f = mk(s, c, offmask(s.p1c.values, s.d2c.values, MASKS[mask]), offmask(c.p1c.values, c.d2c.values, MASKS[mask]))
    c = with_rho(c, f); N = s.groupby(['cell1', 'cell2', 'mb']).size().rename('N'); Bc = bgrid(c, ['cell1', 'cell2', 'mb'])
    T = pd.concat([N, Bc], axis=1).fillna({'N': 0, 'B': 0, 'vB': 0, 'ctl': 0, 'nan': 0}); T.index.names = ['cell1', 'cell2', 'mb']; return T.reset_index()

def smooth_maps(cellg, numer='ex', var='var', denom='area_S', S_gate=True):
    ex, va, aS, ar, df_ = (to_img(cellg, k) for k in (numer, var, denom, 'area', 'defd'))
    sm = gaussian_filter(ex, 1.0, mode='constant'); sv = gaussian_filter(va, 1 / np.sqrt(2), mode='constant') / (4 * np.pi)
    sa = gaussian_filter(aS, 1.0, mode='constant'); sar = gaussian_filter(ar, 1.0, mode='constant'); sdf = gaussian_filter(df_, 1.0, mode='constant')
    binA = B1 * B2; Sbar = np.where(sar > 0, sa / np.clip(sar, 1e-12, None), 0)
    good = (sdf > 0.5 * binA) & ((Sbar >= S_MIN) if S_gate else (sa > 0))
    return dict(dens=np.where(good, sm / np.clip(sa, 1e-12, None), np.nan), edens=np.where(good, np.sqrt(sv) / np.clip(sa, 1e-12, None), np.nan),
                Z=np.where(good & (sv > 0), sm / np.sqrt(np.clip(sv, 1e-12, None)), np.nan), Sbar=np.where(sar > 0.5 * binA, Sbar, np.nan))

# ---------------- coverage-class arm on the full sample (per 1000 control; talk-figure quantity) ----------------
RES = {}; ROWS = []
REG = dict(on=lambda c: np.abs(c.d2c) < ON, spur=lambda c: (c.p1c >= -36) & (c.p1c < -26) & (c.d2c >= 0.5) & (c.d2c < 1.6),
           mirror=lambda c: (c.p1c >= -36) & (c.p1c < -26) & (c.d2c <= -0.5) & (c.d2c > -1.6), on_m36_m26=lambda c: (c.p1c >= -36) & (c.p1c < -26) & (np.abs(c.d2c) < ON),
           wing_m20_m10=lambda c: (c.p1c >= -20) & (c.p1c < -10) & (np.abs(c.d2c) >= 0.3) & (np.abs(c.d2c) < 1.0),
           outer_m20_m10=lambda c: (c.p1c >= -20) & (c.p1c < -10) & (np.abs(c.d2c) >= 1.0) & (np.abs(c.d2c) < 3.0))
def integrate(cellg, tag, extra=None):
    for reg, fn in REG.items():
        x = cellg[fn(cellg) & ~cellg.bad]; r = dict(tag, region=reg, N=x.N.sum(), B=x.B.sum(), excess=(x.N - x.B).sum(), err=np.sqrt((x.N + x.vB).sum()))
        r['SN'] = r['excess'] / max(r['err'], 1e-9)
        if 'area_S' in x: r.update(area=x.area.sum(), area_S=x.area_S.sum(), members_per_deg2=r['excess'] / max(x.area_S.sum(), 1e-12))
        ROWS.append(r)
for mname in ('P', 'Cs', 'Csd', 'Csd_nomask', 'Csd_bigmask'):
    for cname in CLS:
        for selcol in ('sel', 'sel_held'):
            T = cell_table('full', cname, mname, selcol)
            cg = T.groupby(['cell1', 'cell2']).agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), nan=('nan', 'sum'), ctl=('ctl', 'sum')).reset_index()
            cg = geo(cg); cg['bad'] = cg.nan > 0.1 * cg.ctl.clip(1)
            cg['ex'] = np.where(cg.bad, 0, cg.N - cg.B); cg['var'] = np.where(cg.bad, 0, np.maximum(cg.N, cg.B) + cg.vB)
            cg['area'] = CELL ** 2; cg['defd'] = CELL ** 2 * ~cg.bad; cg['ctl_k'] = np.where(cg.bad, 0, cg.ctl) * 1e-3   # per 1000 control
            RES[('full', cname, mname, selcol)] = dict(smooth_maps(cg, denom='ctl_k', S_gate=False), cell=cg)
            integrate(cg, dict(sample='full', cls=cname, model=mname, sel=selcol))
# ---------------- selection-function arm on the LS-PSF r0 < 23 sample ----------------
LF = {}
for mname in ('P', 'Cs', 'Csd', 'Csd_tmpl'):
    for cname, C in CLS.items():
        for selcol, Scol in (('sel', 'S_prod'), ('sel_held', 'S_held')):
            if mname == 'Csd_tmpl' and selcol == 'sel_held': continue
            Scol = Scol if mname == 'Csd_tmpl' else Scol + '_tot'
            T = cell_table('lspsf', cname, 'Csd' if mname == 'Csd_tmpl' else mname, selcol); lo, hi = C['r0']
            mbs = [k for k in range(9) if L.MBE[k] >= lo and L.MBE[k + 1] <= min(hi, 23)]
            inj = INJC[(INJC.cls == C['tcls']) & INJC.mb.isin(mbs)][['cell1', 'cell2', 'mb', 'w', 'w2', Scol, 'S_pm']]
            T = T[T.mb.isin(mbs)].merge(inj, on=['cell1', 'cell2', 'mb'], how='outer').fillna({'N': 0, 'B': 0, 'vB': 0, 'ctl': 0, 'nan': 0, 'w': 0, 'w2': 0, Scol: 0, 'S_pm': 0})
            T = geo(T); T['bad'] = T.nan > 0
            on = T[(np.abs(T.d2c) < ON) & ~T.bad]
            lam = on.groupby('mb').apply(lambda x: (x.N - x.B).sum() / max((x[Scol] * CELL ** 2).sum(), 1e-9), include_groups=False).clip(lower=0)
            LF[(cname, mname, selcol)] = lam; T['lam'] = T.mb.map(lam).fillna(0); ls_ = max(float(lam.sum()), 1e-12)
            T['lS'] = T.lam * T[Scol]; T['lw'] = T.lam * T.w; T['neff_num'] = T.lam * T.w; T['neff_den'] = T.lam ** 2 * T.w2
            cg = T.groupby(['cell1', 'cell2']).agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), bad=('bad', 'any'), lS=('lS', 'sum'), w=('w', 'sum'),
                                                   ctl=('ctl', 'sum')).reset_index()
            cg = geo(cg); cg['Seff'] = cg.lS / ls_; cg['area'] = CELL ** 2 * (cg.w > 0); cg['area_S'] = CELL ** 2 * cg.Seff
            cg['ex'] = np.where(cg.bad, 0, cg.N - cg.B); cg['var'] = np.where(cg.bad, 0, np.maximum(cg.N, cg.B) + cg.vB); cg['defd'] = CELL ** 2 * (~cg.bad & (cg.w > 0))
            mp = smooth_maps(cg)
            # S uncertainty per map bin: weighted binomial with n_eff = (sum w)^2 / sum w^2 over the bin's templates (LF-weighted mb mix)
            Tb = T.assign(lw2=T.lam ** 2 * T.w2).groupby(['i', 'j']).agg(lS=('lS', 'sum'), lw=('lw', 'sum'), lw2=('lw2', 'sum'), lSw=('lS', 'size')).reset_index()
            Tb['S'] = np.where(Tb.lw > 0, (T.assign(lSw_=T.lam * T[Scol] * T.w).groupby(['i', 'j']).lSw_.sum().values) / Tb.lw.clip(1e-12), np.nan)
            Tb['neff'] = Tb.lw ** 2 / Tb.lw2.clip(1e-12); Tb['eS'] = np.sqrt(Tb.S * (1 - Tb.S) / Tb.neff.clip(1))
            mp['eS'] = np.where(np.isfinite(mp['Sbar']), to_img(Tb.fillna(0), 'eS'), np.nan); mp['Sbin'] = np.where(to_img(Tb.fillna(0), 'lw') > 0, to_img(Tb.fillna(0), 'S'), np.nan)
            RES[('lspsf', cname, mname, selcol)] = dict(mp, cell=cg)
            integrate(cg, dict(sample='lspsf', cls=cname, model=mname, sel=selcol))
SC = pd.DataFrame(ROWS); SC.to_csv(OUT / 'integrated.csv', index=False)
print(SC[SC.sel == 'sel'].round(3).to_string(index=False), flush=True)
pd.concat({'|'.join(k): v for k, v in LF.items()}, axis=1).to_csv(OUT / 'member_lf.csv'); print(pd.concat({'|'.join(k): v for k, v in LF.items()}, axis=1).round(1).to_string())
np.savez(OUT / 'maps.npz', ext=np.array(ext), **{'_'.join(k) + f'_{q}': v[q] for k, v in RES.items() for q in v if q != 'cell'})

# ---------------- along-track profiles; Gaia vs new shape agreement ----------------
PR = []
for k, r in RES.items():
    c = r['cell']; c = c[(np.abs(c.d2c) < ON) & ~c.bad].assign(b=lambda x: np.floor(x.p1c).astype(int))
    agg = dict(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), ctl=('ctl', 'sum'))
    if 'area_S' in c: agg.update(aS=('area_S', 'sum'), a=('area', 'sum'))
    g = c.groupby('b').agg(**agg).reset_index(); e = np.sqrt(g.N + 0.75 + g.vB)
    g['per_ctl'] = 1e3 * (g.N - g.B) / g.ctl.clip(1); g['eper_ctl'] = 1e3 * e / g.ctl.clip(1)
    if 'aS' in g: g['dens'] = (g.N - g.B) / g.aS.clip(1e-12); g['edens'] = e / g.aS.clip(1e-12); g['S'] = g.aS / g.a.clip(1e-12)
    PR.append(g.assign(sample=k[0], cls=k[1], model=k[2], sel=k[3]))
PR = pd.concat(PR, ignore_index=True); PR.to_csv(OUT / 'profile_phi1.csv', index=False)
AG = []
PR = PR.copy()
def ratio_fit(x, ex, y, ey):
    kk = np.sum(x * y) / max(np.sum(x * x), 1e-12)
    for _ in range(10):
        w = 1 / (ey ** 2 + kk ** 2 * ex ** 2); kk = np.sum(w * x * y) / np.sum(w * x * x)
    return kk, float(np.sum((y - kk * x) ** 2 / (ey ** 2 + kk ** 2 * ex ** 2)))
for (sample, mname, selcol) in sorted(set(zip(PR['sample'], PR.model, PR.sel))):
    a = PR[(PR['sample'] == sample) & (PR.cls == 'gaia_pm') & (PR.model == mname) & (PR.sel == selcol)].set_index('b')
    b = PR[(PR['sample'] == sample) & (PR.cls == 'new') & (PR.model == mname) & (PR.sel == selcol)].set_index('b')
    for q, eq in (('per_ctl', 'eper_ctl'), ('dens', 'edens')):
        if q not in a or q not in b: continue
        j_ = a.index.intersection(b.index); x, y = a.loc[j_], b.loc[j_]
        m = (x.ctl > 50) & (y.ctl > 50)
        if q == 'dens': m &= (x.S >= S_MIN) & (y.S >= S_MIN) & (x.a > 0.1) & (y.a > 0.1)
        x, y = x[m], y[m]; kk, chi = ratio_fit(x[q].values, x[eq].values, y[q].values, y[eq].values)
        AG.append(dict(sample=sample, model=mname, sel=selcol, quantity=q, ratio_new_over_gaia=kk, chi2=chi, dof=int(len(x) - 1), n_bins=int(len(x)), chi2_dof=chi / max(len(x) - 1, 1)))
AG = pd.DataFrame(AG); AG.to_csv(OUT / 'shape_agreement.csv', index=False); print(AG.round(3).to_string(index=False), flush=True)

# ---------------- stream-as-injection check of S: observed / predicted on-track excess by S class within each 5-deg bin ----------------
VC = []
for cname in CLS:
    for mname in ('P', 'Cs', 'Csd'):
        c = RES[('lspsf', cname, mname, 'sel_held')]['cell']; c = c[(np.abs(c.d2c) < ON) & ~c.bad & (c.area > 0)].copy()
        c['Sq'] = pd.cut(c.Seff, [0, 0.1, 0.3, 0.6, 1.01], labels=['<0.1', '0.1-0.3', '0.3-0.6', '>0.6'])
        rows = []
        for b5, x in c.groupby('b5c'):
            dens = (x.N - x.B).sum() / max(x.area_S.sum(), 1e-12)          # this 5-deg bin's completeness-corrected density
            for q, y in x.groupby('Sq', observed=True):
                rows.append(dict(b5=b5, Sq=q, obs=(y.N - y.B).sum(), pred=dens * y.area_S.sum(), var=(y.N + y.vB).sum(), n_cells=len(y)))
        R_ = pd.DataFrame(rows).groupby('Sq', observed=True).agg(obs=('obs', 'sum'), pred=('pred', 'sum'), var=('var', 'sum'), n_cells=('n_cells', 'sum')).reset_index()
        R_['ratio'] = R_.obs / R_.pred.replace(0, np.nan); R_['e_ratio'] = np.sqrt(R_['var']) / R_.pred.replace(0, np.nan)
        VC.append(R_.assign(cls=cname, model=mname))
VC = pd.concat(VC); VC.to_csv(OUT / 'stream_injection_check.csv', index=False); print(VC.round(3).to_string(index=False), flush=True)
# predicted photometric efficiency of on-track members (LF-weighted, injections) vs the measured held-out eff (scores.csv tboxe/tol1u)
PE = []
for cname, C in CLS.items():
    lam = LF[(cname, 'Csd', 'sel_held')]; inj = INJ[(INJ.cls == C['tcls']) & (np.abs(INJ.d2c) < ON) & INJ.mb.isin(lam.index)]
    g = inj.groupby('mb')[['w', 'pm', 'held', 'prod', 'ph']].sum(); g['lam'] = lam
    for lab, mm in (('bright r0<21', g.index < 5), ('faint r0 21-23', g.index >= 5), ('all', g.index >= 0)):
        x = g[mm]
        if not len(x) or x.pm.sum() == 0: continue
        wt = x.lam * x.pm / x.w.clip(1e-12)       # member LF x PM efficiency = members with a PM-selected measurement
        PE.append(dict(cls=cname, r0=lab, S_pm=float((x.lam * x.pm / x.w.clip(1e-12)).sum() / max(x.lam.sum(), 1e-12)),
                       eff_phot_held=float((wt * (x.held / x.pm.clip(1e-12))).sum() / wt.sum()), eff_phot_prod=float((wt * (x['prod'] / x.pm.clip(1e-12))).sum() / wt.sum())))
PE = pd.DataFrame(PE); PE.to_csv(OUT / 'phot_eff_predicted.csv', index=False); print(PE.round(3).to_string(index=False), flush=True)

# ---------------- across-track width, phi1 -20..-10 (and others), per model ----------------
def gfit(x, y, e):
    f = lambda x, A, mu, s, c: A * np.exp(-0.5 * ((x - mu) / s) ** 2) + c
    try:
        p, Cv = curve_fit(f, x, y, p0=[max(np.nanmax(y), 1), 0, 0.15, 0], sigma=e, absolute_sigma=True, bounds=([0, -0.5, 0.03, -50], [1e5, 0.5, 1.5, 50]))
        return p, np.sqrt(np.diag(Cv))
    except Exception: return np.full(4, np.nan), np.full(4, np.nan)
WR = []; WP = {}
for (sample, cname, mname, selcol), r in RES.items():
    if selcol != 'sel' or mname in ('Csd_nomask',): continue
    c = r['cell']; c = c[~c.bad]
    for p1lo in (-50, -40, -30, -20, -10):
        x = c[(c.p1c >= p1lo) & (c.p1c < p1lo + 10)]; g = x.groupby('j').agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum')).reindex(range(-30, 30)).fillna(0)
        xx = (g.index.values + 0.5) * B2; y = (g.N - g.B).values; e = np.sqrt(g.N.values + 0.75 + g.vB.values)
        p, pe = gfit(xx, y, e); WP[(sample, cname, mname, p1lo)] = (xx, y, e)
        WR.append(dict(sample=sample, cls=cname, model=mname, phi1=f'{p1lo}..{p1lo + 10}', A=p[0], mu=p[1], sigma=p[2], e_sigma=pe[2], c=p[3], e_c=pe[3],
                       wing_0p3_1=float(y[(np.abs(xx) > 0.3) & (np.abs(xx) < 1)].sum()), e_wing=float(np.sqrt((e[(np.abs(xx) > 0.3) & (np.abs(xx) < 1)] ** 2).sum()))))
WR = pd.DataFrame(WR); WR.to_csv(OUT / 'width_fits.csv', index=False); print(WR[WR.phi1.isin(['-20..-10', '-40..-30'])].round(3).to_string(index=False), flush=True)

# ---------------- figures ----------------
def talk_fig(kind, fname):
    """talk-style two-panel figure (same layout / fonts / colour map as gd1_talk_maps_gaia_vs_new.py), new quantity."""
    for dark in (False, True):
        fg, bg = ('w', 'k') if dark else ('k', 'w')
        with plt.rc_context({'axes.facecolor': bg, 'figure.facecolor': bg, 'savefig.facecolor': bg, 'text.color': fg, 'axes.labelcolor': fg,
                             'xtick.color': fg, 'ytick.color': fg, 'axes.edgecolor': fg, 'font.size': 13}):
            fig, ax = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True, layout='constrained')
            for a, cname in zip(ax, CLS):
                if kind == 'cs':
                    r = RES[('full', cname, 'Csd', 'sel')]; q = r['dens']; e = SC[(SC['sample'] == 'full') & (SC.cls == cname) & (SC.model == 'Csd') & (SC.sel == 'sel') & (SC.region == 'on')].iloc[0]
                    lab = f'{CLS[cname]["lab"]}: on-stream excess {e.excess:,.0f} $\\pm$ {e.err:.0f} (coverage-class background)'; cl = 'excess per 1000\ncontrol stars'
                else:
                    r = RES[('lspsf', cname, 'Csd', 'sel')]; q = r['dens']; e = SC[(SC['sample'] == 'lspsf') & (SC.cls == cname) & (SC.model == 'Csd') & (SC.sel == 'sel') & (SC.region == 'on')].iloc[0]
                    lab = f'{CLS[cname]["lab"]}, r$_0$ < {min(CLS[cname]["r0"][1], 23):g}: completeness-corrected density'; cl = 'members per deg$^2$\n(corrected)'
                vm = np.nanpercentile(np.abs(q), 99)
                im = a.imshow(q, origin='lower', aspect='auto', extent=ext, cmap='RdBu_r', vmin=-vm, vmax=vm)
                a.contour(np.nan_to_num(r['Z'], nan=0), levels=[3, 5], colors=[fg, fg], linewidths=[0.6, 1.2], extent=ext, origin='lower')
                fig.colorbar(im, ax=a, pad=0.01, label=cl); a.set_title(lab, loc='left', fontsize=13)
                a.set_ylabel('$\\Delta\\varphi_2$ (deg)'); a.set_ylim(-SKY, SKY)
                for y in (ON, -ON): a.axhline(y, c=fg, lw=0.4, ls=':', alpha=0.6)
            ax[1].set_xlabel('$\\varphi_1$ (deg)'); ax[1].set_xlim(-65, 3)
            fig.savefig(AN / f'{fname}{"_dark" if dark else ""}.png', dpi=150); plt.close(fig)
talk_fig('cs', f'fig_gd1_talk_maps_gaia_vs_new{L.FIGSFX}_cs'); talk_fig('sf', f'fig_gd1_talk_maps_gaia_vs_new{L.FIGSFX}_sf')
# selection function maps + uncertainty
fig, ax = plt.subplots(4, 1, figsize=(15, 13), sharex=True, layout='constrained')
for a, (cname, q, lab) in zip(ax, (('gaia_pm', 'Sbin', 'S_eff (Gaia-PM, r0 16-21)'), ('new', 'Sbin', 'S_eff (new, r0 16-23)'), ('gaia_pm', 'eS', 'binomial error of S (Gaia-PM)'), ('new', 'eS', 'binomial error of S (new)'))):
    r = RES[('lspsf', cname, 'Csd', 'sel')]; im = a.imshow(r[q], origin='lower', aspect='auto', extent=ext, cmap='viridis', vmin=0, vmax=1 if q == 'Sbin' else 0.1)
    if q == 'Sbin': a.contour(np.nan_to_num(r['Sbar'], nan=0), levels=[S_MIN], colors='w', linewidths=0.8, extent=ext, origin='lower')
    fig.colorbar(im, ax=a, pad=0.01); a.set_title(lab + (f' (white: smoothed S = {S_MIN})' if q == 'Sbin' else ''), fontsize=10, loc='left'); a.set_ylabel('$\\Delta\\varphi_2$')
    for y in (ON, -ON): a.axhline(y, c='w', lw=0.4, ls=':')
ax[-1].set_xlabel('$\\varphi_1$ (deg)'); ax[-1].set_xlim(-65, 3)
fig.suptitle('Injection selection function (LS-PSF parents, member-LF-weighted over r0 bins; per 0.5 x 0.1-deg bin)', fontsize=11)
fig.savefig(OUT / 'fig_sf_selection_function.png', dpi=110); plt.close(fig)
# profiles
fig, ax = plt.subplots(4, 1, figsize=(14, 13), sharex=True, layout='constrained')
for a, (sample, q, eq, mods, lab) in zip(ax[:3], (('full', 'per_ctl', 'eper_ctl', ('P', 'Csd'), 'excess per 1000 control (full sample)'),
                                                 ('lspsf', 'dens', 'edens', ('P', 'Csd'), f'S-corrected members / deg$^2$\n(LS-PSF, r0<23; S_eff >= {S_MIN})'),
                                                 ('lspsf', 'S', None, ('Csd',), 'on-track S_eff'))):
    for cname, col in (('gaia_pm', 'C0'), ('new', 'C3')):
        for mname, ls in zip(mods, ('--', '-')):
            g = PR[(PR['sample'] == sample) & (PR.cls == cname) & (PR.model == mname) & (PR.sel == 'sel')]
            if q == 'dens': g = g[(g.S >= S_MIN) & (g.a > 0.1)]   # S-corrected points only where S_eff >= S_MIN
            if eq: a.errorbar(g.b + 0.5 + (0.15 if mname == 'Csd' else 0), g[q], yerr=g[eq], fmt='o', ls=ls, ms=3, lw=0.8, c=col, alpha=1 if mname == 'Csd' else 0.45, label=f'{cname} {mname}')
            else: a.plot(g.b + 0.5, g[q], ls, c=col, label=cname)
    a.axhline(0, c='k', lw=0.5); a.set_ylabel(lab, fontsize=9); a.legend(fontsize=8, ncol=4)
for cname, col in (('gaia_pm', 'C0'), ('new', 'C3')):
    g = PR[(PR['sample'] == 'lspsf') & (PR.cls == cname) & (PR.model == 'Csd') & (PR.sel == 'sel')]; ax[2].set_ylim(0, 1.05)
x = PR[(PR['sample'] == 'lspsf') & (PR.model == 'Csd') & (PR.sel == 'sel')].pivot(index='b', columns='cls', values=['dens', 'edens', 'S'])
m = (x['S']['gaia_pm'] >= S_MIN) & (x['S']['new'] >= S_MIN)
rt = (x['dens']['new'] / x['dens']['gaia_pm'])[m]; er = rt * np.sqrt((x['edens']['new'] / x['dens']['new']) ** 2 + (x['edens']['gaia_pm'] / x['dens']['gaia_pm']) ** 2)[m]
ax[3].errorbar(rt.index + 0.5, rt, yerr=er.abs(), fmt='o', c='k', ms=3); ax[3].set_ylim(-2, 8); ax[3].axhline(0, c='k', lw=0.5)
kk = AG[(AG['sample'] == 'lspsf') & (AG.model == 'Csd') & (AG.sel == 'sel') & (AG.quantity == 'dens')].ratio_new_over_gaia.iloc[0]; ax[3].axhline(kk, c='C3', lw=0.8, ls='--', label=f'best constant {kk:.2f}')
ax[3].set_ylabel('new / Gaia-PM density\n(S-corrected, Csd)'); ax[3].legend(fontsize=8); ax[3].set_xlabel('$\\varphi_1$ (deg)')
for a in ax:
    for xv in (-40, -32, -20): a.axvline(xv, c='0.6', lw=0.6, ls=':')
    a.axvspan(-36, -26, color='C2', alpha=0.06, lw=0)
fig.suptitle('On-track (|dphi2| < 0.25) profiles per 1 deg: production (P, faint dashed) vs coverage-class (Csd = sigma x depth) background; S-corrected densities', fontsize=10)
fig.savefig(OUT / 'fig_sf_profiles.png', dpi=110); plt.close(fig)
# width profiles phi1 -20..-10 and -40..-30, P vs Cs, full sample per class
fig, ax = plt.subplots(2, 2, figsize=(14, 8), layout='constrained', sharex=True)
for c_, p1lo in enumerate((-40, -20)):
    for r_, cname in enumerate(CLS):
        a = ax[r_, c_]
        for (sample, mname), col in ((('full', 'P'), '0.5'), (('full', 'Cs'), 'C2'), (('full', 'Csd'), 'C3'), (('full', 'Csd_bigmask'), 'C1'), (('lspsf', 'Csd'), 'C0')):
            xx, y, e = WP[(sample, cname, mname, p1lo)]; w = WR[(WR['sample'] == sample) & (WR.cls == cname) & (WR.model == mname) & (WR.phi1 == f'{p1lo}..{p1lo + 10}')].iloc[0]
            a.errorbar(xx + {'P': -0.02, 'Cs': -0.01, 'Csd': 0, 'Csd_bigmask': 0.02}[mname] + (0.01 if sample == 'lspsf' else 0), y, yerr=e, fmt='o-', ms=2, lw=0.6, c=col,
                       label=f'{sample} {mname}: sigma {w.sigma:.3f}+-{w.e_sigma:.3f}, c {w.c:.2f}')
        a.axhline(0, c='k', lw=0.5); a.axvspan(-ON, ON, color='0.92', lw=0); a.legend(fontsize=7); a.set_title(f'{cname}, phi1 {p1lo}..{p1lo + 10}', fontsize=9)
for a in ax[1]: a.set_xlabel('$\\Delta\\varphi_2$ (deg)')
for a in ax[:, 0]: a.set_ylabel('N - B per 0.1 deg')
fig.suptitle('Across-track excess: production P (grey), sigma-class Cs (green), sigma x depth Csd (red; orange = widened spur mask); blue = Csd on LS-PSF r0<23', fontsize=10)
fig.savefig(OUT / 'fig_sf_width.png', dpi=110); plt.close(fig)
print('done', flush=True)
