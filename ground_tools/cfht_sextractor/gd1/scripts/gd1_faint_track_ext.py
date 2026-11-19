#!/usr/bin/env python3
"""11-02 follow-up (user ~21:25): one pass over the 76 strips for
 (1) a Gaia-only PM arm: for every star with a usable Gaia DR3 PM (5p/6p, RUWE < 1.4, finite; the production gok cuts) the tboxe test
     with the GAIA PM alone (observed-frame PM relative to the track, Gaia covariance rotated to the GD-1 frame; same half-widths,
     sigma < 2.5, parallax cut), its control flag (|dmu_Gaia| > 5), and the production photometric flags (all-star and held-out loci);
 (2) the held-out Gaia comparison: ground PM (CFHT + SDSS + PS1; the build never uses a Gaia position or PM in the PM fit) and Gaia PM
     with covariances in RA/Dec, G, gaia_fit_half (calib_frame.fit_half: the 70 % that calibrate CFHT, SDSS and PS1 maps);
 (3) injections v2 (gd1_faint_track_inject.py model, unchanged truth / noise / selection) with three template sets:
     cls 0 / 1  LS-PSF templates r0 < 23, best-of PM, class new / Gaia-PM            (= inject/, re-run for one consistent pass)
     cls 2      LS-PSF templates r0 < 23 with a usable Gaia PM, Gaia-only PM (Gaia covariance)
     cls 10     CFHT-morphology templates r0 >= 22 (any LS status): |spread| < 2.5 spreaderr + 0.0005 (consistent with a point source;
                excludes the negative-spread single-detection artefacts that dominate the faint 'point sources' and resolved galaxies),
                best-of PM, non-Gaia-PM only (class new).  Used for r0 23-24.5; validated against cls 0 x D at r0 22-23.
     cls 11     cls 10 with spreaderr < 0.003 and >= 2 CFHT r detections (strict);  cls 12  cls 10 that are also LS-PSF (overlap).
Outputs full/diag_faint_track_1102/ext/: gaia_<strip>.parquet, flags_<strip>.parquet (sigma < 2.5 rows: ls_psf, cfht_star), and
inject_v2/S_<strip>.parquet.  Nothing existing is overwritten."""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
G = L.G; D = L.DIAG; OUT = D / 'ext'; OUT.mkdir(exist_ok=True); OI = D / 'inject_v2'; OI.mkdir(exist_ok=True)
SIG_PM_INT, DGR, CELL = 0.2, 0.2, 0.05; to_gd1 = G['to_gd1']
ISO0 = G['ISOS'][0]; KTO = G['KTO']
def up_colour(k, sv, Mr):
    a, b = G['iso_cols'](k, sv); c = (ISO0[a] - ISO0[b]).values[KTO:]; M = ISO0.CFHT_r.values[KTO:]
    keep = M <= np.minimum.accumulate(M) + 1e-9; c, M = c[keep], M[keep]; o = np.argsort(M)
    return np.interp(Mr, M[o], c[o])
def truth_colour(LS, k, sysa, Mr, rng):
    out = np.full(len(Mr), np.nan); ms = Mr >= L.MR_LO
    for sv in np.unique(sysa):
        m = sysa == sv; mm = m & ms; mu = m & ~ms
        out[mm] = L.iso_ms(k, sv, Mr[mm]) + L.off_at(LS, k, sv, Mr[mm])
        if mu.any(): out[mu] = up_colour(k, sv, Mr[mu]) + float(L.off_at(LS, k, sv, np.array([L.MR_LO]))[0])
    return out + rng.normal(0, LS['sint'][k], len(Mr))
KS = L.KS
SC = ['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'rr', 'Mr', 'sig', 's1', 's2', 'r12', 'dmu1', 'dmu2', 'plx_ok', 'useg', 'gaia_id',
      'gaia_astrometric_params_solved', 'half', 'ls_r0'] + [f'{k}{x}' for k in KS for x in ('', '_e', '_s')]
XC = ['ra', 'dec', 'ls_type', 'spread', 'spreaderr', 'n_det_r', 'gaia_ra', 'gaia_dec', 'gaia_pmra', 'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error',
      'gaia_pmra_pmdec_corr', 'gaia_ruwe', 'gaia_parallax', 'gaia_parallax_error', 'gaia_phot_g_mean_mag', 'gaia_fit_half', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy',
      'n_season', 'span']
def weights(t, Mr, rr, ms):
    sys_gr = np.asarray(t.ls_gr_s).astype(str); cm = np.full(len(t), np.nan)
    for sv in np.unique(sys_gr):
        m = (sys_gr == sv) & ms; cm[m] = L.iso_ms('ls_gr', sv, Mr[m]) + L.off_at(L.LOCI['all'], 'ls_gr', sv, Mr[m])
    hasgr = np.isfinite(t.ls_gr.values) & np.isfinite(t.ls_gr_e.values) & ms & np.isfinite(cm)
    match = hasgr & (np.abs(t.ls_gr.values - cm) < DGR); w = np.ones(len(t)); grp = pd.Series(np.floor((rr - 16) / 0.25).astype(int) * 10 + (sys_gr == 'S'))
    nunm = 0
    for gk, idx in grp[hasgr].groupby(grp[hasgr]).groups.items():
        idx = np.asarray(idx); fm = match[idx].mean()
        if fm > 0: w[idx] = np.where(match[idx], 1 / fm, 0.0)
        else: nunm += 1
    return w, nunm
def pm_pass(s1, s2, r12, sig, hasp, rr, rng):
    n = len(rr); s1 = np.nan_to_num(s1); s2 = np.nan_to_num(s2); r12 = np.clip(np.nan_to_num(r12), -0.999, 0.999)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n); e1 = s1 * z1; e2 = s2 * (r12 * z1 + np.sqrt(1 - r12 ** 2) * z2)
    return hasp & L.tboxe(e1 + rng.normal(0, SIG_PM_INT, n), e2 + rng.normal(0, SIG_PM_INT, n), np.where(hasp, sig, 99.0), np.ones(n, bool), rr)
def phot_clone(t, Mr, rr, rng):
    isA = (t.half.values == 'A'); noise = {k: rng.standard_normal(len(t)) for k in KS}; res = {}
    for arm in ('prod', 'held'):
        X = pd.DataFrame(dict(rr=rr, Mr=Mr))
        for k in KS:
            sysa = np.asarray(t[f'{k}_s']).astype(str); e = t[f'{k}_e'].values.astype(float); has = np.isfinite(t[k].values) & np.isfinite(e)
            c = truth_colour(L.LOCI['all'], k, sysa, Mr, rng) if arm == 'prod' else np.where(isA, truth_colour(L.LOCI['A'], k, sysa, Mr, rng), truth_colour(L.LOCI['B'], k, sysa, Mr, rng))
            X[k] = np.where(has, c + e * noise[k], np.nan); X[f'{k}_e'] = np.where(has, e, np.nan); X[f'{k}_s'] = sysa
        if arm == 'prod': _, _, pa, ta = L.phot_flags(L.LOCI['all'], X); res['prod'] = pa | ta
        else:
            _, _, pa, ta = L.phot_flags(L.LOCI['B'], X); _, _, pb, tb = L.phot_flags(L.LOCI['A'], X); res['held'] = np.where(isA, pa | ta, pb | tb)
    return res
def agg(t, w, cls, pm_ok, ph):
    A_ = pd.DataFrame(dict(cell1=t.cell1.values, cell2=t.cell2.values, mb=L.mbin(t.rr.values.astype(float)), cls=cls, w=w, w2=w ** 2, pm=w * pm_ok,
                           prod=w * (pm_ok & ph['prod']), held=w * (pm_ok & ph['held']), n=1))
    return A_.groupby(['cell1', 'cell2', 'mb', 'cls']).sum().reset_index()

strips = sorted(glob.glob(str(D / 'stars/strip_*.parquet')))
for si, f in enumerate(strips):
    name = Path(f).stem; o = OI / f'S_{name}.parquet'
    if o.exists(): continue
    t = pd.read_parquet(f, columns=SC)
    if not len(t):
        for p_ in (o, OUT / f'gaia_{name}.parquet', OUT / f'flags_{name}.parquet'): pd.DataFrame().to_parquet(p_)
        continue
    t = t[L.in_fp(t.cell1.values, t.cell2.values)].reset_index(drop=True)
    x = pd.read_parquet(G['O'] / L.STRIPS / Path(f).name, columns=XC)
    t = t.merge(x, on=['ra', 'dec'], how='left', validate='many_to_one')
    p1c = (t.cell1.values + 0.5) * CELL; d2c = (t.cell2.values + 0.5) * CELL - np.polyval(L.PHI2, p1c); t = t[np.abs(d2c) < 3.0].reset_index(drop=True)
    n = len(t); rng = np.random.default_rng(5000 + si); Mr = t.Mr.values.astype(float); rr = t.rr.values.astype(float)
    t['ls_psf'] = (t.ls_type == 'PSF').values
    t['cfht_star'] = (np.isfinite(t.spread) & np.isfinite(t.spreaderr) & (np.abs(t.spread) < 2.5 * t.spreaderr + 0.0005)).values
    # ---- Gaia-only PM (production gok; observed-frame PM relative to the track, as prep())
    gok = ((t.gaia_id > 0) & (t.gaia_astrometric_params_solved >= 31) & (t.gaia_ruwe < 1.4) & np.isfinite(t.gaia_pmra) & np.isfinite(t.gaia_pmdec)).values
    ge, gd_, gcr = t.gaia_pmra_error.values, t.gaia_pmdec_error.values, t.gaia_pmra_pmdec_corr.values
    Cg = np.stack([np.stack([ge ** 2, gcr * ge * gd_], -1), np.stack([gcr * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, g1, g2, Cgg = to_gd1(t.gaia_ra.values, t.gaia_dec.values, t.gaia_pmra.values, t.gaia_pmdec.values, Cg)
    t1, t2 = np.polyval(L.G['P']['mu1_poly'], t.phi1.values), np.polyval(L.G['P']['mu2_poly'], t.phi1.values)
    t['gdmu1'], t['gdmu2'] = g1 - t1, g2 - t2; t['gs1'] = np.sqrt(Cgg[:, 0, 0]); t['gs2'] = np.sqrt(Cgg[:, 1, 1]); t['gr12'] = Cgg[:, 0, 1] / (t.gs1 * t.gs2)
    t['gsig'] = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2); t['gok'] = gok
    u = t.useg.values.astype(bool)
    if u.any():
        dd = np.nanmax(np.abs(np.r_[t.gdmu1.values[u] - t.dmu1.values[u], t.gdmu2.values[u] - t.dmu2.values[u], t.gsig.values[u] - t.sig.values[u]]))
        if dd > 1e-4: raise RuntimeError(f'{name}: Gaia-only PM != best-of PM where useg ({dd})')
    t['tboxe_g'] = gok & L.tboxe(t.gdmu1.values, t.gdmu2.values, np.where(gok, t.gsig.values, 99.0), t.plx_ok.values.astype(bool), rr)
    t['ctrl_g'] = gok & (t.gsig.values < L.SIGMAX) & ((np.abs(t.gdmu1.values) > 5) | (np.abs(t.gdmu2.values) > 5))
    t['tboxe_b'] = L.tboxe(t.dmu1.values, t.dmu2.values, t.sig.values, t.plx_ok.values.astype(bool), rr)
    need = t.tboxe_g.values | t.tboxe_b.values
    for v in ('all', 'held'):
        t[f'p_{v}'] = False
    if need.any():
        X = t[need].reset_index(drop=True); isA = X.half.values == 'A'; R_ = {}
        for v in ('all', 'A', 'B'):
            _, _, pa, ta = L.phot_flags(L.LOCI[v], X); R_[v] = pa | ta
        t.loc[need, 'p_all'] = R_['all']; t.loc[need, 'p_held'] = np.where(isA, R_['B'], R_['A'])
    keepg = gok | t.tboxe_b.values
    gcols = ['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'rr', 'half', 'gaia_id', 'gaia_astrometric_params_solved', 'gaia_phot_g_mean_mag', 'gaia_fit_half', 'gok',
             'useg', 'sig', 'gsig', 'gdmu1', 'gdmu2', 'gs1', 'gs2', 'tboxe_g', 'ctrl_g', 'tboxe_b', 'p_all', 'p_held', 'plx_ok', 'ls_psf', 'cfht_star',
             'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'gaia_pmra', 'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'n_season', 'span']
    t[keepg][gcols].to_parquet(OUT / f'gaia_{name}.parquet', index=False)
    t[t.sig < L.SIGMAX][['ra', 'dec', 'ls_psf', 'cfht_star']].to_parquet(OUT / f'flags_{name}.parquet', index=False)
    # ---- injections
    ms = Mr >= L.MR_LO; parts = []; nunm = 0
    hasp_b = np.isfinite(t.sig.values) & (t.sig.values < L.SIGMAX) & np.isfinite(t.s1.values) & np.isfinite(t.s2.values)
    hasp_g = gok & (t.gsig.values < L.SIGMAX)
    gpm = (t.gaia_id.values > 0) & np.isin(t.gaia_astrometric_params_solved.values, [31, 95])
    sub = rng.random(n) < 0.35      # CFHT-morphology templates: a fixed 35 % random subsample (S is a ratio; cost)
    for setname, m in (('ls', t.ls_psf.values & (rr < 23)), ('cfht', t.cfht_star.values & (rr >= 22) & ~gpm & sub)):
        if not m.any(): continue
        tt = t[m].reset_index(drop=True); w, nu = weights(tt, Mr[m], rr[m], ms[m]); nunm += nu
        ph = phot_clone(tt, Mr[m], rr[m], rng)
        pmb = pm_pass(tt.s1.values, tt.s2.values, tt.r12.values, tt.sig.values, hasp_b[m], rr[m], rng)
        if setname == 'ls':
            parts.append(agg(tt, w, np.where(gpm[m], 1, 0), pmb, ph))
            gm = hasp_g[m] | gok[m]
            if gm.any():
                pmg = pm_pass(tt.gs1.values, tt.gs2.values, tt.gr12.values, tt.gsig.values, hasp_g[m], rr[m], rng)
                parts.append(agg(tt[gok[m]], w[gok[m]], 2, pmg[gok[m]], {k: v[gok[m]] for k, v in ph.items()}))
        else:
            parts.append(agg(tt, w, 10, pmb, ph))
            st = (tt.spreaderr.values < 0.003) & (tt.n_det_r.fillna(0).values >= 2)      # cls 11: strict (well-measured morphology, >= 2 r detections)
            if st.any(): parts.append(agg(tt[st], w[st], 11, pmb[st], {k: v[st] for k, v in ph.items()}))
            lp = tt.ls_psf.values                                                       # cls 12: CFHT-star AND LS-PSF (overlap check)
            if lp.any(): parts.append(agg(tt[lp], w[lp], 12, pmb[lp], {k: v[lp] for k, v in ph.items()}))
    A_ = pd.concat(parts, ignore_index=True)
    for c in A_.columns:
        if A_[c].dtype == np.float64: A_[c] = A_[c].astype(np.float32)
    A_.to_parquet(o, index=False)
    print(f'[{si + 1}/{len(strips)}] {name}: {n} rows; Gaia PM {int(gok.sum())} (tboxe_g {int(t.tboxe_g.sum())}, best-of tboxe {int(t.tboxe_b.sum())}); '
          f'templates LS-PSF<23 {int((t.ls_psf & (t.rr < 23)).sum())}, CFHT-star>=22 non-Gaia {int((t.cfht_star & (t.rr >= 22) & ~gpm).sum())}; unmatched colour groups {nunm}', flush=True)
print('done', flush=True)
