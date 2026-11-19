#!/usr/bin/env python3
"""11-02 selection function S for GD-1 members from injections (user: "the closest we can get to a proper selection function").
Every real point source in the footprint (|dphi2| < 3) is a TEMPLATE: a synthetic GD-1 member is placed at the template's sky
position and r0, and inherits the template's measurement properties: whether it has a PM at all, its per-axis PM covariance in
the GD-1 frame (CFHT / SDSS / PS1 / Gaia, whichever prep() used: actual epoch set, span and per-detection errors), which colours
exist (survey coverage, err < 0.3), each colour's error and photometric system, and its Gaia 5p/6p status (-> Gaia-PM / new class).
Member truth: PM = stream track + N(0, SIG_PM_INT) per axis; colour = MIST [Fe/H] -2 main sequence + empirical locus offset
+ N(0, s_int) of the TRUTH loci (sub-giants / giants, M_r < MR_LO: the isochrone's post-turnoff branch + the locus shift at MR_LO).
Measured = truth + N(0, template covariance).  Selection = production: tboxe (track box, half-widths max(PWB18, 2 x median
sigma(r0)), sigma < 2.5; parallax cut assumed passed) & tol1u with the TEST loci.
  S_prod: truth = all-star loci, test = all-star loci (production selection).
  S_held: truth = the star's own-half loci, test = the other half's loci (= the held-out selection p_tol1u_held).
Template colour matching (errors depend on colour at fixed r0; members are bluer than most field stars): a template WITH an
LS g-r is used only if |g-r - member g-r(M_r)| < DGR, re-weighted by 1 / (matched fraction) in its (r0 0.25-mag bin, LS system)
group of the strip, so colour availability is that of all templates while the errors are those of member-coloured stars.  Groups
with LS g-r templates but none matched are counted (n_group_unmatched) and use all their templates with weight 1 (logged).
Template parent (11-02, after a census: 85 % of the CFHT 'point sources' at r0 21-22 and 93 % at 22-23 have NO LS DR10 counterpart
within 0.7" and almost never a PM (0.1 %), while 97 % / 89 % of the objects that do have a PM are LS type PSF): templates are point
sources with an LS DR10 type-PSF match and r0 < 23 (LS is complete there); the S-arm maps restrict the selected and control stars
to the same parent (ls_psf flag, written per strip to inject/lspsf_<strip>.parquet for the sigma < 2.5 rows).
Output full/diag_faint_track_1102/inject/S_<strip>.parquet: per (cell1, cell2, mb, cls) weighted sums w, w*pass for PM-only,
S_prod, S_held, S_prod_phot_only, and w^2 terms (binomial errors)."""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
G = L.G; D = L.DIAG; OUT = D / 'inject'; OUT.mkdir(exist_ok=True)
SIG_PM_INT, DGR, CELL = 0.2, 0.2, 0.05
ISO0 = G['ISOS'][0]; KTO = G['KTO']
def up_colour(k, sv, Mr):
    """post-turnoff branch colour (phase <= 2 isochrone beyond the turnoff, ordered along the giant branch where M_r decreases)."""
    a, b = G['iso_cols'](k, sv); c = (ISO0[a] - ISO0[b]).values[KTO:]; M = ISO0.CFHT_r.values[KTO:]
    # keep the monotonic upper part (the RGB from its base): running minimum of M from the turnoff on
    keep = M <= np.minimum.accumulate(M) + 1e-9; c, M = c[keep], M[keep]; o = np.argsort(M)
    return np.interp(Mr, M[o], c[o])
def truth_colour(LS, k, sysa, Mr, rng):
    out = np.full(len(Mr), np.nan); ms = Mr >= L.MR_LO
    for sv in np.unique(sysa):
        m = sysa == sv; mm = m & ms; mu = m & ~ms
        out[mm] = L.iso_ms(k, sv, Mr[mm]) + L.off_at(LS, k, sv, Mr[mm])
        if mu.any(): out[mu] = up_colour(k, sv, Mr[mu]) + float(L.off_at(LS, k, sv, np.array([L.MR_LO]))[0])
    return out + rng.normal(0, LS['sint'][k], len(Mr))
KS = L.KS; RMAX = 23.0; COLS = ['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'rr', 'Mr', 'sig', 's1', 's2', 'r12', 'gaia_id', 'gaia_astrometric_params_solved', 'half'] + [f'{k}{x}' for k in KS for x in ('', '_e', '_s')]
strips = sorted(glob.glob(str(D / 'stars/strip_*.parquet'))); log = []
for si, f in enumerate(strips):
    o = OUT / f'S_{Path(f).stem}.parquet'
    if o.exists(): continue
    t = pd.read_parquet(f, columns=COLS)
    if not len(t): pd.DataFrame().to_parquet(o); continue
    t = t[L.in_fp(t.cell1.values, t.cell2.values)].reset_index(drop=True)
    lt = pd.read_parquet(L.G['O'] / L.STRIPS / Path(f).name, columns=['ra', 'dec', 'ls_type'])
    t = t.merge(lt, on=['ra', 'dec'], how='left', validate='many_to_one'); t['ls_psf'] = (t.ls_type == 'PSF').values
    t[(t.sig < L.SIGMAX)][['ra', 'dec', 'ls_psf']].to_parquet(OUT / f'lspsf_{Path(f).stem}.parquet', index=False)
    n0 = len(t); t = t[t.ls_psf & (t.rr < RMAX)].reset_index(drop=True)
    p1c = (t.cell1.values + 0.5) * CELL; d2c = (t.cell2.values + 0.5) * CELL - np.polyval(L.PHI2, p1c); t = t[np.abs(d2c) < 3.0].reset_index(drop=True)
    n = len(t); rng = np.random.default_rng(1000 + si); Mr = t.Mr.values.astype(float); rr = t.rr.values.astype(float)
    # ---- colour-matching weights (truth = all-star loci for the matching colour)
    sys_gr = np.asarray(t.ls_gr_s).astype(str); cm = np.full(n, np.nan); ms = Mr >= L.MR_LO
    for sv in np.unique(sys_gr):
        m = (sys_gr == sv) & ms; cm[m] = L.iso_ms('ls_gr', sv, Mr[m]) + L.off_at(L.LOCI['all'], 'ls_gr', sv, Mr[m])
    hasgr = np.isfinite(t.ls_gr.values) & np.isfinite(t.ls_gr_e.values) & ms & np.isfinite(cm)
    match = hasgr & (np.abs(t.ls_gr.values - cm) < DGR); w = np.ones(n); grp = pd.Series(np.floor((rr - 16) / 0.25).astype(int) * 10 + (sys_gr == 'S'))
    nunm = 0
    for gk, idx in grp[hasgr].groupby(grp[hasgr]).groups.items():
        idx = np.asarray(idx); fm = match[idx].mean()
        if fm > 0: w[idx] = np.where(match[idx], 1 / fm, 0.0)
        else: nunm += 1
    # ---- PM: template covariance, member at the track
    hasp = np.isfinite(t.sig.values) & (t.sig.values < L.SIGMAX) & np.isfinite(t.s1.values) & np.isfinite(t.s2.values)
    s1 = np.nan_to_num(t.s1.values.astype(float)); s2 = np.nan_to_num(t.s2.values.astype(float)); r12 = np.clip(np.nan_to_num(t.r12.values.astype(float)), -0.999, 0.999)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    e1 = s1 * z1; e2 = s2 * (r12 * z1 + np.sqrt(1 - r12 ** 2) * z2)
    dmu1 = e1 + rng.normal(0, SIG_PM_INT, n); dmu2 = e2 + rng.normal(0, SIG_PM_INT, n)
    pm_ok = hasp & L.tboxe(dmu1, dmu2, np.where(hasp, t.sig.values, 99.0), np.ones(n, bool), rr)
    # ---- photometry: template availability / errors / systems, member truth colours
    isA = (t.half.values == 'A'); res = {}
    noise = {k: rng.standard_normal(n) for k in KS}
    for arm, truth, test in (('prod', None, None), ('held', 'own', 'other')):
        X = pd.DataFrame(dict(rr=rr, Mr=Mr))
        for k in KS:
            sysa = np.asarray(t[f'{k}_s']).astype(str); e = t[f'{k}_e'].values.astype(float); has = np.isfinite(t[k].values) & np.isfinite(e)
            if arm == 'prod': c = truth_colour(L.LOCI['all'], k, sysa, Mr, rng)
            else: c = np.where(isA, truth_colour(L.LOCI['A'], k, sysa, Mr, rng), truth_colour(L.LOCI['B'], k, sysa, Mr, rng))
            X[k] = np.where(has, c + e * noise[k], np.nan); X[f'{k}_e'] = np.where(has, e, np.nan); X[f'{k}_s'] = sysa
        if arm == 'prod':
            _, _, pall, ptol = L.phot_flags(L.LOCI['all'], X); res['ph_prod'] = pall | ptol
        else:
            _, _, pa, ta = L.phot_flags(L.LOCI['B'], X); _, _, pb, tb = L.phot_flags(L.LOCI['A'], X)   # A stars tested with B loci and vice versa
            res['ph_held'] = np.where(isA, pa | ta, pb | tb)
    cls = np.where((t.gaia_id.values > 0) & np.isin(t.gaia_astrometric_params_solved.values, [31, 95]), 1, 0)
    A_ = pd.DataFrame(dict(cell1=t.cell1.values, cell2=t.cell2.values, mb=L.mbin(rr), cls=cls, w=w, w2=w ** 2,
                           pm=w * pm_ok, prod=w * (pm_ok & res['ph_prod']), held=w * (pm_ok & res['ph_held']), ph=w * res['ph_prod'],
                           pm2=w ** 2 * pm_ok, prod2=w ** 2 * (pm_ok & res['ph_prod']), held2=w ** 2 * (pm_ok & res['ph_held']), n=1))
    A_ = A_.groupby(['cell1', 'cell2', 'mb', 'cls']).sum().reset_index()
    for c in A_.columns:
        if A_[c].dtype == np.float64: A_[c] = A_[c].astype(np.float32)
    A_.to_parquet(o, index=False)
    m21 = rr >= 21
    print(f'[{si + 1}/{len(strips)}] {Path(f).stem}: {n} templates (of {n0} point sources), matched-colour groups unmatched {nunm}; S_prod r0<21 {np.average(pm_ok & res["ph_prod"], weights=w * ~m21) if (w * ~m21).sum() else np.nan:.3f}, '
          f'r0>=21 {np.average(pm_ok & res["ph_prod"], weights=w * m21) if (w * m21).sum() else np.nan:.3f}; PM-only r0>=21 {np.average(pm_ok, weights=w * m21) if (w * m21).sum() else np.nan:.3f}', flush=True)
print('done', flush=True)
