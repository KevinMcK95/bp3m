#!/usr/bin/env python3
"""11-03 (user: "yes, regenerate gd1 figures"): key numbers of the faint-track / selection-function arm (LAB §6ch / §6ci), v3ps1
(full/diag_faint_track_1102, PM-only Gaia propagation) next to v4ps1 (full/diag_faint_track_v4ps1, full 5D propagation), from the
tables the arm scripts wrote; nothing is refitted.  Output full/diag_faint_track_v4ps1/compare_v3ps1_v4ps1.csv (+ printed).
Spur expectation for new stars (as LAB §6ch): E = spur_Gaia(Csd) x [new / Gaia on-track excess at phi1 -36..-26] x [S_new(spur) /
S_new(on, same phi1)] / [S_Gaia(spur) / S_Gaia(on)], error from the three excess errors in quadrature (S taken as exact)."""
import numpy as np, pandas as pd
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
O = GD1_DIR / 'full'
DIRS = {'v3ps1': O / 'diag_faint_track_1102', 'v4ps1': O / 'diag_faint_track_v4ps1'}
rows = []
def add(key, b, v, e=np.nan): rows.append(dict(quantity=key, build=b, value=v, err=e))
for b, D in DIRS.items():
    I = pd.read_csv(D / 'arm_sf/integrated.csv')
    def g(sample, cls, model, sel, region):
        r = I[(I['sample'] == sample) & (I.cls == cls) & (I.model == model) & (I.sel == sel) & (I.region == region)]
        assert len(r) == 1, (b, sample, cls, model, sel, region, len(r)); return r.iloc[0]
    for cls in ('gaia_pm', 'new'):
        for m in ('P', 'Csd'):
            r = g('full', cls, m, 'sel_held', 'on'); add(f'on-stream held-out excess, full, {cls}, {m}', b, r.excess, r.err)
        r = g('lspsf', cls, 'Csd', 'sel_held', 'on'); add(f'on-stream held-out excess, lspsf, {cls}, Csd', b, r.excess, r.err)
        for m in ('P', 'Csd'):
            r = g('full', cls, m, 'sel', 'spur'); add(f'spur excess, full, {cls}, {m}', b, r.excess, r.err)
        r = g('lspsf', cls, 'Csd', 'sel', 'spur'); add(f'spur excess, lspsf, {cls}, Csd', b, r.excess, r.err)
        r = g('lspsf', cls, 'Csd', 'sel', 'mirror'); add(f'mirror excess, lspsf, {cls}, Csd', b, r.excess, r.err)
        r = g('full', cls, 'Csd_nomask', 'sel', 'spur'); add(f'spur excess, full, {cls}, Csd_nomask', b, r.excess, r.err)
        r = g('full', cls, 'Csd', 'sel', 'wing_m20_m10'); add(f'wing excess phi1 -20..-10, full, {cls}, Csd', b, r.excess, r.err)
    gs, ns = g('full', 'gaia_pm', 'Csd', 'sel', 'spur'), g('lspsf', 'new', 'Csd', 'sel', 'spur')
    go, no = g('lspsf', 'gaia_pm', 'Csd', 'sel', 'on_m36_m26'), g('lspsf', 'new', 'Csd', 'sel', 'on_m36_m26')
    gsl = g('lspsf', 'gaia_pm', 'Csd', 'sel', 'spur')
    Sn = (ns.area_S / ns.area) / (no.area_S / no.area); Sg = (gsl.area_S / gsl.area) / (go.area_S / go.area); q = no.excess / go.excess
    E = gs.excess * q * Sn / Sg; eE = E * np.sqrt((gs.err / gs.excess) ** 2 + (no.err / no.excess) ** 2 + (go.err / go.excess) ** 2)
    add('new/Gaia on-track ratio at phi1 -36..-26 (lspsf Csd)', b, q); add('S_new spur', b, ns.area_S / ns.area); add('S_new on-track phi1 -36..-26', b, no.area_S / no.area)
    add('S_Gaia spur / on-track', b, Sg); add('expected new-star spur count', b, E, eE)
    A = pd.read_csv(D / 'arm_sf/shape_agreement.csv')
    for m, sel in (('Csd', 'sel'), ('Csd', 'sel_held'), ('P', 'sel')):
        r = A[(A['sample'] == 'lspsf') & (A.model == m) & (A.sel == sel) & (A.quantity == 'dens')].iloc[0]
        add(f'new/Gaia S-corrected density ratio, lspsf {m} {sel}', b, r.ratio_new_over_gaia); add(f'  chi2/dof, lspsf {m} {sel}', b, r.chi2_dof); add(f'  dof, lspsf {m} {sel}', b, r.dof)
    r = A[(A['sample'] == 'lspsf') & (A.model == 'Csd') & (A.sel == 'sel') & (A.quantity == 'per_ctl')].iloc[0]; add('  chi2/dof per 1000 control (old normalisation), lspsf Csd', b, r.chi2_dof)
    H = pd.read_csv(D / 'arm_sf/heldout_background_side_split.csv')
    for cls in ('new', 'gaia_pm'):
        for m in ('P', 'Cs', 'Csd'):
            r = H[(H['sample'] == 'full') & (H.cls == cls) & (H.model == m)].iloc[0]
            add(f'side-split deviance, full {cls} {m} ({int(r.nbins)} bins)', b, r.deviance); add(f'  pred/obs - 1, full {cls} {m}', b, r.B_scored / r.N_scored - 1)
    V = pd.read_csv(D / 'arm_sf/stream_injection_check.csv')
    for sq in ('0.1-0.3', '0.3-0.6', '>0.6', '<0.1'):
        r = V[(V.cls == 'new') & (V.model == 'Csd') & (V.Sq == sq)].iloc[0]; add(f'stream-as-injection obs/pred, new Csd, S {sq}', b, r.ratio, r.e_ratio)
    r = V[(V.cls == 'gaia_pm') & (V.model == 'Csd') & (V.Sq == '>0.6')].iloc[0]; add('stream-as-injection obs/pred, gaia_pm Csd, S >0.6', b, r.ratio, r.e_ratio)
    W = pd.read_csv(D / 'arm_sf/width_fits.csv'); add('_width table rows', b, len(W))
    C = pd.read_csv(D / 'arm_sf2/comparison_heldout.csv')
    for sub, cls in (('all', 'gaia_only'), ('all', 'gaia_pm'), ('all', 'new'), ('all', 'gaia_pm+new'), ('heldout_gaia', 'gaia_only'), ('heldout_gaia', 'gaia_pm')):
        r = C[(C.subset == sub) & (C.cls == cls)].iloc[0]
        add(f'sf2 held-out excess {sub} {cls}', b, r.excess_heldout, r.err); add(f'  S/N {sub} {cls}', b, r.SN); add(f'  purity {sub} {cls}', b, r.purity)
    A2 = pd.read_csv(D / 'arm_sf2/shape_agreement.csv')
    for pair in ('new_r23/gaia_pm', 'new/gaia_pm', 'new_r23/gaia_only', 'new/gaia_only', 'gaia_pm/gaia_only'):
        r = A2[(A2.pair == pair) & (A2.sel == 'sel')].iloc[0]; add(f'sf2 shape {pair}: ratio', b, r.ratio); add(f'  sf2 shape {pair}: chi2/dof', b, r.chi2_dof); add(f'  sf2 shape {pair}: dof', b, r.dof)
    CV = pd.read_csv(D / 'arm_sf2/cfht_template_validation_r22_23.csv'); add('_cfht template rows', b, len(CV))
    P = pd.read_csv(D / 'gaiacmp/precision_G.csv')
    for sub in ('held', 'clean'):
        p = P[(P.subset == sub) & (P.bin_lo >= 16) & (P.bin_lo < 21)]
        add(f'{sub} n (G 16-21)', b, p.n.sum())
        for c in ('pull_sd_ra', 'pull_sd_dec', 'pull_csd_ra', 'pull_csd_dec', 'chi2_med_over_1386'):
            add(f'{sub} {c} min (G 16-21)', b, p[c].min()); add(f'{sub} {c} max (G 16-21)', b, p[c].max())
    p = P[(P.subset == 'held')].set_index('bin_lo')
    for gl in (16.0, 18.0, 19.5, 20.0, 20.5):
        add(f'held G {gl}: sig_ground_med', b, p.loc[gl, 'sig_ground_med']); add(f'held G {gl}: ratio_med', b, p.loc[gl, 'ratio_med']); add(f'held G {gl}: frac ground better', b, p.loc[gl, 'frac_ground_better'])
    f = P[(P.subset == 'fit') & (P.bin_lo >= 16) & (P.bin_lo < 18.5)]; add('fit-half pull_sd_ra range lo (G<18.5)', b, f.pull_sd_ra.min()); add('fit-half pull_sd_ra range hi (G<18.5)', b, f.pull_sd_ra.max())
T = pd.DataFrame(rows)
W = T.pivot_table(index='quantity', columns='build', values=['value', 'err'], sort=False)
W.columns = [f'{a}_{c}' for a, c in W.columns]; W = W.reindex(columns=[c for c in ('value_v3ps1', 'err_v3ps1', 'value_v4ps1', 'err_v4ps1') if c in W.columns])
W['diff_v4_minus_v3'] = W.value_v4ps1 - W.value_v3ps1
W.to_csv(DIRS['v4ps1'] / 'compare_v3ps1_v4ps1.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); print(W.round(3).to_string())
