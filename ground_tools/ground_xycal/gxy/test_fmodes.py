#!/usr/bin/env python3
"""11-07 test of the stage B field-mode block (GXY_GAIA_MODES=1): at the converged fit the gradient of the FULL objective
  J = sum_i r_i^T W_i r_i + priors (E ridge, a_vd, Theta orders >= 2, z ~ N(0, I)),  r_i = t_i - model_i(Theta, E, a, beta) - A_i W_s z,
with the fit's final weights (Cbase + floor^2, clipped rows 0) must vanish in z, beta and Theta (finite differences, central, every
evaluation an independent predict -- apply_b.predict + the z offset computed here from the npz, not from stage_b's internals).
Reported: |grad| / |grad at z = 0| for z (that ratio measures how well the assembled z blocks reproduce the true objective).
Usage: GXY_GAIA_MODEL=... GXY_GAIA_MODES=1 test_fmodes.py <survey> <band> <field> ..."""
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sv = sys.argv[1]; os.environ['GXY_SURVEY'] = sv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM, stage_b as SB, stage_a as SA, apply_b as AB
A = SB.A
band = sys.argv[2]; fields = sys.argv[3:]; assert CM.gaia_modes_on()
D = SB.load_all(fields); D = D[D.band.values == band].reset_index(drop=True); D['c_err'] = 0.0   # c_err enters only predict's covariance
cs = D.drop_duplicates('source_id').c.values
knots = np.unique(np.round(np.quantile(cs, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(cs))
tr = np.ones(len(D), bool)
if SB.MINV: tr &= pd.Series(tr).groupby(D.visit.values).transform('sum').values >= SB.MINV
pred, Cb, f2, info = SB.fit_band(D, 3, 2, knots, c0, tr)
use = info['use']; Wt = np.linalg.inv(Cb + f2 * np.eye(2)); Wt[~use] = 0.0; t = D[['xi_g', 'eta_g']].values
A3 = np.zeros((len(D), 2, 3)); A3[:, 0, 0] = A3[:, 1, 1] = D.A_dt.values; A3[:, 0, 2] = D.A_pa.values; A3[:, 1, 2] = D.A_pd.values
ms = D.mstar.values.astype(np.int64); flds = list(info['z_fields']); zoff = info['z_off']
sc = float(os.environ.get('GXY_FM_TEST_SCALE', '1'))
# rows of each field: the npz W aligned to the field's stars exactly as stage_a did (FieldModes.align on the field's unique source_ids)
from bp3m.gaia_model import FieldModes
for q, f in enumerate(flds):
    us = np.unique(D.source_id.values[D.field.values == f].astype(np.int64))
    # stage_a aligned on the field's full calibrator set; mstar indexes that set -> rebuild it from the loader to be exact
WFa = [SA.MODES[(sv, f)]['W'] for f in flds]
for q, f in enumerate(flds):
    FM = FieldModes(info['z_files'][q]); src = D[D.field.values == f].source_id.values.astype(np.int64)
    # independent check of stage_a's alignment: the npz loadings of each row's source == MODES W[mstar]
    idx = {int(s): k for k, s in enumerate(FM.source_id)}; rows = np.where(D.field.values == f)[0]
    Wn = FM.W[[idx[int(s)] for s in src]] * sc
    assert np.allclose(Wn, WFa[q][ms[rows]]), f'{f}: loadings misaligned'
print('alignment of the npz loadings: OK', flush=True)
fid = pd.Categorical(D.field.values, categories=flds).codes
def offs(z):
    g = np.zeros((len(D), 2))
    for q in range(len(flds)):
        rows = np.where(fid == q)[0]; V = WFa[q] @ z[zoff[q]:zoff[q + 1]]; g[rows] = np.einsum('nij,nj->ni', A3[rows], V[ms[rows]])
    return g
nI = info['nI']; hiI = np.array([j for j in range(nI) if j >= 3]); precI = np.zeros((2, nI)); precI[:, hiI] = 1 / SB.SIGMA_I ** 2
nE = info['Ev'].shape[1] // 2; ridgeE = np.zeros(2 * nE)
for h in (0, nE): ridgeE[h + 3:h + nE] = 1 / SB.SIGMA_Q ** 2
def J(I):
    P = AB.predict(D, I, knots, c0, cs)[0]; r = t - P - offs(I['z']); r = np.nan_to_num(r)
    return float(np.einsum('ni,nij,nj->', r, Wt, r) + np.sum(I['Ev'] ** 2 * ridgeE) + np.sum(I['a'] ** 2 * SB.PREC_A) + np.sum(I['Theta'] ** 2 * precI) + np.sum(I['z'] ** 2))
def grad(I, key, idxs, h):
    g = []
    for j in idxs:
        Ip = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in I.items()}; Im = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in I.items()}
        Ip[key].flat[j] += h; Im[key].flat[j] -= h; g.append((J(Ip) - J(Im)) / (2 * h))
    return np.array(g)
rng = np.random.default_rng(7); I0 = {k: v for k, v in info.items()}
jz = rng.choice(len(info['z']), min(12, len(info['z'])), replace=False)
gz_opt = grad(I0, 'z', jz, 1e-3)
Iz0 = dict(I0); Iz0['z'] = np.zeros_like(info['z']); gz_0 = grad(Iz0, 'z', jz, 1e-3)
gb = grad(I0, 'beta', range(len(info['beta'])), 1e-3 * max(1, np.abs(info['beta']).max()))
jt = rng.choice(info['Theta'].size, 8, replace=False); gt = grad(I0, 'Theta', jt, 1e-4)
print(f'z: fitted rms {np.sqrt(np.mean(info["z"] ** 2)):.4f} (prior 1); |dJ/dz| at the fit {np.abs(gz_opt).max():.3e} vs at z = 0 {np.abs(gz_0).max():.3e} -> ratio {np.abs(gz_opt).max() / max(np.abs(gz_0).max(), 1e-30):.2e}')
print(f'beta: max |dJ/dbeta| {np.abs(gb).max():.3e}; Theta (8 random): max |dJ/dTheta| {np.abs(gt).max():.3e}  (J = {J(I0):.6e})')
