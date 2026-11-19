#!/usr/bin/env python3
"""Talk figure (user 11-02): depth-corrected GD-1 excess maps split by Gaia DR3 proper motion.
Same production selection (GD1_BUILD=v2p, select_final_v2p: tboxe + tol1u) and the same background model as gd1_final_maps.py
(left unchanged): B = sum_mb C(cell, mb) * rho_X(b5, mb), C = control-sample counts (PM depth tracer, shared by both classes),
rho_X = (selected_X + 1/2) / control in the off-stream region (0.75 < |dphi2| < 3, spur box excluded) of the same 5-deg phi1 bin and
r_0 bin, now computed per class X:
  gaia_pm : candidates with a Gaia DR3 5p/6p solution (release r1 gaia_astrometric_params_solved 31 / 95)
  new     : all others (no Gaia counterpart, or Gaia 2p position only)
Maps: smoothed (N - B) per 1000 smoothed control stars, control restricted to each class's magnitude range (gaia_pm r_0 16-21, where
all but one on-track Gaia-PM star lies; new 16-24.5), contours 3 / 5 sigma (variance max(B, N) + var B), exactly as production.
Integrated on-stream excess per class: cells with |dphi2| < 0.25 and a defined background, N - B +- sqrt(N + var B).
Outputs: analysis/fig_gd1_talk_maps_gaia_vs_new{,_dark}.png, analysis/gd1_maps_gaia_vs_new_excess.csv.
11-02 evening: input via GD1_TALK_INPUT (gd1_talk_input.py; default v3ps1 = select_final_v3ps1, Gaia class from strips_v3ps1); outputs
carry the input's suffix (_v3ps1); GD1_TALK_INPUT=r1 reproduces the r1 files above.  Figure code unchanged."""
import json, numpy as np, pandas as pd, pyarrow.dataset as ds, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter
import sys; sys.path.insert(0, str(Path(__file__).parent)); from gd1_talk_input import candidates, SEL_DIR, SFX
from gd1_common import GD1_DIR as G   # $GROUND_WORK_ROOT/cfht_sextractor/gd1
G = Path(G); O = G / 'full'; S_ = SEL_DIR; OUT = G / 'analysis'
TR = json.load(open(O / 'gd1_track_full.json')); PHI2 = np.array(TR['phi2_poly'])
MBE = np.array([16, 18, 19, 20, 20.5, 21, 21.5, 22, 23, 24.5]); CELL = 0.05; ON, OFF, SKY = 0.25, (0.75, 3.0), 3.0
B1, B2 = 0.5, 0.1
R = pd.read_parquet(S_ / 'pm_rows.parquet', columns=['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'rr', 'sky', 'pm_tboxe', 'p_tol1u_all'])
CS = pd.read_csv(S_ / 'control_cells.csv')
R['mb'] = np.clip(np.digitize(R.rr.values, MBE) - 1, 0, len(MBE) - 2)
S = R[R.pm_tboxe & R.p_tol1u_all & R.sky].reset_index(drop=True)
# Gaia class from the same build (r1: the release; v3ps1: the strips): exact (ra, dec) match, every candidate must match once
C = candidates(); NC = len(C)
C['gaia_pm'] = (C.gaia_id >= 0) & C.gaia_astrometric_params_solved.isin([31, 95])
S = S.merge(C[['ra', 'dec', 'gaia_pm']], on=['ra', 'dec'], how='left', validate='one_to_one')
assert len(S) == NC and S.gaia_pm.notna().all(), (len(S), int(S.gaia_pm.isna().sum()))
S['gaia_pm'] = S.gaia_pm.astype(bool)

def cell_geo(c1, c2):
    p1 = (c1 + 0.5) * CELL; p2 = (c2 + 0.5) * CELL; d2 = p2 - np.polyval(PHI2, p1)
    off = (np.abs(d2) > OFF[0]) & (np.abs(d2) < OFF[1]) & ~((p1 >= -36) & (p1 <= -24) & (d2 >= 0.4) & (d2 <= 2.0))
    return p1, d2, (np.floor(p1 / 5) * 5).astype(int), off
for D in (S, CS):
    D['p1c'], D['d2c'], D['b5c'], D['offc'] = cell_geo(D.cell1.values, D.cell2.values)
CS = CS[np.abs(CS.d2c) < SKY]
co = CS[CS.offc].groupby(['b5c', 'mb']).n.sum().rename('n_ctl')

CLS = dict(gaia_pm=(S.gaia_pm, (16, 21), 'With Gaia DR3 proper motions'), new=(~S.gaia_pm, (16, 24.5), 'No Gaia proper motion (new)'))
maps, rows = {}, []
i0 = int(np.floor(S.p1c.min() / B1)); i1 = int(np.floor(S.p1c.max() / B1)); j0, j1 = int(np.floor(-SKY / B2)), int(np.ceil(SKY / B2)) - 1
for name, (sel, (lo, hi), _) in CLS.items():
    mbs = [k for k in range(len(MBE) - 1) if MBE[k] >= lo and MBE[k + 1] <= hi]
    s = S[sel & S.mb.isin(mbs)]
    so = s[s.offc].groupby(['b5c', 'mb']).size().rename('n_sel')
    RH = pd.concat([so, co], axis=1).fillna(0); RH = RH[RH.n_ctl >= 10]
    RH['rho'] = (RH.n_sel + 0.5) / RH.n_ctl; RH['vrho'] = (RH.n_sel + 0.5) / RH.n_ctl ** 2 + RH.rho ** 2 / RH.n_ctl
    c = CS[CS.mb.isin(mbs)].merge(RH[['rho', 'vrho']], left_on=['b5c', 'mb'], right_index=True, how='left')
    c['B'] = c.n * c.rho; c['vB'] = c.n ** 2 * c.vrho; c['nanr'] = c.rho.isna() * c.n
    # integrated on-stream excess (cell level; cells whose background is defined for all their control stars)
    cc_on = c[np.abs(c.d2c) < ON].groupby(['cell1', 'cell2']).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan=('nanr', 'sum'))
    cc_on = cc_on[cc_on.nan == 0]
    s_on = s[np.abs(s.d2c) < ON].groupby(['cell1', 'cell2']).size()
    s_on_def = s_on[s_on.index.isin(cc_on.index)]
    n_on, b_on, vb_on = int(s_on_def.sum()), float(cc_on.B.sum()), float(cc_on.vB.sum())
    rows.append(dict(cls=name, r0_range=f'{lo}-{hi}', n_selected=len(s), n_on=n_on, n_on_undefined_bg=int(s_on.sum() - n_on),
                     background_on=b_on, excess_on=n_on - b_on, excess_err=np.sqrt(n_on + vb_on), purity_on=(n_on - b_on) / max(n_on, 1)))
    # binned map, smoothing, depth normalisation: as gd1_final_maps.py
    i = np.floor(s.p1c / B1).astype(int); j = np.floor(s.d2c / B2).astype(int); N = s.groupby([i.values, j.values]).size()
    ci = np.floor(c.p1c / B1).astype(int); cj = np.floor(c.d2c / B2).astype(int)
    Bg = c.groupby([ci.values, cj.values]).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan_ctl=('nanr', 'sum'), ctl=('n', 'sum'))
    T = pd.concat([N.rename('N'), Bg], axis=1).fillna({'N': 0}); T.index.names = ['i', 'j']; T = T.reset_index()
    T['ok'] = T.ctl.notna() & (T.nan_ctl <= 0.1 * T.ctl)
    ex = np.full((j1 - j0 + 1, i1 - i0 + 1), np.nan); bb = np.full_like(ex, np.nan); cc = np.zeros_like(ex)
    ok = T.ok & T.j.between(j0, j1) & T.i.between(i0, i1)
    cc[T.j[ok] - j0, T.i[ok] - i0] = T.ctl[ok]; ex[T.j[ok] - j0, T.i[ok] - i0] = (T.N - T.B)[ok]
    bb[T.j[ok] - j0, T.i[ok] - i0] = (np.maximum(T.B, T.N) + T.vB)[ok]
    msk = np.isfinite(ex); sm = gaussian_filter(np.where(msk, ex, 0), 1.0, mode='constant')
    sv = gaussian_filter(np.where(msk, bb, 0), 1.0 / np.sqrt(2), mode='constant') / (4 * np.pi)
    w = gaussian_filter(msk.astype(float), 1.0, mode='constant'); Zs = np.where((w > 0.5) & (sv > 0), sm / np.sqrt(np.clip(sv, 1e-12, None)), np.nan)
    scc = gaussian_filter(cc, 1.0, mode='constant'); dens = np.where((w > 0.5) & (scc >= 5), 1e3 * sm / np.clip(scc, 1e-9, None), np.nan)
    maps[name] = (dens, Zs)
E = pd.DataFrame(rows); E.to_csv(OUT / f'gd1_maps_gaia_vs_new_excess{SFX}.csv', index=False); print(E.round(3).to_string(index=False))
ext = (i0 * B1, (i1 + 1) * B1, j0 * B2, (j1 + 1) * B2)

for dark in (False, True):
    fg, bg = ('w', 'k') if dark else ('k', 'w')
    with plt.rc_context({'axes.facecolor': bg, 'figure.facecolor': bg, 'savefig.facecolor': bg, 'text.color': fg,
                         'axes.labelcolor': fg, 'xtick.color': fg, 'ytick.color': fg, 'axes.edgecolor': fg, 'font.size': 13}):
        fig, ax = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True, layout='constrained')
        for a, (name, (sel, _, lab)) in zip(ax, CLS.items()):
            dens, Zs = maps[name]; e = E.set_index('cls').loc[name]
            vm = np.nanpercentile(np.abs(dens), 99)
            im = a.imshow(dens, origin='lower', aspect='auto', extent=ext, cmap='RdBu_r', vmin=-vm, vmax=vm)
            a.contour(np.nan_to_num(Zs, nan=0), levels=[3, 5], colors=[fg, fg], linewidths=[0.6, 1.2], extent=ext, origin='lower')
            fig.colorbar(im, ax=a, pad=0.01, label='excess per 1000\ncontrol stars')
            a.set_title(f'{lab}: on-stream excess {e.excess_on:,.0f} $\\pm$ {e.excess_err:.0f} stars over background', loc='left', fontsize=13)
            a.set_ylabel('$\\Delta\\varphi_2$ (deg)'); a.set_ylim(-SKY, SKY)
            for y in (ON, -ON): a.axhline(y, c=fg, lw=0.4, ls=':', alpha=0.6)
        ax[1].set_xlabel('$\\varphi_1$ (deg)'); ax[1].set_xlim(-65, 3)
        fig.savefig(OUT / f'fig_gd1_talk_maps_gaia_vs_new{SFX}{"_dark" if dark else ""}.png', dpi=150); plt.close(fig)
print('saved', OUT / f'fig_gd1_talk_maps_gaia_vs_new{SFX}.png')
