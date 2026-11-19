"""GD-1 production selection (user 10-27 after §6ag): member catalogue and faint-feature maps from gd1_full_splithalf.py run
with GD1_CONFIG=final (colours without CFHT g-r / r-i and LS z-W1; PM arm tboxe; tol1u: <= 1 colour may fail, all must pass with < 3; all-star loci).
Background model per sky bin (depth-corrected): B = sum_mb C(bin, mb) * rho(b5, mb), C = control-sample counts (point sources,
sigma_mu < 2.5, |dmu| > 5 mas/yr from the track), rho = (selected + 1/2) / control (Jeffreys) in the off-stream region (0.75 < |dphi2| < 3,
spur box excluded) of the same 5-deg phi1 bin and r_0 bin.  Cells are assigned to regions by their centre.  Var(B) includes the
Poisson error of rho (selected and control off-stream counts).
Outputs (select_final[_smoke]/): members.csv (on-stream, |dphi2| < 0.25), candidates_sky.parquet (every |dphi2| < 3 star passing),
map_bins.csv, fig_final_map.png, fig_final_profiles.png, fig_final_cmd.png."""
import os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter
BSFX = {'v2': '_v2', 'v2g': '_v2g', 'v2p': '_v2p', 'v3': '_v3', 'v3ps1': '_v3ps1', 'v4': '_v4', 'v4ps1': '_v4ps1'}.get(os.environ.get('GD1_BUILD', 'v1'), '')     # 10-27: v2 build -> select_final_v2/
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; S_ = O / ('select_final' + BSFX + {'1': '_ps1p', '2': '_ps1p2'}.get(os.environ.get('GD1_PS1_PHOT', '0'), '') + ('_smoke' if os.environ.get('GD1_SMOKE') else ''))
TR = json.load(open(O / 'gd1_track_full.json')); PHI2 = np.array(TR['phi2_poly'])
MBE = np.array([16, 18, 19, 20, 20.5, 21, 21.5, 22, 23, 24.5]); CELL = 0.05; ON, OFF, SKY = 0.25, (0.75, 3.0), 3.0
B1, B2 = 0.5, 0.1     # map bins in phi1, dphi2 (deg)
R = pd.read_parquet(S_ / 'pm_rows.parquet'); CS = pd.read_csv(S_ / 'control_cells.csv')
R['sel'] = R.pm_tboxe & R.p_tol1u_all; R['sel_held'] = R.pm_tboxe & R.p_tol1u_held
R['mb'] = np.clip(np.digitize(R.rr.values, MBE) - 1, 0, len(MBE) - 2)
cols = ['ra', 'dec', 'phi1', 'phi2', 'd2', 'rr', 'Mr', 'dmu1', 'dmu2', 'sig', 'pm_tbox', 'pm_tboxe', 'p_all_all', 'p_tol1u_all', 'p_tol1u_held',
        'ls_gr', 'ls_rz', 'ls_ri', 'ls_iz', 'sd_ug', 'sd_gr', 'sd_ri', 'ga_bprp']
S = R[R.sel & R.sky].reset_index(drop=True); S[cols + ['on', 'off']].to_parquet(S_ / 'candidates_sky.parquet', index=False)
M = S[S.on]; M[cols].to_csv(S_ / 'members.csv', index=False)
print(f'selected (tboxe + tol1u, all-star loci): {len(S)} in |dphi2| < {SKY}; on-stream {len(M)} (r_0 >= 21: {int((M.rr >= 21).sum())}); '
      f'held-out loci also pass: {int(M.sel_held.sum())}', flush=True)

def cell_geo(c1, c2):
    p1 = (c1 + 0.5) * CELL; p2 = (c2 + 0.5) * CELL; d2 = p2 - np.polyval(PHI2, p1)
    off = (np.abs(d2) > OFF[0]) & (np.abs(d2) < OFF[1]) & ~((p1 >= -36) & (p1 <= -24) & (d2 >= 0.4) & (d2 <= 2.0))
    return p1, d2, (np.floor(p1 / 5) * 5).astype(int), off
for D in (S, CS):
    D['p1c'], D['d2c'], D['b5c'], D['offc'] = cell_geo(D.cell1.values, D.cell2.values)
CS = CS[np.abs(CS.d2c) < SKY]
# rho(b5, mb) from the off-stream region
so = S[S.offc].groupby(['b5c', 'mb']).size().rename('n_sel'); co = CS[CS.offc].groupby(['b5c', 'mb']).n.sum().rename('n_ctl')
RH = pd.concat([so, co], axis=1).fillna(0); RH = RH[RH.n_ctl >= 10]
# Jeffreys estimate: an off-stream bin with no selected star does not mean rho = 0 (that gave B = 0 and infinite significance)
RH['rho'] = (RH.n_sel + 0.5) / RH.n_ctl; RH['vrho'] = (RH.n_sel + 0.5) / RH.n_ctl ** 2 + RH.rho ** 2 / RH.n_ctl
RH.to_csv(S_ / 'map_rho.csv')
# binned maps
def bins(D, w=None):
    i = np.floor(D.p1c / B1).astype(int); j = np.floor(D.d2c / B2).astype(int); return i, j
mag = dict(bright=(16, 21), faint=(21, 24.5), all=(16, 24.5))
rows = []
for name, (lo, hi) in mag.items():
    mbs = [k for k in range(len(MBE) - 1) if MBE[k] >= lo and MBE[k + 1] <= hi]
    s = S[S.mb.isin(mbs)]; c = CS[CS.mb.isin(mbs)].merge(RH[['rho', 'vrho']], left_on=['b5c', 'mb'], right_index=True, how='left')
    i, j = bins(s); N = s.groupby([i.values, j.values]).size()
    ci, cj = bins(c); c['B'] = c.n * c.rho; c['vB'] = c.n ** 2 * c.vrho; c['nanr'] = c.rho.isna() * c.n
    Bg = c.groupby([ci.values, cj.values]).agg(B=('B', 'sum'), vB=('vB', 'sum'), nan_ctl=('nanr', 'sum'), ctl=('n', 'sum'))
    T = pd.concat([N.rename('N'), Bg], axis=1).fillna({'N': 0}); T.index.names = ['i', 'j']; T = T.reset_index(); T['mag'] = name
    rows.append(T)
MB = pd.concat(rows, ignore_index=True); MB['phi1'] = (MB.i + 0.5) * B1; MB['d2'] = (MB.j + 0.5) * B2
MB['ok'] = MB.ctl.notna() & (MB.nan_ctl <= 0.1 * MB.ctl)     # background model defined for >= 90 % of the control stars
MB['Z'] = np.where(MB.ok, (MB.N - MB.B) / np.sqrt(MB.B + MB.vB).clip(1e-9), np.nan); MB.to_csv(S_ / 'map_bins.csv', index=False)

# ---------- figure 1: maps
i0, i1 = int(MB.i.min()), int(MB.i.max()); j0, j1 = int(np.floor(-SKY / B2)), int(np.ceil(SKY / B2)) - 1
fig, ax = plt.subplots(4, 1, figsize=(15, 12.5), sharex=True, layout='constrained')
a = ax[0]; sc_ = a.scatter(S.phi1, S.d2, c=S.rr, s=np.where(S.rr >= 21, 1.5, 3), cmap='viridis_r', vmin=16, vmax=24.5)
fig.colorbar(sc_, ax=a, pad=0.01, label='r$_0$'); a.set_title(f'selected stars (tboxe + tol1u): {len(S)}', fontsize=9)
for a_, name in zip(ax[1:], ('bright', 'faint', 'all')):
    T = MB[MB.mag == name]; ex = np.full((j1 - j0 + 1, i1 - i0 + 1), np.nan); bb = np.full_like(ex, np.nan); cc = np.zeros_like(ex)
    ok = T.ok & T.j.between(j0, j1); cc[T.j[ok] - j0, T.i[ok] - i0] = T.ctl[ok]
    ex[T.j[ok] - j0, T.i[ok] - i0] = (T.N - T.B)[ok]; bb[T.j[ok] - j0, T.i[ok] - i0] = (np.maximum(T.B, T.N) + T.vB)[ok]   # max(B, N): conservative where B << 1
    # smoothed excess sum_k w_k (N - B)_k and its null variance sum_k w_k^2 (B + vB)_k (squared Gaussian = Gaussian of sigma/sqrt2 / (4 pi sigma^2));
    # empty / undefined bins enter with weight 0 in both, and are masked where less than half the kernel weight is defined
    msk = np.isfinite(ex); sm = gaussian_filter(np.where(msk, ex, 0), 1.0, mode='constant')
    sv = gaussian_filter(np.where(msk, bb, 0), 1.0 / np.sqrt(2), mode='constant') / (4 * np.pi)
    w = gaussian_filter(msk.astype(float), 1.0, mode='constant'); Zs = np.where((w > 0.5) & (sv > 0), sm / np.sqrt(np.clip(sv, 1e-12, None)), np.nan)
    # depth-normalised excess: smoothed (N - B) per 1000 smoothed control stars (the control sample traces the PM depth, so a stream of
    # uniform density has a uniform value where its luminosity function and completeness follow the field's)
    sc = gaussian_filter(cc, 1.0, mode='constant'); dens = np.where((w > 0.5) & (sc >= 5), 1e3 * sm / np.clip(sc, 1e-9, None), np.nan)
    vm = np.nanpercentile(np.abs(dens), 99) if np.isfinite(dens).any() else 1
    ext = (i0 * B1, (i1 + 1) * B1, j0 * B2, (j1 + 1) * B2)
    im = a_.imshow(dens, origin='lower', aspect='auto', extent=ext, cmap='RdBu_r', vmin=-vm, vmax=vm)
    a_.contour(np.nan_to_num(Zs, nan=0), levels=[3, 5], colors=['k', 'k'], linewidths=[0.5, 1.0], extent=ext, origin='lower')
    fig.colorbar(im, ax=a_, pad=0.01, label='excess per 1000 control')
    a_.set_title(f'{name} ({"r$_0$ < 21" if name == "bright" else "r$_0$ >= 21" if name == "faint" else "16 < r$_0$ < 24.5"}): excess (N - B) per 1000 control stars, Gaussian smoothing sigma = {B1:.1f} x {B2:.1f} deg; '
                 f'B = control counts x off-stream rho; contours 3, 5 sigma (variance max(B, N) + var B)', fontsize=9)
for a_ in ax:
    a_.set_ylabel('$\\Delta\\varphi_2$ (deg)'); a_.set_ylim(-SKY, SKY); a_.axhline(ON, c='k', lw=0.3, ls=':'); a_.axhline(-ON, c='k', lw=0.3, ls=':')
ax[-1].set_xlabel('$\\varphi_1$ (deg)'); fig.suptitle('GD-1 production selection: stars, and excess normalised by the control-sample (PM depth) density', fontsize=11)
fig.savefig(S_ / 'fig_final_map.png', dpi=130); plt.close(fig)

# ---------- figure 2: profiles (phi1 along the on-stream band; dphi2 across, stacked)
fig = plt.figure(figsize=(16, 8)); gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1]); ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1])]; ax.append(fig.add_subplot(gs[1, 0], sharex=ax[0]))
PR = []
for name, c, dx in (('bright', 'C0', -0.12), ('faint', 'C3', 0.12)):
    T = MB[(MB.mag == name) & MB.ok]
    # map bins with centre |dphi2| < 0.25: the band is |dphi2| < 0.2 (0.1-deg bins)
    on = T[np.abs(T.d2) < ON].groupby('phi1').agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum'), ctl=('ctl', 'sum')).reset_index()
    ax[0].errorbar(on.phi1 + dx, on.N - on.B, yerr=np.sqrt(on.N + 0.75 + on.vB), fmt='o', ms=3, c=c, label=f'{name}: total {(on.N - on.B).sum():.0f} +- {np.sqrt((on.N + on.vB).sum()):.0f}')
    o2 = on.assign(b=np.floor(on.phi1 / 2) * 2 + 1).groupby('b').sum(numeric_only=True).reset_index(); o2 = o2[o2.ctl >= 50]
    o2['x'] = 1e3 * (o2.N - o2.B) / o2.ctl; o2['sx'] = 1e3 * np.sqrt(o2.N + 0.75 + o2.vB) / o2.ctl; PR.append(o2[['b', 'N', 'B', 'vB', 'ctl', 'x', 'sx']].assign(mag=name))
    ax[2].errorbar(o2.b + dx, o2.x, yerr=o2.sx, fmt='o', ms=4, c=c, label=name)
    ac = T.groupby('d2').agg(N=('N', 'sum'), B=('B', 'sum'), vB=('vB', 'sum')).reset_index()
    ax[1].errorbar(ac.d2, ac.N - ac.B, yerr=np.sqrt(ac.N + 0.75 + ac.vB), fmt='o-', ms=3, lw=0.7, c=c, label=name)
pd.concat(PR).to_csv(S_ / 'profile_phi1_norm.csv', index=False)
ax[0].axhline(0, c='k', lw=0.5); ax[0].set_ylabel(f'excess per {B1} deg (|$\\Delta\\varphi_2$| < 0.2)'); ax[0].legend(fontsize=8)
ax[2].axhline(0, c='k', lw=0.5); ax[2].set_xlabel('$\\varphi_1$ (deg)'); ax[2].set_ylabel('excess per 1000 control stars (2-deg bins)'); ax[2].legend(fontsize=8)
ax[1].axhline(0, c='k', lw=0.5); ax[1].set_xlabel('$\\Delta\\varphi_2$ (deg)'); ax[1].set_ylabel(f'excess per {B2} deg, all $\\varphi_1$'); ax[1].legend(fontsize=8)
for x in (-ON, ON): ax[1].axvline(x, c='k', lw=0.3, ls=':')
fig.suptitle('Map-bin excess, band |dphi2| < 0.2 (bottom: per 1000 control stars = per unit PM depth; error sqrt(N + 0.75 + var B), Gehrels-like at low N; neighbouring bins share rho, so errors are correlated)', fontsize=10)
fig.tight_layout(); fig.savefig(S_ / 'fig_final_profiles.png', dpi=130); plt.close(fig)

# ---------- figure 3: CMD of on-stream members and background-subtracted Hess diagram (LS g-r)
CK = pd.read_csv(S_ / 'background_k.csv').set_index(['b5', 'mb'])
on_ = R[R.sel & R.on]; off_ = R[R.sel & R.off].copy(); kk = CK.k.reindex(pd.MultiIndex.from_arrays([off_.b5, off_.mb])).values
off_['w'] = np.where(np.isfinite(kk), kk, 0.0)
xb = np.arange(-0.2, 1.25, 0.05); yb = np.arange(16, 24.51, 0.25)
fig, ax = plt.subplots(1, 3, figsize=(16, 6.5))
for a, D, lab in ((ax[0], on_, 'on-stream selected'), (ax[1], off_, 'off-stream selected (k-weighted size)')):
    s = 3 if D is on_ else 3 * D.w.clip(0, 1); a.scatter(D.ls_gr, D.rr, s=s, c=np.where(D.rr >= 21, 'C3', 'k'))
    a.set_title(f'{lab}: {len(D)} (with LS g-r: {int(np.isfinite(D.ls_gr).sum())})', fontsize=9)
Hn = np.histogram2d(on_.ls_gr, on_.rr, [xb, yb])[0]; Hb = np.histogram2d(off_.ls_gr, off_.rr, [xb, yb], weights=off_.w)[0]
im = ax[2].imshow((Hn - Hb).T, origin='lower', aspect='auto', extent=(xb[0], xb[-1], yb[0], yb[-1]), cmap='RdBu_r', vmin=-6, vmax=6)
fig.colorbar(im, ax=ax[2], label='on - k x off per bin'); ax[2].set_title('background-subtracted Hess (control-sample k)', fontsize=9)
for a in ax: a.set_xlim(-0.2, 1.2); a.set_ylim(24.5, 16); a.set_xlabel('(g - r)$_0$ LS DR10'); a.set_ylabel('r$_0$ (CFHT)')
fig.suptitle('GD-1 production selection (tboxe + tol1u; red = r$_0$ >= 21)', fontsize=10)
fig.tight_layout(); fig.savefig(S_ / 'fig_final_cmd.png', dpi=130); plt.close(fig)
print('done', flush=True)
