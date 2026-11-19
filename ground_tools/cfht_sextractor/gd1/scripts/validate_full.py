"""PM validation of the full-area catalogue (full/strips/*.parquet) against Gaia DR3 on the HELD-OUT Gaia stars (the 30 %
never used in any frame's map; calib_frame.fit_half), 5p/6p, RUWE < 1.4, excess-noise sig < 2.  Fit-half stars are shown
for comparison only (their CFHT PMs are pulled toward Gaia by the maps).
Per (r bin, baseline class): n, median offset, robust rms of mu_CFHT - mu_Gaia, median quoted sigma, robust pull sd per
axis.  The pull sd per bin (held-out) is the error scale used by the selection (full/pm_scale.csv), interpolated in r and
taken per baseline class.  Figure full/fig_full_pm_validation.png.
GD1_BUILD=v2 / v2g (10-27): validates full/strips_v2 / strips_v2g (suffix _v2 / _v2g, PM-source classes as below).
GD1_SDSS_EPOCH=1 (10-27): validates the full/strips_sdss build instead (SDSS DR17 epochs in the PM fit) and adds a PM-source
class: 'cfht' (no SDSS detection in the fit), 'cfht+sdss' (SDSS + CFHT spanning >= 0.5 yr), 'sdss+1season' (SDSS + at most
one CFHT season).  Outputs carry the suffix _sdss; pm_scale_sdss.csv is per (src, span class, r bin)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import os
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'
BUILD = os.environ.get('GD1_BUILD', 'v1')                      # v2 (10-27): build_full_v2 strips (SDSS epochs always on; v2g = + g astrometry)
SD = os.environ.get('GD1_SDSS_EPOCH', '0') == '1' or BUILD in ('v2', 'v2g', 'v2p', 'v3', 'v3ps1', 'v4', 'v4ps1')
SDIR, SFX = {'v2': ('strips_v2', '_v2'), 'v2g': ('strips_v2g', '_v2g'), 'v2p': ('strips_v2p', '_v2p'), 'v3': ('strips_v3', '_v3'), 'v3ps1': ('strips_v3ps1', '_v3ps1'), 'v4': ('strips_v4', '_v4'), 'v4ps1': ('strips_v4ps1', '_v4ps1')}.get(BUILD, ('strips_sdss', '_sdss') if SD else ('strips', ''))   # 11-02 v3: per-detection error model
import glob   # strips read column-wise and pre-filtered to Gaia-matched sources with a PM (the full catalogue is ~25 M rows)
VC = ['r_new', 'r_old', 'i_new', 'i_old', 'gaia_id', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'span', 'n_clipped', 'gaia_fit_half', 'gaia_pmra', 'gaia_pmdec',
      'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'gaia_astrometric_params_solved', 'gaia_ruwe', 'gaia_astrometric_excess_noise_sig',
      'n_det_sdss', 'span_cfht']
def rd(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); d = pd.read_parquet(f, columns=[c for c in VC if c in have])
    for c in VC:
        if c not in d: d[c] = np.nan
    return d[(d.gaia_id > 0) & np.isfinite(d.pmra)]
M = pd.concat([rd(f) for f in sorted(glob.glob(str(O / f'{SDIR}/strip_*.parquet')))], ignore_index=True)
M['src'] = np.where(M.n_det_sdss.fillna(0) == 0, 'cfht', np.where(M.span_cfht.fillna(0) >= 0.5, 'cfht+sdss', 'sdss+1season'))
M['rmag'] = M.r_new.fillna(M.r_old).fillna(M.i_new).fillna(M.i_old)
SPANS = [(0.5, 3), (3, 6), (6, 10), (10, 25)]; RB = np.arange(15, 23.01, 1.0)
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) > 4 else np.nan
g = M[(M.gaia_id > 0) & np.isfinite(M.pmra) & (M.gaia_astrometric_params_solved >= 31) & (M.gaia_ruwe < 1.4)
      & (M.gaia_astrometric_excess_noise_sig < 2) & (M.n_clipped == 0)].copy()
cg = g.gaia_pmra_pmdec_corr * g.gaia_pmra_error * g.gaia_pmdec_error
g['da'], g['dd'] = g.pmra - g.gaia_pmra, g.pmdec - g.gaia_pmdec
g['za'] = g.da / np.sqrt(g.pm_cxx + g.gaia_pmra_error ** 2); g['zd'] = g.dd / np.sqrt(g.pm_cyy + g.gaia_pmdec_error ** 2)
g['sig'] = np.sqrt((g.pm_cxx + g.pm_cyy) / 2)
rows = []
for half, sel in (('val', ~g.gaia_fit_half), ('fit', g.gaia_fit_half)):
  for src in sorted(g.src.unique()):
    for s0, s1 in SPANS:
        for r0 in RB[:-1]:
            s = g[sel & (g.src == src) & g.span.between(s0, s1, inclusive='left') & g.rmag.between(r0, r0 + 1, inclusive='left')]
            if len(s) < 10: continue
            rows.append(dict(half=half, src=src, span_lo=s0, span_hi=s1, r_lo=r0, n=len(s), med_da=np.median(s.da), med_dd=np.median(s.dd),
                             rms_da=rs(s.da), rms_dd=rs(s.dd), sig_cfht=np.median(s.sig), sig_gaia=np.median(np.sqrt((s.gaia_pmra_error ** 2 + s.gaia_pmdec_error ** 2) / 2)),
                             pull_sd_a=rs(s.za), pull_sd_d=rs(s.zd), pull_med_a=np.median(s.za), pull_med_d=np.median(s.zd)))
V = pd.DataFrame(rows); V.to_csv(O / f'pm_validation_full{SFX}.csv', index=False)
pd.set_option('display.width', 200); print(V[V.half == 'val'].round(3).to_string(index=False))
# error scale: held-out pull sd per (span class, r bin), mean of the two axes; bins with n < 30 -> span-class median
S = V[V.half == 'val'].assign(scale=lambda d: (d.pull_sd_a + d.pull_sd_d) / 2)
S['scale'] = np.where(S.n >= 30, S.scale, np.nan)
S['scale'] = S.scale.fillna(S.groupby(['src', 'span_lo']).scale.transform('median')).fillna(S.groupby('src').scale.transform('median')).fillna(np.nanmedian(S.scale))
S[(['src'] if SD else []) + ['span_lo', 'span_hi', 'r_lo', 'n', 'scale']].to_csv(O / f'pm_scale{SFX}.csv', index=False)
print('error scale (held-out pull sd) median per span class:', S.groupby((['src'] if SD else []) + ['span_lo']).scale.median().round(2).to_dict())
SRCS = sorted(V.src.unique()) if SD else ['cfht']
fig, AX = plt.subplots(len(SRCS), 3, figsize=(17, 5 * len(SRCS)), squeeze=False)
for ax, src in zip(AX, SRCS):
    pre = f'[{src}] ' if SD else ''; Vs = V[V.src == src]
    for k, (s0, s1) in enumerate(SPANS):
        v = Vs[(Vs.half == 'val') & (Vs.span_lo == s0)]
        if not len(v): continue
        x = v.r_lo + 0.5
        ax[0].plot(x, (v.rms_da + v.rms_dd) / 2, 'o-', color=f'C{k}', label=f'CFHT-Gaia rms, span {s0}-{s1} yr')
        ax[0].plot(x, v.sig_cfht, ':', color=f'C{k}')
        ax[1].plot(x, (v.pull_sd_a + v.pull_sd_d) / 2, 'o-', color=f'C{k}', label=f'{s0}-{s1} yr')
        ax[2].plot(x, v.med_da, 'o-', color=f'C{k}', label=f'RA {s0}-{s1}'); ax[2].plot(x, v.med_dd, 's--', color=f'C{k}', label=f'Dec {s0}-{s1}')
    vv = Vs[Vs.half == 'val'].groupby('r_lo').sig_gaia.median(); ax[0].plot(vv.index + 0.5, vv.values, 'k-', lw=2, label='Gaia DR3 sigma (median)')
    ax[0].set_yscale('log'); ax[0].set_xlabel('CFHT r'); ax[0].set_ylabel('mas/yr'); ax[0].legend(fontsize=7); ax[0].set_title(pre + 'held-out Gaia stars: robust rms of mu_CFHT - mu_Gaia (solid), quoted CFHT sigma (dotted)', fontsize=8)
    ax[1].axhline(1, c='k', lw=0.8); ax[1].set_xlabel('CFHT r'); ax[1].set_ylabel('robust pull sd'); ax[1].legend(fontsize=7); ax[1].set_title(pre + 'pull sd = error scale applied in the selection', fontsize=9)
    ax[2].axhline(0, c='k', lw=0.8); ax[2].set_xlabel('CFHT r'); ax[2].set_ylabel('median mu_CFHT - mu_Gaia (mas/yr)'); ax[2].legend(fontsize=6, ncol=2); ax[2].set_title(pre + 'median offsets', fontsize=9)
fig.tight_layout(); fig.savefig(O / f'fig_full_pm_validation{SFX}.png', dpi=130); print('written')
