"""
Figures for the survey-design study (bp3m.pipeline.survey_design).

    python -m bp3m.pipeline.survey_design plot --run sd_1113

  survey_strategy   vs number of epochs, per pointing strategy (same stars, same detector precision)
  survey_telescopes telescope-like presets (HST / Euclid / Roman / LSST-like)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from bp3m.pipeline.synthetic_pop_plots import _style, _save, _logticks, INK, INK2  # noqa: E402
from bp3m.pipeline.survey_design import STRATEGIES  # noqa: E402

# ordinal: rigidly aligned area grows left -> right (light -> dark blue), plus distinct markers
S_ORDER = ['fixed', 'rolled', 'mosaic', 'wide30', 'wide120']
S_COL = dict(zip(S_ORDER, ['#9cc3f2', '#5598e7', '#2a78d6', '#1b5fb5', '#0e3a73']))
S_MK = dict(zip(S_ORDER, ['o', 's', 'D', '^', 'v']))
GAIA_C = '#eb6834'


def fig_strategy(df: pd.DataFrame, fdir: Path):
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 8.8))
    panels = [
        ('pm', '(a) per-star PM error (members, median)', 'σ_μ  [µas/yr]'),
        ('bulk', '(b) bulk motion: optimal (solid) vs claimed by\n     an independent-star catalogue (dotted)', 'σ(μ_pop)  [µas/yr]'),
        ('bulk_infl', '(c) bulk motion: true / claimed error,\n     independent-star catalogue', 'error underestimate  [×]'),
        ('omega_infl', '(d) rotation ω: true / claimed error', 'error underestimate  [×]'),
        ('inout_infl', '(e) outer − inner Δμ: true / claimed error', 'error underestimate  [×]'),
        ('disp', '(f) dispersion bias / statistical error\n     (solid: alignment ignored, dashed: per-star marginal)', 'bias(σ²) / sd(σ²)'),
    ]
    for a, (key, title, ylab) in zip(ax.flat, panels):
        for s in S_ORDER:
            d = df[df['group'] == s].sort_values('n_epochs')
            if d.empty:
                continue
            c, mk = S_COL[s], S_MK[s]
            kw = dict(color=c, marker=mk, ms=5.5, mec='#fcfcfb', lw=1.8)
            x = d['n_epochs']
            if key == 'pm':
                a.plot(x, 1e3 * d['pm_err_marg_med'], label=STRATEGIES[s][0], **kw)
            elif key == 'bulk':
                a.plot(x, 1e3 * d['bulk_gls'], **kw)
                a.plot(x, 1e3 * d['bulk_marg_claim'], color=c, ls=':', lw=1.5)
            elif key == 'disp':
                a.plot(x, d['disp_z_cond'], **kw)
                a.plot(x, d['disp_z_marg'], color=c, ls='--', lw=1.4, marker=mk, ms=4, mec='#fcfcfb')
            else:
                a.plot(x, d[key.replace('_infl', '_infl_marg')], **kw)
        if key == 'pm':
            g = df['pm_err_gaia_med'].median()
            a.axhline(1e3 * g, color=GAIA_C, lw=1.4, ls='--')
            a.text(2.1, 1e3 * g * 1.06, 'Gaia DR3 (members with Gaia)', color=GAIA_C, fontsize=8)
        if key == 'bulk':
            g = df['gaia_bulk_sigma'].median()
            a.axhline(1e3 * g, color=GAIA_C, lw=1.4, ls='--')
            a.text(2.1, 1e3 * g * 1.05, 'Gaia alone', color=GAIA_C, fontsize=8)
        if key.endswith('_infl'):
            a.axhline(1.0, color=INK2, lw=1, ls=':')
            a.set_yscale('log')
            _logticks(a, [0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 3, 5, 7, 10])
        elif key == 'disp':
            a.axhline(0.0, color=INK2, lw=1, ls=':')
            for z in (-2, 2):
                a.axhline(z, color=INK2, lw=0.8, ls=(0, (2, 3)))
        else:
            a.set_yscale('log')
            _logticks(a, [2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700])
        a.set_xscale('log')
        _logticks(a, [2, 3, 5, 10, 20, 50, 100, 200], 'x')
        a.set_title(title, fontsize=9.5, loc='left')
        a.set_ylabel(ylab)
    for a in ax[1]:
        a.set_xlabel('number of epochs (2024–2034, one exposure each)')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.075, 'Exact linear-Gaussian calculation. Same members (central 3′×3′) and same per-detection '
             'errors (1.5–6 mas) in every design; only the pointing pattern, field of view and number of epochs change.',
             fontsize=8, color=INK2)
    _save(fig, fdir, 'survey_strategy')


def fig_telescopes(df: pd.DataFrame, fdir: Path):
    d = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 0.55 * len(d) + 2.2), sharey=True,
                           gridspec_kw=dict(width_ratios=[1, 1.2, 1.2, 1.1]))
    ax[0].plot(1e3 * d['pm_err_marg_med'], y, 'o', color='#2a78d6', ms=7, mec='#fcfcfb', label='telescope(s) + Gaia')
    ax[0].plot(1e3 * d['pm_err_gaia_med'], y, 's', color=GAIA_C, ms=6, mec='#fcfcfb', label='Gaia alone')
    ax[0].set_xscale('log'); ax[0].set_title('per-star PM error  [µas/yr]', fontsize=9.5, loc='left')
    _logticks(ax[0], [20, 50, 100, 200, 500, 1000], 'x')
    ax[1].plot(1e3 * d['bulk_gls'], y, 'o', color='#2a78d6', ms=7, mec='#fcfcfb', label='optimal (full covariance)')
    ax[1].plot(1e3 * d['bulk_marg_claim'], y, 'D', color='#eda100', ms=6, mec='#fcfcfb',
               label='claimed by independent-star catalogue')
    ax[1].plot(1e3 * d['gaia_bulk_sigma'], y, 's', color=GAIA_C, ms=6, mec='#fcfcfb', label='Gaia alone')
    ax[1].set_xscale('log'); ax[1].set_title('bulk motion σ  [µas/yr]', fontsize=9.5, loc='left')
    _logticks(ax[1], [5, 7, 10, 15, 20, 30, 50, 100], 'x')
    for k, (col, lab, mk) in enumerate((('bulk', 'bulk μ_pop', 'o'), ('omega', 'rotation ω', 's'),
                                        ('inout', 'outer − inner', 'D'))):
        ax[2].plot(d[f'{col}_infl_marg'], y + 0.18 * (k - 1), mk, color=['#2a78d6', '#1baf7a', '#e87ba4'][k], ms=6.5,
                   mec='#fcfcfb', label=lab)
    ax[2].axvline(1.0, color=INK2, lw=1, ls=':')
    ax[2].set_xscale('log'); ax[2].set_title('independent-star catalogue:\ntrue / claimed error  [×]', fontsize=9.5,
                                             loc='left')
    _logticks(ax[2], [0.8, 1, 1.5, 2, 3, 5, 7, 10], 'x')
    ax[3].plot(d['disp_z_cond'], y + 0.1, 'o', color='#6250d6', ms=6.5, mec='#fcfcfb', label='alignment ignored')
    ax[3].plot(d['disp_z_marg'], y - 0.1, 'v', color='#eda100', ms=6.5, mec='#fcfcfb', label='per-star marginal')
    ax[3].axvline(0, color=INK2, lw=1, ls=':')
    ax[3].set_title('dispersion bias / statistical error', fontsize=9.5, loc='left')
    ax[0].set_yticks(y, d['label'])
    for a in ax:
        a.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.06), frameon=False)
        a.grid(axis='y', visible=False)
    _save(fig, fdir, 'survey_telescopes')


def main(run: str, out_root: Path):
    _style()
    rd = Path(out_root) / run
    fdir = rd / 'figures'
    if (rd / 'strategy.csv').exists():
        fig_strategy(pd.read_csv(rd / 'strategy.csv'), fdir)
    if (rd / 'telescope.csv').exists():
        fig_telescopes(pd.read_csv(rd / 'telescope.csv'), fdir)
