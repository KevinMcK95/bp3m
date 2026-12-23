"""
Figures for the synthetic population-PM tests (bp3m.pipeline.synthetic_pop).

    python -m bp3m.pipeline.synthetic_pop_plots --field Leo_I --run pilot_1112

Writes PNG + PDF into <out_root>/<field>/<run>/figures/:
  sigma_by_scenario   quoted sigma (open) vs Monte-Carlo rms error (filled) per estimator and scenario
  pull_sd             pull standard deviation per estimator and scenario (1 = honest error bars)
  nonmember_sweep     sigma vs the non-member fraction of the Gaia stars (members_only = 0, fnmXX)
  degeneracy          joint mu_pop error vs the mean alignment drift rate, per realisation
  template            the error budget inherited from the real field (Gaia sigma_pm vs G, HST sigma vs mag, epochs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from bp3m.pipeline.synthetic_pop import DEFAULT_OUT_ROOT, ESTIMATORS, summarize_scenario, load_template  # noqa: E402

# fixed categorical order (validated reference palette), one slot per estimator, never cycled
COLORS = {'joint': '#2a78d6', 'gaia_pop': '#eb6834', 'gaia_wmean': '#1baf7a', 'naive_marg': '#eda100',
          'naive_gls': '#e87ba4', 'oracle': '#008300', 'naive_cond': '#6250d6'}
MARKERS = {'joint': 'o', 'gaia_pop': 's', 'gaia_wmean': 'D', 'naive_marg': 'v', 'naive_gls': '^',
           'oracle': 'P', 'naive_cond': 'X'}
LABELS = {'joint': 'joint pop fit (bp3m)', 'gaia_pop': 'Gaia only (same priors)', 'gaia_wmean': 'Gaia weighted mean',
          'naive_marg': 'two-step, per-star marginal σ', 'naive_gls': 'two-step, full covariance',
          'oracle': 'alignment known (oracle)', 'naive_cond': 'two-step, conditional σ'}
SCEN_ORDER = ['members_only', 'members_only_hst', 'fnm25', 'fnm50', 'fnm75', 'fnm90', 'leo_real', 'hst_members', 'd2_gaia', 'd2_warfield', 'd2_gaia_dr4', 'd2_warfield_dr4']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def _style():
    plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'font.size': 10, 'legend.frameon': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'lines.linewidth': 2.0})


def _save(fig, fdir: Path, name: str):
    fdir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(fdir / f'{name}.{ext}', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {fdir / name}.png/.pdf')


def _load(run_dir: Path):
    data, desc = {}, {}
    for s in SCEN_ORDER + sorted(p.name for p in run_dir.iterdir() if p.is_dir()):
        p = run_dir / s / 'realizations.csv'
        if s in data or not p.exists():
            continue
        df = pd.read_csv(p)
        if 'error' in df:
            df = df[df['error'].isna()]
        data[s] = df
        desc[s] = json.loads((run_dir / s / 'scenario.json').read_text())
    return data, desc


def fig_sigma_by_scenario(data, fdir):
    scen = [s for s in SCEN_ORDER if s in data]
    est = [e for e in ('oracle', 'naive_cond', 'naive_marg', 'joint', 'naive_gls', 'gaia_pop', 'gaia_wmean')]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(scen))
    off = np.linspace(-0.3, 0.3, len(est))
    for ax, axn in zip(axes, ('ra', 'dec')):
        for k, e in enumerate(est):
            q, r = [], []
            for s in scen:
                sm = summarize_scenario(data[s]).set_index('estimator')
                q.append(sm.loc[e, f'sig_{axn}'] if e in sm.index else np.nan)
                r.append(sm.loc[e, f'rms_{axn}'] if e in sm.index else np.nan)
            q, r = np.array(q) * 1e3, np.array(r) * 1e3
            ax.scatter(x + off[k], r, s=46, marker=MARKERS[e], color=COLORS[e], edgecolor='#fcfcfb', lw=1.0,
                       label=LABELS[e], zorder=3)
            ax.scatter(x + off[k], q, s=46, marker=MARKERS[e], facecolor='none', edgecolor=COLORS[e], lw=1.4,
                       zorder=3)
            for xi, qi, ri in zip(x + off[k], q, r):
                if np.isfinite(qi) and np.isfinite(ri):
                    ax.plot([xi, xi], [qi, ri], color=COLORS[e], lw=1.0, alpha=0.6, zorder=2)
        ax.set_yscale('log')
        ax.set_xticks(x, scen, rotation=30, ha='right')
        ax.set_title(f'μ_{"α*" if axn == "ra" else "δ"}: filled = MC rms error, open = quoted σ', fontsize=10)
        ax.set_ylabel('µas/yr' if axn == 'ra' else '')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    _save(fig, fdir, 'sigma_by_scenario')


def fig_pull_sd(data, fdir):
    scen = [s for s in SCEN_ORDER if s in data]
    est = ['joint', 'naive_gls', 'gaia_pop', 'gaia_wmean', 'naive_marg', 'naive_cond', 'oracle']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    x = np.arange(len(scen))
    off = np.linspace(-0.3, 0.3, len(est))
    for ax, axn in zip(axes, ('ra', 'dec')):
        for k, e in enumerate(est):
            v, lo, hi = [], [], []
            for s in scen:
                sm = summarize_scenario(data[s]).set_index('estimator')
                if e in sm.index:
                    sd, n = sm.loc[e, f'pull_sd_{axn}'], sm.loc[e, 'n']
                    v.append(sd)
                    lo.append(sd * (1 - 1 / np.sqrt(2 * (n - 1))))
                    hi.append(sd * (1 + 1 / np.sqrt(2 * (n - 1))))
                else:
                    v.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            v, lo, hi = map(np.array, (v, lo, hi))
            ax.errorbar(x + off[k], v, yerr=[v - lo, hi - v], fmt=MARKERS[e], ms=6, color=COLORS[e],
                        mec='#fcfcfb', mew=0.8, elinewidth=1.0, capsize=0, label=LABELS[e], zorder=3)
        ax.axhline(1.0, color=INK2, lw=1.0, ls='--', zorder=1)
        ax.set_yscale('log')
        ax.set_xticks(x, scen, rotation=30, ha='right')
        ax.set_title(f'pull SD, μ_{"α*" if axn == "ra" else "δ"}  (1 = honest error bars; 1σ band from MC size)',
                     fontsize=10)
    axes[0].set_ylabel('SD of (μ̂ − μ_true) / σ̂')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    _save(fig, fdir, 'pull_sd')


def fig_nonmember_sweep(data, desc, fdir):
    pts = []
    for s in ('members_only', 'fnm25', 'fnm50', 'fnm75', 'fnm90'):
        if s in data:
            d = desc[s]
            f = d['n_nonmem_gaia5p'] / max(d['n_nonmem_gaia5p'] + d['n_members_gaia5p'], 1)
            pts.append((s, f, summarize_scenario(data[s]).set_index('estimator')))
    if len(pts) < 2:
        return
    f = np.array([p[1] for p in pts])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for e in ('gaia_pop', 'joint', 'naive_marg', 'oracle'):
        rms = np.array([np.sqrt(0.5 * (p[2].loc[e, 'rms_ra'] ** 2 + p[2].loc[e, 'rms_dec'] ** 2)) for p in pts]) * 1e3
        sig = np.array([np.sqrt(0.5 * (p[2].loc[e, 'sig_ra'] ** 2 + p[2].loc[e, 'sig_dec'] ** 2)) for p in pts]) * 1e3
        axes[0].plot(f, rms, marker=MARKERS[e], color=COLORS[e], ms=7, mec='#fcfcfb', label=LABELS[e] + ' (MC rms)')
        axes[0].plot(f, sig, ls=':', lw=1.4, color=COLORS[e])
    axes[0].set_yscale('log')
    axes[0].set_xlabel('non-member fraction of the Gaia 5p/6p stars')
    axes[0].set_ylabel('µas/yr  (quadrature mean of α*, δ)')
    axes[0].set_title('σ(μ_pop): solid = MC rms, dotted = quoted', fontsize=10)
    axes[0].legend(fontsize=8.5, loc='upper left')
    g = np.array([np.sqrt(0.5 * (p[2].loc['gaia_pop', 'rms_ra'] ** 2 + p[2].loc['gaia_pop', 'rms_dec'] ** 2)) for p in pts])
    j = np.array([np.sqrt(0.5 * (p[2].loc['joint', 'rms_ra'] ** 2 + p[2].loc['joint', 'rms_dec'] ** 2)) for p in pts])
    axes[1].plot(f, j / g, marker='o', color=COLORS['joint'], ms=7, mec='#fcfcfb', label='joint / Gaia-only (MC rms)')
    ff = np.linspace(0, f.max(), 100)
    axes[1].plot(ff, np.sqrt(1 - ff), color=INK2, lw=1.2, ls='--', label='√(1 − f): frame set by all Gaia stars')
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xlabel('non-member fraction of the Gaia 5p/6p stars')
    axes[1].set_ylabel('σ_joint / σ_Gaia-only')
    axes[1].set_title('gain from HST over Gaia alone', fontsize=10)
    axes[1].legend(fontsize=8.5, loc='lower left')
    _save(fig, fdir, 'nonmember_sweep')


def fig_degeneracy(data, fdir):
    scen = [s for s in ('members_only', 'leo_real', 'fnm90') if s in data]
    if not scen:
        return
    fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 4.0), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, scen):
        d = data[s]
        for axn, c in (('ra', COLORS['joint']), ('dec', COLORS['gaia_pop'])):
            x = d[f'drift_{axn}'] * 1e3
            y = (d[f'joint_mu_{axn}'] - d[f'true_mu_{axn}']) * 1e3
            r = np.corrcoef(x, y)[0, 1]
            ax.scatter(x, y, s=16, color=c, alpha=0.75, edgecolor='none',
                       label=f'{"α*" if axn == "ra" else "δ"}  (r = {r:+.2f})')
        ax.set_title(s, fontsize=10)
        ax.legend(fontsize=8.5, loc='upper left')
    fig.supxlabel('mean alignment drift  (pointing error) / (t_j − 2016)  [µas/yr]', fontsize=10)
    axes[0].set_ylabel('joint μ̂_pop − μ_true  [µas/yr]')
    _save(fig, fdir, 'degeneracy')


def fig_template(field, out_root, fdir):
    tpl = load_template(field, out_root)
    cat, h = tpl['cat'], tpl['hst_only']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    has = np.isfinite(cat['pmra_error'].to_numpy(float)) & ~h
    mem = tpl['real_member']
    for msk, lab, c in ((has & mem, 'members (real labels)', COLORS['joint']),
                        (has & ~mem, 'non-members', COLORS['gaia_pop'])):
        axes[0].scatter(cat['gmag'][msk], cat['pmra_error'][msk], s=10, color=c, alpha=0.7, edgecolor='none', label=lab)
    axes[0].set_yscale('log'); axes[0].set_xlabel('G'); axes[0].set_ylabel('Gaia σ(μ_α*) [mas/yr]')
    axes[0].set_title('Gaia PM errors (catalogue, before inflation)', fontsize=10); axes[0].legend(fontsize=8.5)
    mags, errs, kind = [], [], []
    ids_h = set(cat['Gaia_id'][h].to_numpy(np.int64).tolist())
    for img, df in tpl['spi'].items():
        ps = float(tpl['imgs'][img]['orig_pixel_scale'])
        e = np.sqrt(0.5 * (df['x_hst_err'] ** 2 + df['y_hst_err'] ** 2)) * ps
        mags.append(df['mag'].to_numpy(float)); errs.append(e.to_numpy(float))
        kind.append(df['Gaia_id'].isin(ids_h).to_numpy())
    mags, errs, kind = map(np.concatenate, (mags, errs, kind))
    for msk, lab, c in ((~kind, 'Gaia-matched', COLORS['joint']), (kind, 'HST-only', COLORS['gaia_wmean'])):
        axes[1].scatter(mags[msk], errs[msk], s=3, color=c, alpha=0.35, edgecolor='none', label=lab, rasterized=True)
    axes[1].set_yscale('log'); axes[1].set_xlabel('HST instrumental mag'); axes[1].set_ylabel('σ_pos [mas] (no floor)')
    axes[1].set_title('HST per-detection errors (PSF fit)', fontsize=10); axes[1].legend(fontsize=8.5, markerscale=4)
    ep = pd.Series(tpl['img_epoch'])
    inst = pd.Series({k: f"{m['instrument']}/{m['detector']}" for k, m in tpl['imgs'].items()})
    for k, (name, grp) in enumerate(ep.groupby(inst)):
        axes[2].hist(grp.values, bins=np.arange(2005.5, 2017.5, 0.5), color=list(COLORS.values())[k],
                     alpha=0.85, label=name, edgecolor='#fcfcfb', lw=1)
    axes[2].axvline(2016.0, color=INK2, ls='--', lw=1); axes[2].text(2016.1, axes[2].get_ylim()[1] * 0.9, 'Gaia DR3',
                                                                     color=INK2, fontsize=9)
    axes[2].set_xlabel('epoch'); axes[2].set_ylabel('images'); axes[2].set_title('HST epochs', fontsize=10)
    axes[2].legend(fontsize=8.5)
    _save(fig, fdir, 'template')


def _q(sm, e, kind):
    """Quadrature mean over the two axes of rms_* / sig_* (median quoted sigma)."""
    return float(np.sqrt(0.5 * (sm.loc[e, f'{kind}_ra'] ** 2 + sm.loc[e, f'{kind}_dec'] ** 2)))


def fig_sweep(data, desc, scen, xkey, xlabel, name, top_frac=False, extra=None, xscale='log'):
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    """Two stacked panels vs a member count.
    Top: sigma(mu_pop) -- bp3m joint (quoted, solid; MC scatter, markers), Gaia alone (same), and the error bar that
         assumes the alignment is exact (two-step, alignment-conditional errors ~ the oracle sigma; solid) with that
         estimate's measured scatter about the truth (dashed, same colour).
    Bottom: inflation needed = MC scatter / quoted sigma (= pull SD), with its MC uncertainty."""
    scen = [s for s in scen if s in data]
    if len(scen) < 2:
        return
    if top_frac:          # x = member fraction of the Gaia 5p/6p stars on a logit axis (100 % cannot be shown)
        scen = [s for s in scen if 0 < desc[s]['n_nonmem_gaia5p']]
        nmem = np.array([desc[s]['n_members_gaia5p'] for s in scen], float)
        x = nmem / np.array([desc[s]['n_members_gaia5p'] + desc[s]['n_nonmem_gaia5p'] for s in scen], float)
    else:
        x = np.array([desc[s][xkey] for s in scen], float)
    sms = {s: summarize_scenario(data[s]).set_index('estimator') for s in scen}
    lines = [('joint', COLORS['joint'], 'bp3m joint pop fit'),
             ('gaia_pop', COLORS['gaia_pop'], 'Gaia alone'),
             ('naive_cond', COLORS['oracle'], 'alignment assumed exact (two-step; σ ≈ oracle)')]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for e, c, lab in lines:
        ok = np.array([e in sms[s].index for s in scen])
        if ok.sum() < 1:
            continue
        xs = x[ok]
        sig = np.array([_q(sms[s], e, 'sig') for s, k in zip(scen, ok) if k]) * 1e3
        rms = np.array([_q(sms[s], e, 'rms') for s, k in zip(scen, ok) if k]) * 1e3
        n = np.array([sms[s].loc[e, 'n'] for s, k in zip(scen, ok) if k], float)
        rerr = rms / np.sqrt(2 * 2 * n)                                   # 2n samples (two axes)
        a1.plot(xs, sig, color=c, lw=2, label=f'{lab}: quoted σ')
        if e == 'naive_cond':
            a1.errorbar(xs, rms, yerr=rerr, color=c, lw=2, ls='--', marker='o', ms=6, mec='#fcfcfb', capsize=0,
                        label=f'{lab}: measured scatter')
        else:
            a1.errorbar(xs, rms, yerr=rerr, color=c, ls='none', marker='o', ms=6, mec='#fcfcfb', capsize=0,
                        label=f'{lab}: measured scatter')
        pull = np.array([np.sqrt(0.5 * (sms[s].loc[e, 'pull_sd_ra'] ** 2 + sms[s].loc[e, 'pull_sd_dec'] ** 2))
                         for s, k in zip(scen, ok) if k])
        a2.errorbar(xs, pull, yerr=pull / np.sqrt(2 * (2 * n - 1)), color=c, lw=2, marker='o', ms=6,
                    mec='#fcfcfb', capsize=0, ls='--' if e == 'naive_cond' else '-', label=lab)
    if extra:
        for s, lab, mk in extra:
            if s in data:
                sm = summarize_scenario(data[s]).set_index('estimator')
                xs = desc[s][xkey]
                a1.plot([xs], [_q(sm, 'joint', 'sig') * 1e3], marker=mk, ms=9, color=COLORS['joint'],
                        ls='none', mfc='none', mew=1.6, label=lab)
    if top_frac:
        a1.set_xscale('logit')
    elif xscale == 'symlog':
        a1.set_xscale('symlog', linthresh=10, linscale=0.5)
    else:
        a1.set_xscale(xscale)
    a1.set_yscale('log')
    a1.set_ylabel('σ(μ_pop)  [µas/yr, quadrature mean of α*, δ]')
    a1.legend(fontsize=8, loc='center right' if not top_frac else 'upper right')
    a2.axhline(1.0, color=INK2, lw=1, ls=':')
    a2.set_yscale('log')
    for ax in (a1, a2):
        ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    for ax, cand in ((a1, [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300]), (a2, [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])):
        lo_, hi_ = ax.get_ylim()
        t = [v for v in cand if lo_ <= v <= hi_]
        ax.set_yticks(t, [f'{v:g}' for v in t])
    a2.set_ylabel('inflation needed\n(measured scatter / quoted σ)')
    a2.set_xlabel(xlabel)
    a2.legend(fontsize=8, loc='upper right' if not top_frac else 'upper left')
    if top_frac:
        a2.set_xticks(x, [f'{100 * v:.0f}%\nN={int(n)}' for v, n in zip(x, nmem)])
        a2.xaxis.set_minor_formatter(NullFormatter())
    if not top_frac:
        a2.set_xticks(x, [f'{int(v)}' for v in x])
        a2.xaxis.set_minor_formatter(NullFormatter())
    _save(fig, fdir_global[0], name)


fdir_global = [None]
zero_run = ['faint_1112']


# ── internal dynamics (dispersion_scenarios) ──────────────────────────────────────────────────────────────────────

F_COLORS = {0.1: '#86b6ef', 0.25: '#5598e7', 0.5: '#2a78d6', 1.0: '#104281'}     # ordinal blue ramp, member fraction
DISP_EST = [('cond', COLORS['naive_cond'], 'stars independent, alignment ignored'),
            ('marg', COLORS['naive_marg'], "stars independent, own alignment variance added"),
            ('gls', COLORS['naive_gls'], 'full covariance (shared alignment modelled)')]


def disp_summary(data, desc, prefix: str = 'dsp_', modes=('cond', 'marg', 'gls', 'gaia')) -> pd.DataFrame:
    """One row per dispersion scenario (name starting with prefix): bulk-motion and dispersion statistics (mas/yr)."""
    rows = []
    for s, d in data.items():
        if not s.startswith(prefix) or 'disp_gls_s' not in d:
            continue
        sc = desc[s]['scenario']
        rec = dict(scenario=s, n=int(sc['n_members']), f=float(sc['f_member']), n_real=len(d),
                   profile=sc.get('sigma_bins') is not None, truth=float(sc['sigma_int']),
                   n_used=float(d['disp_n'].median()), med_err=float(d['disp_med_err'].median()),
                   med_align=float(d['disp_med_align'].median()))
        sm = summarize_scenario(d).set_index('estimator')
        for e in ('joint', 'gaia_pop'):
            if e in sm.index:
                rec[f'{e}_rms'] = _q(sm, e, 'rms')
                rec[f'{e}_sig'] = _q(sm, e, 'sig')
        for m in modes:
            if f'disp_{m}_s' not in d:
                continue
            v = d[f'disp_{m}_s'].to_numpy(float)
            e = d[f'disp_{m}_e'].to_numpy(float)
            ts = d[f'disp_{m}_ts'].to_numpy(float)
            rec[f'{m}_mean'], rec[f'{m}_sd'] = float(v.mean()), float(v.std(ddof=1))
            rec[f'{m}_bias'] = float(v.mean() - rec['truth'])
            rec[f'{m}_rms'] = float(np.sqrt(np.mean((v - rec['truth']) ** 2)))
            rec[f'{m}_sig'] = float(np.nanmedian(e))
            ok = np.isfinite(e) & (e > 0)
            p = (v[ok] - rec['truth']) / e[ok]
            rec[f'{m}_pull_mu'] = float(p.mean()) if ok.sum() > 2 else np.nan
            rec[f'{m}_pull_sd'] = float(p.std(ddof=1)) if ok.sum() > 2 else np.nan
            rec[f'{m}_frac_finite_e'] = float(ok.mean())
            lo, hi = d[f'disp_{m}_lo'].to_numpy(float), d[f'disp_{m}_hi'].to_numpy(float)
            rec[f'{m}_cover68'] = float(np.mean((lo <= rec['truth']) & (rec['truth'] <= hi)))
            rec[f'{m}_sqrtts_med'] = float(np.median(np.sqrt(ts)))
            rec[f'{m}_sqrtts_16'], rec[f'{m}_sqrtts_84'] = (float(x) for x in np.percentile(np.sqrt(ts), [16, 84]))
            rec[f'{m}_det3'] = float(np.mean(ts > 9.0))
            if rec['profile']:
                for k in range(len(sc['sigma_bins'])):
                    vk = d[f'disp_{m}_b{k}_s'].to_numpy(float)
                    ek = d[f'disp_{m}_b{k}_e'].to_numpy(float)
                    tk = float(sc['sigma_bins'][k])
                    rec[f'{m}_b{k}_mean'], rec[f'{m}_b{k}_sd'] = float(vk.mean()), float(vk.std(ddof=1))
                    rec[f'{m}_b{k}_truth'] = tk
                    okk = np.isfinite(ek) & (ek > 0)
                    rec[f'{m}_b{k}_pull_sd'] = float(((vk[okk] - tk) / ek[okk]).std(ddof=1)) if okk.sum() > 2 else np.nan
                    rec[f'{m}_b{k}_sig'] = float(np.nanmedian(ek))
                tp = d[f'disp_{m}_ts_prof'].to_numpy(float)
                rec[f'{m}_prof_sqrtts_med'] = float(np.median(np.sqrt(tp)))
                rec[f'{m}_prof_det3'] = float(np.mean(tp > 9.0))
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(['profile', 'f', 'n']).reset_index(drop=True)


def _logticks(ax, cand, axis='y'):
    from matplotlib.ticker import NullFormatter
    lo_, hi_ = ax.get_ylim() if axis == 'y' else ax.get_xlim()
    t = [v for v in cand if lo_ <= v <= hi_]
    if axis == 'y':
        ax.set_yticks(t, [f'{v:g}' for v in t]); ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xticks(t, [f'{v:g}' for v in t]); ax.xaxis.set_minor_formatter(NullFormatter())


def fig_dispersion_scaling(ds: pd.DataFrame, fdir):
    """(a) bulk motion sigma(mu_pop) vs N members per member fraction f (bp3m joint, MC scatter; dotted = quoted);
    (b) the dispersion's MC scatter (full-covariance estimator) vs N, with a 1/sqrt(N) guide;
    (c) detection significance sqrt(TS) of the dispersion (median, 16-84 % band)."""
    d = ds[~ds['profile'] & (ds['truth'] > 0.01)]
    if d.empty:
        return
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for f, g in d.groupby('f'):
        c, lab = F_COLORS.get(f, INK2), f'members = {100 * f:.0f}% of stars'
        nr = g['n_real'].to_numpy(float)
        ax[0].errorbar(g['n'], g['joint_rms'] * 1e3, yerr=g['joint_rms'] * 1e3 / np.sqrt(4 * nr), color=c,
                       marker='o', ms=6, mec='#fcfcfb', capsize=0, label=lab)
        ax[0].plot(g['n'], g['joint_sig'] * 1e3, color=c, lw=1.2, ls=':')
        ax[1].errorbar(g['n'], g['gls_sd'] * 1e3, yerr=g['gls_sd'] * 1e3 / np.sqrt(2 * (nr - 1)), color=c,
                       marker='o', ms=6, mec='#fcfcfb', capsize=0, label=lab)
        ax[1].plot(g['n'], g['gls_sig'] * 1e3, color=c, lw=1.2, ls=':')
        ax[2].fill_between(g['n'], g['gls_sqrtts_16'], g['gls_sqrtts_84'], color=c, alpha=0.15, lw=0)
        ax[2].plot(g['n'], g['gls_sqrtts_med'], color=c, marker='o', ms=6, mec='#fcfcfb', label=lab)
    if 'gaia_pop_rms' in d:
        g = d[d['f'] == 1.0]
        ax[0].plot(g['n'], g['gaia_pop_rms'] * 1e3, color=COLORS['gaia_pop'], marker='s', ms=5, mec='#fcfcfb',
                   lw=1.4, label='Gaia alone (members = 100%)')
    nn = np.array([d['n'].min(), d['n'].max()], float)
    ref = d[d['n'] == 400]['gls_sd'].median() * 1e3 if (d['n'] == 400).any() else d['gls_sd'].median() * 1e3
    ax[1].plot(nn, ref * np.sqrt(400 / nn), color=INK2, lw=1, ls='--', label='∝ 1/√N')
    ax[2].plot(nn, [3.0, 3.0], color=INK2, lw=1, ls='--')
    ax[2].text(nn[0], 3.3, '3σ', color=INK2, fontsize=8)
    ax[0].set_ylabel('σ(μ_pop)  [µas/yr]  (bulk motion)')
    ax[1].set_ylabel(f'σ(σ_int)  [µas/yr]  (truth σ_int = {1e3 * d["truth"].iloc[0]:.0f})')
    ax[2].set_ylabel('dispersion detection  √TS  [σ]')
    titles = ['(a) bulk motion: depends on the member fraction', '(b) dispersion: depends on N only',
              '(c) detecting the dispersion']
    for a, t in zip(ax, titles):
        a.set_xscale('log'); a.set_title(t, fontsize=10, loc='left')
        a.set_xlabel('number of members with a measured PM')
        _logticks(a, [25, 50, 100, 200, 400, 800, 1600], 'x')
    for a in ax[:2]:
        a.set_yscale('log')
        _logticks(a, [2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200])
    ax[2].set_yscale('log'); _logticks(ax[2], [1, 2, 3, 5, 7, 10, 15, 20, 30])
    ax[0].legend(fontsize=8, loc='upper right')
    ax[0].text(0.02, 0.03, 'markers: Monte-Carlo scatter    dotted: quoted σ', transform=ax[0].transAxes, fontsize=7.5,
               color=INK2)
    ax[1].legend(fontsize=8, loc='upper right')
    _save(fig, fdir, 'dispersion_scaling')


def fig_dispersion_estimators(ds: pd.DataFrame, fdir):
    """Top: mean dispersion estimate (+- one realisation SD, band) vs N for the three treatments of the alignment
    covariance, one panel per member fraction; bottom: measured scatter / quoted error (pull SD)."""
    d = ds[~ds['profile'] & (ds['truth'] > 0.01)]
    fs = sorted(d['f'].unique())
    if not fs:
        return
    fig, ax = plt.subplots(2, len(fs), figsize=(4.6 * len(fs), 7.0), sharex=True, sharey='row', squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 2]))
    for j, f in enumerate(fs):
        g = d[d['f'] == f]
        for k, (m, c, lab) in enumerate(DISP_EST):
            x = g['n'].to_numpy(float) * (1 + 0.06 * (k - 1))
            mu, sd = g[f'{m}_mean'] * 1e3, g[f'{m}_sd'] * 1e3
            ax[0, j].fill_between(x, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
            ax[0, j].errorbar(x, mu, yerr=sd / np.sqrt(g['n_real']), color=c, marker='o', ms=5, mec='#fcfcfb',
                              capsize=0, label=lab)
            ps = g[f'{m}_pull_sd']
            ax[1, j].errorbar(x, ps, yerr=ps / np.sqrt(2 * (g['n_real'] - 1)), color=c, marker='o', ms=5,
                              mec='#fcfcfb', capsize=0, label=lab)
        ax[0, j].axhline(1e3 * g['truth'].iloc[0], color=INK, lw=1, ls='--')
        ax[1, j].axhline(1.0, color=INK2, lw=1, ls=':')
        ax[0, j].set_title(f'members = {100 * f:.0f}% of the stars', fontsize=10, loc='left')
        ax[1, j].set_xscale('log'); ax[1, j].set_xlabel('number of members with a measured PM')
        _logticks(ax[1, j], [25, 50, 100, 200, 400, 800, 1600], 'x')
    ax[0, 0].set_ylabel('estimated σ_int  [µas/yr]\n(mean; band = ±1 SD per realisation)')
    ax[1, 0].set_ylabel('measured scatter / quoted error')
    ax[0, 0].set_ylim(0, None)
    ax[0, -1].legend(fontsize=8, loc='upper right')
    ax[0, 0].text(0.02, 0.03, 'dashed: true σ_int', transform=ax[0, 0].transAxes, fontsize=8, color=INK2)
    _save(fig, fdir, 'dispersion_estimators')


def fig_dispersion_profile(ds: pd.DataFrame, desc, fdir):
    """sigma per radial bin (equal-number bins) for the profile scenarios: truth (black bars), the three
    estimators' mean +- realisation SD."""
    d = ds[ds['profile']]
    if d.empty:
        return
    fig, ax = plt.subplots(1, len(d), figsize=(3.9 * len(d), 4.2), sharey=True, squeeze=False)
    ax = ax[0]
    for j, (_, r) in enumerate(d.iterrows()):
        a = ax[j]
        nb = sum(1 for k in range(10) if f'gls_b{k}_mean' in r and np.isfinite(r[f'gls_b{k}_mean']))
        edges = desc[r['scenario']].get('bin_edges_arcmin')
        for k in range(nb):
            a.plot([k - 0.35, k + 0.35], [1e3 * r[f'gls_b{k}_truth']] * 2, color=INK, lw=2)
        for i, (m, c, lab) in enumerate(DISP_EST):
            x = np.arange(nb) + 0.2 * (i - 1)
            mu = np.array([r[f'{m}_b{k}_mean'] for k in range(nb)]) * 1e3
            sd = np.array([r[f'{m}_b{k}_sd'] for k in range(nb)]) * 1e3
            a.errorbar(x, mu, yerr=sd, color=c, marker='o', ms=6, mec='#fcfcfb', capsize=0, ls='none',
                       label=lab)
        lab = [f'{edges[k]:.1f}–{edges[k + 1]:.1f}′' for k in range(nb)] if edges else [str(k) for k in range(nb)]
        a.set_xticks(range(nb), lab)
        a.set_xlabel('radial bin (equal numbers of members)')
        a.set_title(f'N = {r["n"]}, members = {100 * r["f"]:.0f}%\n'
                    f'gradient vs constant: median √TS = {r["gls_prof_sqrtts_med"]:.1f}σ', fontsize=9.5, loc='left')
    ax[0].set_ylabel('σ_int per bin  [µas/yr]  (mean ± SD per realisation)')
    ax[0].set_ylim(0, None)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    _save(fig, fdir, 'dispersion_profile')



# ── relative mean motions (relative_scenarios) ─────────────────────────────────────────────────────────────────────

REL_GROUPS = [('mu', ('mu_ra', 'mu_dec'), 'bulk motion μ_pop', 'µas/yr'),
              ('split', ('split_ra', 'split_dec'), 'mixed subpopulations Δμ (B − A)', 'µas/yr'),
              ('inout', ('inout_ra', 'inout_dec'), 'outer − inner half Δμ', 'µas/yr'),
              ('omega', ('omega',), 'solid-body rotation ω', 'µas/yr/arcmin'),
              ('kappa', ('kappa',), 'expansion κ (truth 0)', 'µas/yr/arcmin')]


def rel_summary(data, desc, prefix: str = 'rel_') -> pd.DataFrame:
    rows = []
    for s, d in data.items():
        if not s.startswith(prefix) or 'rel_gls_omega' not in d:
            continue
        sc = desc[s]['scenario']
        rec = dict(scenario=s, n=int(sc['n_members']), f=float(sc['f_member']), n_real=len(d))
        sm = summarize_scenario(d).set_index('estimator')
        for e in ('joint', 'gaia_pop'):
            if e in sm.index:
                rec[f'{e}_rms'], rec[f'{e}_sig'] = _q(sm, e, 'rms'), _q(sm, e, 'sig')
                rec[f'{e}_pull_sd'] = float(np.sqrt(0.5 * (sm.loc[e, 'pull_sd_ra'] ** 2 + sm.loc[e, 'pull_sd_dec'] ** 2)))
        for c in ('pm_med_err_all', 'pm_med_err_5p', 'pm_med_err_2p', 'pm_med_err_gaia5p', 'naive_n_5p', 'naive_n_2p'):
            if c in d:
                rec[c] = float(d[c].median())
        for mode in ('cond', 'marg', 'gls', 'gaia'):
            if f'rel_{mode}_omega' not in d:
                continue
            for g, pars, _, _ in REL_GROUPS:
                dd = np.stack([d[f'rel_{mode}_{p}'] - d[f'true_{p}'] for p in pars])
                ss = np.stack([d[f'rel_{mode}_{p}_sig'] for p in pars])
                pull = dd / ss
                rec[f'{mode}_{g}_rms'] = float(np.sqrt(np.mean(dd ** 2)))
                rec[f'{mode}_{g}_sig'] = float(np.sqrt(np.mean(np.median(ss, axis=1) ** 2)))
                rec[f'{mode}_{g}_bias'] = float(np.sqrt(np.mean(dd.mean(axis=1) ** 2)))
                rec[f'{mode}_{g}_pull_mu'] = float(np.mean(pull))
                rec[f'{mode}_{g}_pull_sd'] = float(np.sqrt(np.mean(pull.var(axis=1, ddof=1))))
                rec[f'{mode}_{g}_npull'] = int(pull.size)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(['f', 'n']).reset_index(drop=True)


def fig_relative(rs: pd.DataFrame, fdir):
    """Top: Monte-Carlo error (markers) and quoted error (dotted) of each mean-motion parameter vs N members, per
    member fraction (full-covariance fit), with Gaia alone (members' Gaia PMs; members = 100 %).
    Bottom: measured scatter / quoted error for the three alignment treatments, members = 100 % (solid) and 10 %
    (dashed)."""
    if rs.empty:
        return
    ng = len(REL_GROUPS)
    fig, ax = plt.subplots(2, ng, figsize=(3.6 * ng, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for j, (g, pars, title, unit) in enumerate(REL_GROUPS):
        for f, d in rs.groupby('f'):
            c = F_COLORS.get(f, INK2)
            nr = d['n_real'] * len(pars)
            ax[0, j].errorbar(d['n'], d[f'gls_{g}_rms'] * 1e3, yerr=d[f'gls_{g}_rms'] * 1e3 / np.sqrt(2 * nr),
                              color=c, marker='o', ms=5, mec='#fcfcfb', capsize=0,
                              label=f'members = {100 * f:.0f}% of stars')
            ax[0, j].plot(d['n'], d[f'gls_{g}_sig'] * 1e3, color=c, lw=1.1, ls=':')
        d1 = rs[rs['f'] == 1.0]
        if f'gaia_{g}_rms' in d1 and d1[f'gaia_{g}_rms'].notna().any():
            ax[0, j].plot(d1['n'], d1[f'gaia_{g}_rms'] * 1e3, color=COLORS['gaia_pop'], marker='s', ms=5,
                          mec='#fcfcfb', lw=1.4, label='Gaia alone')
        for f, ls in ((1.0, '-'), (0.1, '--')):
            d = rs[rs['f'] == f]
            if d.empty:
                continue
            for m, c, lab in DISP_EST:
                ps = d[f'{m}_{g}_pull_sd']
                ax[1, j].errorbar(d['n'], ps, yerr=ps / np.sqrt(2 * (d[f'{m}_{g}_npull'] - 1)), color=c, ls=ls,
                                  marker='o' if f == 1.0 else 'D', ms=4.5, mec='#fcfcfb', capsize=0,
                                  label=f'{lab}' if f == 1.0 else None)
        ax[1, j].axhline(1.0, color=INK2, lw=1, ls=':')
        ax[0, j].set_title(title, fontsize=10, loc='left')
        ax[0, j].set_ylabel(f'error  [{unit}]' if j in (0, 3) else '')
        ax[0, j].set_yscale('log')
        _logticks(ax[0, j], [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300])
        ax[1, j].set_xscale('log'); ax[1, j].set_xlabel('members with a measured PM')
        _logticks(ax[1, j], [50, 100, 200, 400, 800, 1600], 'x')
    ax[1, 0].set_ylabel('measured scatter / quoted error')
    lo = min(a.get_ylim()[0] for a in ax[1]); hi = max(a.get_ylim()[1] for a in ax[1])
    for a in ax[1]:
        a.set_ylim(lo, hi)
    h0, l0 = ax[0, 0].get_legend_handles_labels()
    h1, l1 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, fontsize=8.5, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.01, -0.085, 'top: markers = Monte-Carlo scatter, dotted = quoted error (full-covariance fit)   '
             'bottom: solid/circles = members 100 % of stars, dashed/diamonds = 10 %', fontsize=8, color=INK2)
    _save(fig, fdir, 'relative_motion')



# ── one HST epoch vs Gaia alone vs every epoch (single_epoch_scenarios) ──────────────────────────────────────────

SE_ARMS = [('gaia', 'Gaia alone', '#eb6834', 's'), ('se', 'Gaia + 1 HST epoch (2006)', '#5598e7', 'o'),
           ('ae', 'Gaia + all HST epochs (2006–2014)', '#104281', 'o')]
SE_F_LS = {1.0: '-', 0.5: '--', 0.1: ':'}


def single_epoch_tables(data, desc):
    ds = {a: disp_summary(data, desc, f'{a}_dsp_') for a in ('se', 'ae')}
    rs = {a: rel_summary(data, desc, f'{a}_rel_') for a in ('se', 'ae')}
    return ds, rs


def fig_single_epoch(ds, rs, fdir):
    """Same stars (the PM-measurable stars of Leo I's 2006 ACS/WFC epoch: Gaia 5p + 2p), three data sets:
    Gaia alone, + the single 2006 HST epoch, + every HST epoch.  Monte-Carlo scatter vs N members; line style =
    member fraction.  bp3m: joint pop fit (bulk), full-covariance fits (dispersion, relative motions)."""
    if any(v.empty for v in list(ds.values()) + list(rs.values())):
        return
    panels = [('rel', 'joint', '(a) bulk motion μ_pop', 'σ  [µas/yr]'),
              ('disp', 'disp', '(b) dispersion (truth σ_int = %.0f)' % (1e3 * ds['se'].loc[~ds['se']['profile'], 'truth'].max()),
               'σ(σ̂_int)  [µas/yr]'),
              ('disp', 'ts', '(c) detecting the dispersion', 'median √TS  [σ]'),
              ('rel', 'split', '(d) mixed subpopulations Δμ (B − A)', 'σ  [µas/yr]'),
              ('rel', 'inout', '(e) outer − inner half Δμ', 'σ  [µas/yr]'),
              ('rel', 'omega', '(f) solid-body rotation ω', 'σ  [µas/yr/arcmin]')]
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.6))
    for a, (src, key, title, ylab) in zip(axs.flat, panels):
        for arm, lab, c, mk in SE_ARMS:
            tabs = {'disp': ds, 'rel': rs}[src]
            t = tabs['se' if arm == 'gaia' else arm]
            if src == 'disp':
                t = t[~t['profile'] & (t['truth'] > 0.01)]
            # Gaia alone ignores the non-members: identical for every f (members nested, same draws) -> one curve
            groups = ([(1.0, t.sort_values(['n', 'f'], ascending=[True, False]).drop_duplicates('n'))]
                      if arm == 'gaia' else list(t.groupby('f')))
            for f, g in groups:
                m = {'gaia': 'gaia', 'se': 'gls', 'ae': 'gls'}[arm]
                if key == 'joint':
                    y = g['gaia_pop_rms' if arm == 'gaia' else 'joint_rms'] * 1e3
                elif key == 'disp':
                    y = g[f'{m}_rms'] * 1e3
                elif key == 'ts':
                    y = g[f'{m}_sqrtts_med']
                else:
                    y = g[f'{m}_{key}_rms'] * 1e3
                ls = '-' if arm == 'gaia' else SE_F_LS.get(f, '-')
                a.plot(g['n'], y, color=c, ls=ls, marker=mk, ms=5.5, mec='#fcfcfb', lw=1.8,
                       label=(lab if f == 1.0 else None), zorder=(1.5 if arm == 'gaia' else 2))
        if key == 'ts':
            a.axhline(3.0, color=INK2, lw=1, ls='--')
            a.text(26, 3.3, '3σ', color=INK2, fontsize=8)
        a.set_xscale('log'); a.set_yscale('log')
        _logticks(a, [25, 50, 100, 200, 400, 600], 'x')
        _logticks(a, [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300])
        a.set_title(title, fontsize=10, loc='left')
        a.set_ylabel(ylab)
    for a in axs[1]:
        a.set_xlabel('members with a measured PM')
    from matplotlib.lines import Line2D
    h, l = axs[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, ls=SE_F_LS[f], lw=1.6) for f in (1.0, 0.5, 0.1)]
    l += [f'members = {100 * f:.0f}% of stars (bp3m)' for f in (1.0, 0.5, 0.1)]
    fig.legend(h, l, fontsize=8.5, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.075, 'Monte-Carlo scatter of 300 realisations; same stars in every arm (Gaia 5p + 2p stars '
             'of the 2006 footprint; Gaia alone uses the 5p members only).', fontsize=8, color=INK2)
    _save(fig, fdir, 'single_epoch')


def fig_single_epoch_profile(ds, fdir):
    """Radial dispersion profile (truth 140/100/60 uas/yr, N = 600 members, 100 %): Gaia alone vs one HST epoch vs
    every epoch (mean +- SD per realisation)."""
    rows = {a: ds[a][ds[a]['profile']] for a in ('se', 'ae')}
    if any(r.empty for r in rows.values()):
        return
    rse, rae = rows['se'].iloc[0], rows['ae'].iloc[0]
    nb = sum(1 for k in range(10) if f'gls_b{k}_mean' in rse and np.isfinite(rse[f'gls_b{k}_mean']))
    fig, a = plt.subplots(figsize=(5.6, 4.3))
    for k in range(nb):
        a.plot([k - 0.38, k + 0.38], [1e3 * rse[f'gls_b{k}_truth']] * 2, color=INK, lw=2,
               label='truth' if k == 0 else None)
    for i, ((arm, lab, c, mk), r, m) in enumerate(zip(SE_ARMS, (rse, rse, rae), ('gaia', 'gls', 'gls'))):
        x = np.arange(nb) + 0.22 * (i - 1)
        mu = np.array([r[f'{m}_b{k}_mean'] for k in range(nb)]) * 1e3
        sd = np.array([r[f'{m}_b{k}_sd'] for k in range(nb)]) * 1e3
        a.errorbar(x, mu, yerr=sd, color=c, marker=mk, ms=6, mec='#fcfcfb', capsize=0, ls='none',
                   label=f'{lab}: gradient √TS {r[f"{m}_prof_sqrtts_med"]:.1f}σ')
    a.set_xticks(range(nb), ['inner', 'middle', 'outer'][:nb] if nb == 3 else [str(k) for k in range(nb)])
    a.set_xlabel('radial bin (equal numbers of members)')
    a.set_ylabel('σ_int per bin  [µas/yr]  (mean ± SD)')
    a.set_ylim(0, None)
    a.set_title(f'dispersion profile, N = {int(rse["n"])} members (100 %)', fontsize=10, loc='left')
    a.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1)
    _save(fig, fdir, 'single_epoch_profile')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--field', default='Leo_I')
    ap.add_argument('--run', required=True)
    ap.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    ap.add_argument('--zero_run', default='faint_1112', help='run holding faint_b1000 (the 0-galaxy point)')
    a = ap.parse_args(argv)
    zero_run[0] = a.zero_run
    _style()
    run_dir = Path(a.out_root) / a.field / a.run
    fdir = run_dir / 'figures'
    data, desc = _load(run_dir)
    fdir_global[0] = fdir
    mf = sorted([k for k in data if k.startswith('mf')], key=lambda k: desc[k]['n_members_gaia5p'])
    if mf:
        fig_sweep(data, desc, mf, 'n_members_gaia5p', 'member fraction of the Gaia 5p/6p stars (logit scale)',
                  'member_sweep', top_frac=True)
    fb = sorted([k for k in data if k.startswith('faint_b') and 'dr4' not in k], key=lambda k: desc[k]['n_members'])
    if fb:
        fig_sweep(data, desc, fb, 'n_members_hst_only', 'number of HST-only members (brightest first)',
                  'faint_sweep', extra=[('faint_b1000_dr4', 'joint, Gaia DR4-like errors', 'D')])
    gal = [k for k in data if k.startswith('faint_b1000_g')]
    if gal:
        base = run_dir.parent / zero_run[0] / 'faint_b1000'           # the 0-galaxy point
        if (base / 'realizations.csv').exists() and 'faint_b1000' not in data:
            d0 = pd.read_csv(base / 'realizations.csv')
            data['faint_b1000'] = d0[d0['error'].isna()] if 'error' in d0 else d0
            desc['faint_b1000'] = json.loads((base / 'scenario.json').read_text())
            desc['faint_b1000']['n_galaxies'] = 0
        gs = sorted([k for k in data if k == 'faint_b1000' or k.startswith('faint_b1000_g')],
                    key=lambda k: desc[k].get('n_galaxies', 0))
        fig_sweep(data, desc, gs, 'n_galaxies', 'number of background galaxies (0.1 px positions, zero motion)',
                  'galaxy_sweep', xscale='symlog')
    if data and any(k in data for k in SCEN_ORDER):
        fig_sigma_by_scenario(data, fdir)
        fig_pull_sd(data, fdir)
        fig_nonmember_sweep(data, desc, fdir)
        fig_degeneracy(data, fdir)
    if any(k.startswith('dsp_') for k in data):
        ds = disp_summary(data, desc)
        fdir.mkdir(parents=True, exist_ok=True)
        ds.to_csv(fdir.parent / 'dispersion_summary.csv', index=False)
        fig_dispersion_scaling(ds, fdir)
        fig_dispersion_estimators(ds, fdir)
        fig_dispersion_profile(ds, desc, fdir)
    if any(k.startswith('rel_') for k in data):
        rs = rel_summary(data, desc)
        fdir.mkdir(parents=True, exist_ok=True)
        rs.to_csv(fdir.parent / 'relative_summary.csv', index=False)
        fig_relative(rs, fdir)
    if any(k.startswith('se_') for k in data):
        ds_se, rs_se = single_epoch_tables(data, desc)
        fdir.mkdir(parents=True, exist_ok=True)
        pd.concat([v.assign(arm=k) for k, v in ds_se.items()]).to_csv(fdir.parent / 'single_epoch_dispersion.csv',
                                                                     index=False)
        pd.concat([v.assign(arm=k) for k, v in rs_se.items()]).to_csv(fdir.parent / 'single_epoch_relative.csv',
                                                                     index=False)
        fig_single_epoch(ds_se, rs_se, fdir)
        fig_single_epoch_profile(ds_se, fdir)
    if not (fdir / 'template.png').exists():
        fig_template(a.field, Path(a.out_root), fdir)


if __name__ == '__main__':
    main()
