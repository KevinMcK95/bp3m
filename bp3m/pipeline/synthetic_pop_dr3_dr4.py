"""
HST + Gaia DR3 vs HST + Gaia DR4 (d4k 0.9) comparison figures for the correlated-PM synthetic runs.

    python -m bp3m.pipeline.synthetic_pop_dr3_dr4 [--out ~/data_bootes/bp3m/synthetic_pop/dr3_vs_dr4]

DR3 runs live in <field>/<run>, the DR4 replicas in <field>_dr4/<run> (same scenarios, seeds and realisation counts;
synthetic_pop run --from_run).  DR4 templates keep the DR3 template's HST detections and swap the Gaia side to the
d4k-corrected DR4 copy (epoch 2017.5); every DR4 realisation draws the d4k correlated field term and the fit
marginalises it through the solver's Gaia field modes.  Figures (each png + pdf) and a CSV of every number:

    data_<field>         per-star Gaia PM error vs G, DR3 and DR4, members marked; d4k field-term amplitude
    bulk                 bulk-PM error per estimator and scenario, DR3 vs DR4
    overconfidence       true / claimed error of an independent-star catalogue, DR3 vs DR4 (+ member sweep)
    correlations         error of the mean of N members (paper fig 1c), DR3 vs DR4
    dispersion, relative internal-kinematics precision and calibration, DR3 vs DR4 (when both runs exist)
    pulls.csv            pull mu / sd of every (run, scenario, estimator, release)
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

from bp3m.pipeline.synthetic_pop import load_template, summarize_run, DEFAULT_OUT_ROOT  # noqa: E402
from bp3m.pipeline.synthetic_pop_plots import _style, _save, _logticks, COLORS, MARKERS, LABELS, INK2  # noqa: E402

DR3_C, DR4_C = '#9b9a95', '#2a78d6'

# (field, run, scenarios to show, short labels)
RUNS = [
    ('Leo_I', 'paper_lvd', ['leo_real', 'members_only', 'hst_members', 'fnm90'],
     ['Leo I\nprod.\nmembers', 'Leo I\nmembers\nonly', 'Leo I\nmembers\nw/o Gaia', 'Leo I\n90 % non-\nmembers']),
    ('Leo_I', 'catalog_lvd', ['leo_cat', 'leo_cat_hst'], ['Leo I\nGaia pop-\nfit members', 'Leo I\n+ HST-only\nmembers']),
    ('draco_2', 'draco2_lvd_tp', ['d2_gaia', 'd2_warfield'], ['Draco II\nGaia\nmembers', 'Draco II\nWarfield\nmembers']),
    ('And_VII', 'faint_pop_1112', ['faint_b100', 'faint_b1000'], ['And VII\n100 faint\nmembers', 'And VII\n1000 faint\nmembers']),
    ('And_VII', 'galaxies_pop_1112', ['faint_b1000_g10', 'faint_b1000_g300'],
     ['And VII\n1000 + 10\ngalaxies', 'And VII\n1000 + 300\ngalaxies']),
]
EST = ['joint', 'gaia_pop', 'naive_gls', 'naive_marg']


def _summ(field, run, root):
    d = root / field / run
    if not d.exists() or not any(d.glob('*/realizations.csv')):
        return None
    s = summarize_run(field, run, root)
    s['rms'] = np.sqrt(0.5 * (s['rms_ra'] ** 2 + s['rms_dec'] ** 2))
    s['sig'] = np.sqrt(0.5 * (s['sig_ra'] ** 2 + s['sig_dec'] ** 2))
    return s


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for field, run, *_ in RUNS + [('Leo_I', r, None, None) for r in ('msweep_lvd', 'disp_1112', 'rel_1112', 'se_1113')]:
        for rel, f in (('dr3', field), ('dr4', f'{field}_dr4')):
            s = _summ(f, run, root)
            if s is None:
                continue
            s = s.assign(field=field, run=run, release=rel)
            rows.append(s)
    return pd.concat(rows, ignore_index=True).drop_duplicates(['field', 'run', 'scenario', 'estimator', 'release'])


# ── data: per-star Gaia PM errors ────────────────────────────────────────────────────────────────────────────────────

def _gaia_rows(tpl):
    c = tpl['cat']
    g = ~np.asarray(tpl['hst_only'], bool)
    if 'd4k_status' in c:
        g &= c['d4k_status'].eq('d4k').to_numpy()
    else:
        g &= np.isfinite(c['pmra'].to_numpy(float))
    e = np.sqrt(0.5 * (c['pmra_error'] ** 2 + c['pmdec_error'] ** 2)).to_numpy(float)
    return c['gmag'].to_numpy(float), e, g, np.asarray(tpl['real_member'], bool)


def fig_data(field: str, root: Path, fdir: Path, rows: list):
    t3, t4 = load_template(field, root), load_template(f'{field}_dr4', root)
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = ax[0]
    bins = np.arange(15, 21.6, 0.25)
    for rel, t, col in (('DR3', t3, DR3_C), ('DR4 d4k', t4, DR4_C)):
        G, e, g, mem = _gaia_rows(t)
        a.scatter(G[g & ~mem], 1e3 * e[g & ~mem], s=6, color=col, alpha=0.35, lw=0)
        a.scatter(G[g & mem], 1e3 * e[g & mem], s=14, color=col, alpha=0.8, lw=0, marker='D')
        k = np.digitize(G[g], bins)
        med = [(bins[i - 1] + 0.125, np.median(e[g][k == i])) for i in range(1, len(bins)) if (k == i).sum() >= 4]
        if med:
            m = np.array(med)
            a.plot(m[:, 0], 1e3 * m[:, 1], color=col, lw=2.4, label=f'{rel}: {g.sum()} stars with PMs, '
                                                                     f'{(g & mem).sum()} members (◆)')
        rows.append(dict(field=field, release=rel, n_gaia_pm=int(g.sum()), n_members_gaia_pm=int((g & mem).sum()),
                         med_err_G19_20=float(np.median(e[g & (G >= 19) & (G < 20)])) if (g & (G >= 19) & (G < 20)).any() else np.nan,
                         med_err_G20_21=float(np.median(e[g & (G >= 20) & (G < 21)])) if (g & (G >= 20) & (G < 21)).any() else np.nan))
    # d4k field term (per-source PM amplitude of the shared modes)
    mz = np.load(t4['d4k_modes'])
    ids = t4['cat']['Gaia_id'].to_numpy(np.int64)
    key = 'source_id' if 'source_id' in mz.files else [k for k in mz.files if 'id' in k][0]
    wkey = [k for k in mz.files if k.upper().startswith('W')][0]
    W = mz[wkey]
    pos = pd.Series(np.arange(len(mz[key])), index=mz[key].astype(np.int64))
    have = np.isin(ids, pos.index)
    if have.any():
        Wi = W[pos[ids[have]].to_numpy()]
        Wi = Wi.reshape(len(Wi), -1, Wi.shape[-1]) if Wi.ndim == 2 else Wi
        amp = np.sqrt(np.einsum('nik,nik->ni', Wi, Wi))                   # rows as stored
        pm_amp = np.sqrt(0.5 * (amp[:, -2] ** 2 + amp[:, -1] ** 2)) if amp.shape[1] >= 3 else amp[:, 0]
        Gh = t4['cat']['gmag'].to_numpy(float)[have]
        a.scatter(Gh, 1e3 * pm_amp, s=6, color='#eb6834', alpha=0.6, lw=0, label='d4k field term (shared, per star)')
        rows[-1]['field_term_pm_med'] = float(np.median(pm_amp))
        rows[-1]['n_field_modes'] = int(W.shape[-1])
    a.set_yscale('log')
    _logticks(a, [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
    a.set_xlabel('G  [mag]')
    a.set_ylabel('per-star Gaia PM error  [µas/yr]')
    a.set_title(f'{field.replace("_", " ")}: Gaia stars in the HST footprint', loc='left', fontsize=10, pad=14)
    a.legend(fontsize=8, loc='upper left', frameon=False)
    # swap census
    b = ax[1]
    b.axis('off')
    sw = t4.get('dr4_swap', {})
    txt = [f'Gaia-side swap (DR3 template → d4k DR4 copy, 0.5″ match)', '',
           'DR3 Gaia rows in DR4:  ' + ', '.join(f'{k} {v}' for k, v in (sw.get('dr3_gaia_status_in_dr4') or {}).items()),
           f'DR3 HST-only → d4k: {sw.get("dr3_hst_only_now_d4k")},  → 2p: {sw.get("dr3_hst_only_now_2p")}',
           f'DR3 Gaia → HST-only (DR4 domain cut): {sw.get("dr3_gaia_to_hst_only")}',
           f'DR4 rows: d4k {sw.get("n_d4k")}, 2p {sw.get("n_2p")}',
           f'members with Gaia PMs: DR3 {sw.get("n_members_gaia_pm_dr3")} → DR4 {sw.get("n_members_d4k")}', '',
           f'DR4 epoch {t4.get("gaia_epoch")}; field modes K = {rows[-1].get("n_field_modes", "-")}',
           f'modes: {Path(t4["d4k_modes"]).name}']
    b.text(0, 0.95, '\n'.join(txt), va='top', fontsize=8.5, color=INK2, family='monospace')
    _save(fig, fdir, f'data_{field}')


# ── bulk PM ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def fig_bulk(S: pd.DataFrame, fdir: Path):
    cases = [(f, r, sc, lab) for f, r, scs, labs in RUNS for sc, lab in zip(scs, labs)]
    cases = [c for c in cases if ((S.field == c[0]) & (S.run == c[1]) & (S.scenario == c[2])).any()]
    _style()
    fig, ax = plt.subplots(figsize=(max(9, 1.05 * len(cases)), 6.2))
    x = np.arange(len(cases))
    off = {'joint': -0.27, 'gaia_pop': -0.09, 'naive_gls': 0.09, 'naive_marg': 0.27}
    for est in EST:
        for rel, fill in (('dr3', False), ('dr4', True)):
            ys, cl = [], []
            for f, r, sc, _ in cases:
                q = S[(S.field == f) & (S.run == r) & (S.scenario == sc) & (S.estimator == est) & (S.release == rel)]
                ys.append(1e3 * q['rms'].iloc[0] if len(q) else np.nan)
                cl.append(1e3 * q['sig'].iloc[0] if len(q) else np.nan)
            xx = x + off[est] + (-0.035 if rel == 'dr3' else 0.035)
            ax.scatter(xx, ys, marker=MARKERS[est], s=58, color=COLORS[est] if fill else 'white',
                       edgecolor=COLORS[est], lw=1.6, zorder=3,
                       label=f'{LABELS[est]} ({rel.upper()})')
            if est == 'naive_marg':
                ax.scatter(xx, cl, marker='_', s=120, color=COLORS[est], lw=2.2, zorder=3,
                           label='independent-star catalogue: claimed' if rel == 'dr4' else None)
                for xi, a_, b_ in zip(xx, ys, cl):
                    ax.plot([xi, xi], [b_, a_], color=COLORS[est], lw=0.8, ls=':', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([c[3] for c in cases], fontsize=8)
    ax.set_yscale('log')
    _logticks(ax, [1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_ylabel('true error of the bulk PM  [µas/yr]  (rms, 1-D)')
    ax.set_title('HST + Gaia DR3 (open) vs HST + Gaia DR4 d4k (filled): bulk proper motion', loc='left', fontsize=10, pad=14)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)
    for i in range(1, len(cases)):
        ax.axvline(i - 0.5, color='#e4e3df', lw=0.8, zorder=0)
    _save(fig, fdir, 'bulk')


def fig_overconfidence(S: pd.DataFrame, fdir: Path):
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a = ax[0]
    cases = [(f, r, sc, lab) for f, r, scs, labs in RUNS for sc, lab in zip(scs, labs)]
    cases = [c for c in cases if ((S.field == c[0]) & (S.run == c[1]) & (S.scenario == c[2])).any()]
    x = np.arange(len(cases))
    for rel, col, dx in (('dr3', DR3_C, -0.12), ('dr4', DR4_C, 0.12)):
        for est, mk in (('naive_marg', 'v'), ('joint', 'o')):
            y = []
            for f, r, sc, _ in cases:
                q = S[(S.field == f) & (S.run == r) & (S.scenario == sc) & (S.estimator == est) & (S.release == rel)]
                y.append(float(q['rms'].iloc[0] / q['sig'].iloc[0]) if len(q) else np.nan)
            a.scatter(x + dx, y, marker=mk, s=60, color=col if est == 'naive_marg' else 'white', edgecolor=col, lw=1.6,
                      zorder=3, label=f'{rel.upper()}: {"independent-star catalogue" if est == "naive_marg" else "joint fit"}')
    a.axhline(1, color=INK2, lw=1)
    a.set_xticks(x); a.set_xticklabels([c[3] for c in cases], fontsize=7)
    a.tick_params(axis='x', labelsize=6.5)
    a.set_yscale('log'); _logticks(a, [0.8, 1, 1.5, 2, 3, 5, 8])
    a.set_ylabel('true / claimed error of the bulk PM')
    a.set_title('Overconfidence of an independent-star catalogue', loc='left', fontsize=10, pad=14)
    a.legend(fontsize=7.5, frameon=False, loc='upper right')
    b = ax[1]
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        q = S[(S.run == 'msweep_lvd') & (S.release == rel)]
        if not len(q):
            continue
        pct = q['scenario'].str[2:].astype(int)
        for est, ls, mk in (('naive_marg', '-', 'v'), ('joint', '--', 'o')):
            qq = q[q.estimator == est].assign(p=pct).sort_values('p')
            b.plot(qq['p'], qq['rms'] / qq['sig'], ls=ls, marker=mk, color=col, lw=2, ms=6, mec='white',
                   label=f'{rel.upper()} {"indep. catalogue" if est == "naive_marg" else "joint"}')
    b.axhline(1, color=INK2, lw=1)
    b.set_xlabel('members among Gaia stars  [%]  (Leo I)')
    b.set_ylabel('true / claimed')
    b.set_title('Leo I member sweep', loc='left', fontsize=10, pad=14)
    b.legend(fontsize=7.5, frameon=False)
    _save(fig, fdir, 'overconfidence')


def fig_correlations(root: Path, fdir: Path):
    js = {rel: root / f / 'fig1' / 'fig1_numbers.json' for rel, f in (('dr3', 'Leo_I'), ('dr4', 'Leo_I_dr4'))}
    if not all(p.exists() for p in js.values()):
        return
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        r = json.loads(js[rel].read_text())
        N = np.array([c['N'] for c in r['curve']])
        f = lambda k: 1e3 * np.array([c[k] for c in r['curve']])  # noqa: E731
        ax.plot(N, f('marg_claim'), ls=':', color=col, lw=1.8, label=f'{rel.upper()}: claimed (independent stars)')
        ax.plot(N, f('marg_true'), ls='-', color=col, lw=2.2, marker='o', ms=4, mec='white',
                label=f'{rel.upper()}: true, same average')
        ax.plot(N, f('gls'), ls='--', color=col, lw=2.0, label=f'{rel.upper()}: optimal (full covariance)')
        g = np.array(r['gaia_curve'])
        if len(g):
            ax.plot(g[:, 0], 1e3 * g[:, 1], ls='-.', color=col, lw=1.4, alpha=0.8, label=f'{rel.upper()}: Gaia alone')
    ax.set_xscale('log'); ax.set_yscale('log')
    _logticks(ax, [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], 'x')
    _logticks(ax, [2, 3, 5, 10, 20, 30, 50, 100, 200, 300])
    ax.set_xlabel('number of Leo I members averaged')
    ax.set_ylabel('error of the mean μ_α*  [µas/yr]')
    ax.set_title('Averaging N members: HST + DR3 vs HST + DR4', loc='left', fontsize=10, pad=14)
    ax.legend(fontsize=7.5, frameon=False, loc='lower left', ncol=1)
    _save(fig, fdir, 'correlations')


def fig_internal(root: Path, fdir: Path):
    """Internal kinematics from the summaries synthetic_pop_plots writes (dispersion_summary.csv,
    relative_summary.csv), DR3 vs DR4, 100 % members:
      (a) error of sigma_int and its detection significance vs N  (b) pull SD of sigma_int per estimator
      (c) error of the half-split / rotation signals vs N, joint vs Gaia alone  (d) pull SD of those signals."""
    D = {}
    for run, name in (('disp_1112', 'dispersion'), ('rel_1112', 'relative')):
        p3, p4 = root / 'Leo_I' / run / f'{name}_summary.csv', root / 'Leo_I_dr4' / run / f'{name}_summary.csv'
        if not (p3.exists() and p4.exists()):
            continue
        d = pd.concat([pd.read_csv(p3).assign(release='dr3'), pd.read_csv(p4).assign(release='dr4')]).copy()
        d.to_csv(fdir / f'{name}_dr3_dr4.csv', index=False)
        D[name] = d
    if len(D) < 2:
        return
    _style()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    ds = D['dispersion']; ds = ds[~ds['profile'].astype(bool) & (ds['truth'] > 0.01) & (ds['f'] == 1.0)]
    rl = D['relative']; rl = rl[rl['f'] == 1.0]
    a = ax[0, 0]; a2 = a.twinx()
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        q = ds[ds.release == rel].sort_values('n')
        a.plot(q['n'], 1e3 * q['gls_rms'], '-o', color=col, lw=2, ms=5, mec='white', label=f'{rel.upper()}: rms error of σ_int')
        a2.plot(q['n'], q['gls_sqrtts_med'], ':s', color=col, lw=1.6, ms=4, label=f'{rel.upper()}: median √TS (σ_int > 0)')
    a.set_xscale('log'); a.set_yscale('log'); a2.set_xscale('log')
    _logticks(a, [25, 50, 100, 200, 400, 800, 1600], 'x'); _logticks(a, [2, 3, 5, 10, 20, 30])
    a.set_xlabel('members used (100 % members)'); a.set_ylabel('rms error of σ_int  [µas/yr]  (full covariance)')
    a2.set_ylabel('median detection significance  √TS'); a2.grid(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc='upper center')
    a.set_title(f'(a) Leo I dispersion, truth σ_int = {1e3 * ds["truth"].max():.0f} µas/yr', loc='left', fontsize=10, pad=12)
    b = ax[0, 1]
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        q = ds[ds.release == rel].sort_values('n')
        for m, ls, mk, lab in (('cond', '-', 'v', 'alignment held fixed'), ('marg', '--', '^', 'per-star marginal'),
                               ('gls', '-.', 'o', 'full covariance')):
            b.plot(q['n'], q[f'{m}_pull_sd'], ls=ls, marker=mk, color=col, lw=1.8, ms=5, mec='white',
                   label=f'{rel.upper()}: {lab}')
    b.axhline(1, color=INK2, lw=1); b.set_xscale('log'); _logticks(b, [25, 50, 100, 200, 400, 800, 1600], 'x')
    b.set_xlabel('members used'); b.set_ylabel('pull SD of σ_int')
    b.set_title('(b) dispersion calibration', loc='left', fontsize=10, pad=12); b.legend(fontsize=7, frameon=False, ncol=2)
    c = ax[1, 0]
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        q = rl[rl.release == rel].sort_values('n')
        for qty, mk in (('split', 'o'), ('omega', 's')):
            c.plot(q['n'], 1e3 * q[f'gls_{qty}_rms'], '-', marker=mk, color=col, lw=2, ms=5, mec='white',
                   label=f'{rel.upper()} joint: {"half-split Δμ" if qty == "split" else "rotation ω"}')
            c.plot(q['n'], 1e3 * q[f'gaia_{qty}_rms'], ':', marker=mk, color=col, lw=1.4, ms=4, mfc='none',
                   label=f'{rel.upper()} Gaia alone: {"half-split" if qty == "split" else "rotation"}')
    c.set_xscale('log'); c.set_yscale('log'); _logticks(c, [50, 100, 200, 400, 800, 1600], 'x')
    _logticks(c, [2, 5, 10, 20, 50, 100, 200, 500])
    c.set_xlabel('members used'); c.set_ylabel('rms error  [µas/yr]')
    c.set_title('(c) relative motions within Leo I', loc='left', fontsize=10, pad=12); c.legend(fontsize=7, frameon=False, ncol=2)
    e = ax[1, 1]
    for rel, col in (('dr3', DR3_C), ('dr4', DR4_C)):
        q = rl[rl.release == rel].sort_values('n')
        for qty, mk, lab in (('mu', 'D', 'bulk μ'), ('split', 'o', 'half-split'), ('omega', 's', 'rotation')):
            e.plot(q['n'], q[f'cond_{qty}_pull_sd'], '-', marker=mk, color=col, lw=1.8, ms=5, mec='white',
                   label=f'{rel.upper()} alignment fixed: {lab}')
            e.plot(q['n'], q[f'gls_{qty}_pull_sd'], '--', marker=mk, color=col, lw=1.2, ms=4, mfc='none',
                   label=f'{rel.upper()} full cov.: {lab}' if qty == 'mu' else None)
    e.axhline(1, color=INK2, lw=1); e.set_xscale('log'); e.set_yscale('log')
    _logticks(e, [50, 100, 200, 400, 800, 1600], 'x'); _logticks(e, [0.8, 1, 1.5, 2, 3, 5, 8])
    e.set_xlabel('members used'); e.set_ylabel('pull SD')
    e.set_title('(d) calibration: bulk vs internal signals', loc='left', fontsize=10, pad=12)
    e.legend(fontsize=6.5, frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0.0, 0.17))
    fig.tight_layout()
    _save(fig, fdir, 'internal')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(DEFAULT_OUT_ROOT))
    ap.add_argument('--out', default=str(DEFAULT_OUT_ROOT / 'dr3_vs_dr4'))
    a = ap.parse_args(argv)
    root, fdir = Path(a.root), Path(a.out).expanduser()
    fdir.mkdir(parents=True, exist_ok=True)
    S = collect(root)
    cols = ['field', 'run', 'scenario', 'estimator', 'release', 'n', 'n_members', 'bias_ra', 'bias_dec', 'rms_ra',
            'rms_dec', 'sig_ra', 'sig_dec', 'pull_mu_ra', 'pull_sd_ra', 'pull_mu_dec', 'pull_sd_dec']
    S[[c for c in cols if c in S]].to_csv(fdir / 'pulls.csv', index=False)
    rows = []
    for f in ('Leo_I', 'draco_2', 'And_VII'):
        fig_data(f, root, fdir, rows)
    pd.DataFrame(rows).to_csv(fdir / 'data_census.csv', index=False)
    fig_bulk(S, fdir)
    fig_overconfidence(S, fdir)
    fig_correlations(root, fdir)
    fig_internal(root, fdir)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
