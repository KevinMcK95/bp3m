#!/usr/bin/env python3
"""Summary figure of the 11-06 ground x, y pilot (fig_pilot_1106.png): (a) SDSS r and (b) PS1 per band -- held-out ML excess along /
across the zenith [mas] for: survey WCS (srv), survey WCS + per-image affine (srvaff = GD-1 style), stage A pixel polynomial + DCR
(SDSS xy3+D, PS1 xy2+D), stage B pooled instrument (I3E2); (c) fraction of PS1 / SDSS objects linked to a Rubin object vs magnitude,
for objects inside Rubin coverage (>= 1 Rubin object within 30"); (d) PS1 g - i vs Rubin g - i of linked stars (both < 0.03 mag)
with the fitted cross-system map."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM, link_xs as LX
from scipy.spatial import cKDTree
F = CM.FIELDS; ARM = 'I3E2_A10_S300'
COL = {'srv': '#9e9e9e', 'srvaff': '#e08a2b', 'stage A': '#3b7dd8', 'stage B': '#2a9d5c'}


def excess(sv, f, arm_a):
    a = pd.read_csv(F / sv / f / 'p2a' / 'cv_summary.csv'); a = a[a.sel == 'all']
    b = pd.read_csv(F / sv / '_pool' / f'p2b_{ARM}' / 'cv_summary.csv'); b = b[(b.sel == 'all') & (b.field == f)]
    out = {}
    for band in sorted(a.band.unique()):
        g = a[a.band == band].set_index('arm'); h = b[b.band == band]
        out[band] = {'srv': g.loc['srv', ['exml_z', 'exml_p']].values, 'srvaff': g.loc['srvaff', ['exml_z', 'exml_p']].values,
                     'stage A': g.loc[arm_a, ['exml_z', 'exml_p']].values, 'stage B': h[['exml_z', 'exml_p']].values[0]}
    return out


def bars(ax, groups, title):
    keys = list(COL); w = 0.2
    for i, (lab, d) in enumerate(groups):
        for j, k in enumerate(keys):
            z, p = d[k]; x = i + (j - 1.5) * w
            ax.bar(x, z, w * 0.95, color=COL[k], label=k if i == 0 else None); ax.plot([x - w * 0.4, x + w * 0.4], [p, p], color='k', lw=1.2)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8); ax.set_ylabel('held-out excess [mas]  (bar: along zenith, line: across)')
    ax.set_title(title, fontsize=10); ax.legend(fontsize=7, ncol=2)


def main():
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    g = [(f.replace('_field', '').replace('_', ' '), excess('sdss_k1', f, 'xy3+D')['r']) for f in ('Aquarius_II', 'Aquarius_IV', 'NGC_6981', 'COSMOS_field')]
    bars(axs[0, 0], g, '(a) SDSS r (one field = one exposure): 4 pilot fields')
    g = []
    for f in ('Aquarius_II', 'Aquarius_IV'):
        e = excess('ps1', f, 'xy2+D'); g += [(f'{f.split("_")[1]} {b}', e[b]) for b in 'grizy']
    bars(axs[0, 1], g, '(b) PS1 per band: Aquarius II / IV (stage A = per-chip quadratic + DCR)'); axs[0, 1].tick_params(axis='x', labelsize=7)
    ax = axs[1, 0]; mb = np.arange(14, 23.5, 1.0)
    for f, ls in (('Aquarius_II', '-'), ('Aquarius_IV', '--')):
        L = pd.read_parquet(F / '_links' / f / 'links.parquet'); S = pd.read_parquet(F / '_links' / f / 'objects.parquet').set_index('mid')
        R = LX.objects('rubin', f, ARM); tR = cKDTree(np.c_[R.x, R.y])
        for sv, band, c in (('ps1', 'm_i', '#7b3fb0'), ('sdss_k1', 'm_r', '#c0392b')):
            A = LX.objects(sv, f, ARM).join(L[L.survey == sv].set_index('obj').mid); A['rub'] = A.mid.map(S.surveys).str.contains('rubin')
            inn = np.array([len(n) > 0 for n in tR.query_ball_point(np.c_[A.x, A.y], 30000)]); A = A[inn]
            fr = [A.rub[(A[band] >= lo) & (A[band] < lo + 1)].mean() for lo in mb[:-1]]
            ax.plot(mb[:-1] + 0.5, fr, ls, color=c, marker='o', ms=3, label=f'{sv.split("_")[0].upper()} ({band[2]}), {f.replace("_", " ")}')
    ax.set_ylim(0, 1.02); ax.set_xlabel('survey magnitude'); ax.set_ylabel('fraction linked to a Rubin object'); ax.grid(alpha=0.3)
    ax.set_title('(c) cross-survey links, objects inside Rubin coverage (>= 1 Rubin object within 30")', fontsize=10); ax.legend(fontsize=7)
    ax = axs[1, 1]; f = 'Aquarius_IV'; s = json.load(open(F / '_links' / f / 'summary.json'))
    L = pd.read_parquet(F / '_links' / f / 'links.parquet'); C = {}
    for sv in ('rubin', 'ps1'):
        A = LX.objects(sv, f, ARM)[['c', 'c_err']]; C[sv] = A.join(L[L.survey == sv].set_index('obj').mid).dropna(subset=['mid']).groupby('mid').first()
    j = C['rubin'].join(C['ps1'], lsuffix='_r', rsuffix='_p', how='inner'); j = j[(j.c_err_r < 0.03) & (j.c_err_p < 0.03)]
    p = np.array(s['colour_maps']['rubin->ps1']['poly']); xx = np.linspace(j.c_r.min(), j.c_r.max(), 100)
    ax.scatter(j.c_r, j.c_p - j.c_r, s=3, alpha=0.4, color='#3b7dd8'); ax.plot(xx, np.polyval(p, xx) - xx, color='k', lw=1.5)
    ax.set_xlabel('Rubin g - i'); ax.set_ylabel('PS1 g - i  minus  Rubin g - i'); ax.grid(alpha=0.3); ax.set_ylim(-0.4, 0.4)
    ax.set_title(f'(d) colour systems, Aquarius IV: {len(j):,} linked stars, map scatter {s["colour_maps"]["rubin->ps1"]["scatter"]:.3f} mag', fontsize=10)
    fig.suptitle('Ground x, y calibration pilot (11-06): one model for Rubin / PS1 / SDSS; v0 calibrated positions; cross-survey links', fontsize=12)
    fig.tight_layout(); out = CM.ROOT / 'figures'; out.mkdir(exist_ok=True); o = out / f'fig_pilot_1106{__import__("os").environ.get("GXY_FIG_SUFFIX", "")}.png'; fig.savefig(o, dpi=130); print(o)


if __name__ == '__main__':
    main()
