"""
Paper Section 1 figure: why per-star HST+Gaia proper motions are correlated, and what that does to an average.

    python -m bp3m.pipeline.paper_fig_correlations --field Leo_I --out ~/data_bootes/bp3m/synthetic_pop/Leo_I/fig1

(a) cartoon: one image, two epochs; the epoch-2 alignment error delta moves every star in the image by the same
    amount, so every measured PM carries the same delta / dt.  With members only, delta / dt and mu_pop are
    degenerate; reference stars with Gaia PMs pin delta.
(b) correlation matrix of the members' prior-free RA proper motions (Leo I geometry, production prod_r5 labels,
    one synthetic realisation), Cov = blockdiag(C_vT) + H H^T; stars grouped by the set of images they fall on.
(c) error of the mean PM of N members: what an independent-star catalogue claims, what that same average truly
    has, the optimal (full-covariance) average, and Gaia alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, FancyArrowPatch  # noqa: E402

from bp3m.pipeline.synthetic_pop import (Scenario, ScenarioModel, load_template, apply_field_defaults,  # noqa: E402
                                         _solve_loop, _member_H, _shared_cov, LEO_I_GAIA_POPFIT, DEFAULT_OUT_ROOT)
from bp3m.pipeline.synthetic_pop_plots import _style, _save, _logticks, INK, INK2  # noqa: E402

MEM_C, REF_C, ERR_C, GAIA_C = '#2a78d6', '#eb6834', '#52514e', '#eb6834'
OPT_C, CLAIM_C, TRUE_C = '#104281', '#9cc3f2', '#6250d6'


# ── the numbers ──────────────────────────────────────────────────────────────────────────────────────────────────────

def compute(field: str, seed: int = 20261114, n_corr: int = 300, n_draw: int = 30) -> dict:
    tpl = load_template(field, DEFAULT_OUT_ROOT)
    sc = apply_field_defaults([Scenario('leo_cat_hst', labels='catalog', member_catalog=LEO_I_GAIA_POPFIT,
                                        include_hst_only=True)], tpl)[0]
    model = ScenarioModel(tpl, sc)
    rng = np.random.default_rng(seed)
    R = model.realize(rng)
    model.inject(R)
    mu0 = np.asarray(sc.mu_pop, float)
    _, _, nC, CvT, a, K, _ = _solve_loop(model, np.zeros(0, int), mu0, mu0, model.r_prior_all.copy(), fix_r=False)
    C_r = _shared_cov(model, nC)                                 # [alignment, Gaia field modes (DR4)]
    mem = model.member_sidx
    ids = mem[np.sqrt(CvT[mem, 2, 2]) < 10.0]
    H = _member_H(model, CvT, K, C_r, ids)                       # (n, 2, k)
    D = CvT[ids][:, 2:4, 2:4] + sc.sigma_int ** 2 * np.eye(2)    # per-star (alignment-conditional) block
    n = len(ids)
    print(f'{n} members with PMs, {H.shape[2]} alignment modes', flush=True)

    # (b) correlation matrix, members grouped by the set of images they fall on
    pos = -np.ones(model.n_stars, int)
    pos[ids] = np.arange(n)
    names = sorted(model.geo, key=lambda i: model.geo[i]['j'])
    cover = np.zeros((n, len(names)), bool)
    for img in names:
        p = pos[model.geo[img]['sidx']]
        cover[p[p >= 0], model.geo[img]['j']] = True
    sig = np.array([hash(r.tobytes()) for r in cover])
    _, inv, cnt = np.unique(sig, return_inverse=True, return_counts=True)
    pick = rng.choice(n, size=min(n_corr, n), replace=False)
    order = pick[np.lexsort((inv[pick], -cnt[inv[pick]]))]      # biggest coverage groups first
    Hs = H[order, 0, :]
    S = Hs @ Hs.T + np.diag(D[order, 0, 0])
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    off = corr[~np.eye(len(order), dtype=bool)]
    shared_frac = np.einsum('nik,nik->ni', H, H)[:, 0] / (np.einsum('nik,nik->ni', H, H)[:, 0] + D[:, 0, 0])

    # (c) error of the mean PM vs number of members (RA component of 2-D estimators)
    Ns = np.unique(np.round(np.logspace(0, np.log10(n), 14)).astype(int))
    rows = []
    HHd = np.einsum('nik,njk->nij', H, H)
    for N in Ns:
        acc = []
        for _ in range(n_draw if N < n else 1):
            s = rng.choice(n, size=N, replace=False)
            Ds, Hn = D[s], H[s]
            Wc = np.linalg.inv(Ds)
            Wm = np.linalg.inv(Ds + HHd[s])
            out = {}
            for key, W in (('cond', Wc), ('marg', Wm)):
                F = W.sum(0)
                Fi = np.linalg.inv(F)
                WH = np.einsum('nij,njk->ik', W, Hn)
                Vt = Fi @ (np.einsum('nij,njk,nkl->il', W, Ds, W) + WH @ WH.T) @ Fi
                out[f'{key}_claim'] = np.sqrt(Fi[0, 0])
                out[f'{key}_true'] = np.sqrt(Vt[0, 0])
            P = np.einsum('nij,njk->ik', Wc, Hn)
            M = np.eye(H.shape[2]) + np.einsum('nik,nij,njl->kl', Hn, Wc, Hn)
            F = Wc.sum(0) - P @ np.linalg.solve(M, P.T)
            out['gls'] = np.sqrt(np.linalg.inv(F)[0, 0])
            acc.append(out)
        rows.append({'N': int(N), **{k: float(np.median([o[k] for o in acc])) for k in acc[0]}})
    g = model.member_gaia5p
    Cg = model.C_survey[g][:, 2:4, 2:4] + sc.sigma_int ** 2 * np.eye(2)
    # DR4: the Gaia PMs share the d4k field term (W z): the optimal Gaia-only mean is a GLS with blockdiag(Cg) + W W^T
    Wg = model.gz_W[g][:, 0:2, :] if model.n_gz else None

    def _gaia_mean_sd(s):
        Wi = np.linalg.inv(Cg[s])
        F = Wi.sum(0)
        if Wg is not None:
            P = np.einsum('nij,njk->ik', Wi, Wg[s])
            M = np.eye(Wg.shape[2]) + np.einsum('nik,nij,njl->kl', Wg[s], Wi, Wg[s])
            F = F - P @ np.linalg.solve(M, P.T)
        return float(np.sqrt(np.linalg.inv(F)[0, 0]))
    gaia = _gaia_mean_sd(np.arange(len(g)))
    # Gaia alone as a function of N (members with Gaia PMs, in the same random order)
    gN = []
    for N in Ns[Ns <= len(g)]:
        acc = []
        for _ in range(n_draw):
            s = rng.choice(len(g), size=N, replace=False)
            acc.append(_gaia_mean_sd(s))
        gN.append((int(N), float(np.median(acc))))
    return dict(release=model.gaia_env['BP3M_GAIA_RELEASE'], n_gaia_field_modes=int(model.n_gz),
                n_members=int(n), n_modes=int(H.shape[2]), n_images=len(names), corr=corr.tolist(),
                corr_off_median=float(np.median(off)), corr_off_p90=float(np.percentile(off, 90)),
                shared_frac_median=float(np.median(shared_frac)), group_sizes=cnt[inv[order]].tolist(),
                curve=rows, gaia_all=gaia, gaia_curve=gN, n_gaia5p=int(len(g)))


# ── the figure ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _arrow(ax, x, y, dx, dy, c, lw=1.6, ls='-', z=3):
    ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy), arrowstyle='-|>', mutation_scale=9, color=c, lw=lw,
                                 ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def _cartoon(ax, with_refs: bool, rng):
    ax.set_xlim(-0.04, 1.12); ax.set_ylim(-0.04, 1.1); ax.set_aspect('equal'); ax.axis('off')
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=INK2, lw=1.2))
    ax.add_patch(Rectangle((0.07, 0.05), 1, 1, fill=False, ec=ERR_C, lw=1.0, ls=(0, (3, 2))))
    mu, delta = np.array([0.0, 0.16]), np.array([0.10, 0.06])       # common motion, alignment error / dt
    xy = np.array([[0.15, 0.12], [0.45, 0.2], [0.75, 0.1], [0.25, 0.5], [0.6, 0.55], [0.15, 0.75], [0.5, 0.78]])
    for p in xy:
        _arrow(ax, *p, *mu, MEM_C, lw=2.0)
        _arrow(ax, *(p + mu), *delta, ERR_C, lw=1.4, ls=(0, (2, 1.5)))
        ax.plot(*p, 'o', color=MEM_C, ms=6, mec='#fcfcfb', zorder=4)
    if with_refs:
        q = np.array([[0.85, 0.35], [0.35, 0.3], [0.82, 0.8], [0.4, 0.62]])
        v = np.array([[-0.14, 0.05], [0.12, -0.1], [-0.05, -0.15], [0.15, 0.08]])
        for p, w in zip(q, v):
            _arrow(ax, *p, *w, REF_C, lw=2.0)
            _arrow(ax, *(p + w), *delta, ERR_C, lw=1.4, ls=(0, (2, 1.5)))
            ax.plot(*p, '*', color=REF_C, ms=12, mec='#fcfcfb', mew=0.6, zorder=4)


def plot(res: dict, fdir: Path):
    _style()
    fig = plt.figure(figsize=(16.5, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1.15, 1.25], height_ratios=[1, 1], wspace=0.42, hspace=0.25)
    rng = np.random.default_rng(3)
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[1, 0])
    _cartoon(a1, False, rng); _cartoon(a2, True, rng)
    a1.set_title('(a) one image, two epochs\n     members only: δ/Δt ≡ a change of μ_pop', fontsize=9.5, loc='left')
    a2.set_title('     + Gaia reference stars: δ/Δt is measured', fontsize=9.5, loc='left')
    h = [plt.Line2D([], [], color=MEM_C, marker='o', lw=1.8, ms=5, mec='#fcfcfb', label='member (common μ_pop)'),
         plt.Line2D([], [], color=REF_C, marker='*', lw=1.6, ms=9, mec='#fcfcfb', label='Gaia reference star'),
         plt.Line2D([], [], color=ERR_C, lw=1.2, ls=(0, (2, 1.5)), label='alignment error δ/Δt\n(same for every star)')]
    a2.legend(handles=h, fontsize=7.5, loc='upper left', bbox_to_anchor=(-0.02, 0.0), frameon=False, ncol=1)

    # (b) correlation matrix
    ab = fig.add_subplot(gs[:, 1])
    C = np.asarray(res['corr'])
    vmax = 0.15
    im = ab.imshow(C, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')   # diagonal (1) clipped
    ab.grid(False)
    ab.set_xticks([]); ab.set_yticks([])
    ab.set_xlabel(f'{len(C)} Leo I members (grouped by the images they fall on)')
    ab.set_title(f'(b) correlation of per-star μ_α* (HST + Gaia {res.get("release", "dr3").upper()},\n     alignment from all stars)', fontsize=9.5,
                 loc='left')
    cb = fig.colorbar(im, ax=ab, fraction=0.046, pad=0.03, extend='both')
    cb.set_label('corr(μ_i, μ_j)  (diagonal = 1, clipped)')
    ab.text(0.02, -0.12, f'median off-diagonal {res["corr_off_median"]:.2g}, 90th pct {res["corr_off_p90"]:.2g};'
            f'\nshared alignment = {100 * res["shared_frac_median"]:.0f} % of each star\'s variance (median)',
            transform=ab.transAxes, fontsize=8, color=INK2, va='top')

    # (c) error of the mean
    ac = fig.add_subplot(gs[:, 2])
    cur = res['curve']
    N = np.array([r['N'] for r in cur])
    f = lambda k: 1e3 * np.array([r[k] for r in cur])  # noqa: E731
    ac.plot(N, f('marg_claim'), color=CLAIM_C, lw=1.8, ls='--', marker='o', ms=4.5, mec='#fcfcfb',
            label='claimed by an independent-star catalogue')
    ac.plot(N, f('marg_true'), color=TRUE_C, lw=1.8, marker='o', ms=4.5, mec='#fcfcfb',
            label='true error of that same average')
    ac.plot(N, f('gls'), color=OPT_C, lw=2.2, marker='s', ms=4.5, mec='#fcfcfb',
            label='optimal (full covariance)')
    gN = np.array(res['gaia_curve'])
    if len(gN):
        ac.plot(gN[:, 0], 1e3 * gN[:, 1], color=GAIA_C, lw=1.6, marker='D', ms=4, mec='#fcfcfb',
                label=f'Gaia {res.get("release", "dr3").upper()} alone (members with PMs, ≤{res["n_gaia5p"]})')
    ac.set_xscale('log'); ac.set_yscale('log')
    _logticks(ac, [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000], 'x')
    _logticks(ac, [2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500])
    ac.set_xlabel('number of members averaged')
    ac.set_ylabel('error of the mean μ_α*  [µas/yr]')
    ac.set_title('(c) averaging N members: correlated errors set a floor', fontsize=9.5, loc='left')
    ac.legend(fontsize=8, loc='lower left', frameon=False)
    r = cur[-1]
    ac.annotate(f'×{r["marg_true"] / r["marg_claim"]:.1f}', xy=(r['N'], 1e3 * np.sqrt(r['marg_true'] * r['marg_claim'])),
                xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=10, color=TRUE_C)
    ac.vlines(r['N'], 1e3 * r['marg_claim'], 1e3 * r['marg_true'], color=TRUE_C, lw=1, ls=':')
    _save(fig, fdir, 'fig1_correlations')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--field', default='Leo_I')
    p.add_argument('--out', default=str(DEFAULT_OUT_ROOT / 'Leo_I' / 'fig1'))
    p.add_argument('--replot', action='store_true')
    a = p.parse_args(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    js = out / 'fig1_numbers.json'
    if a.replot and js.exists():
        res = json.loads(js.read_text())
    else:
        res = compute(a.field)
        js.write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k not in ('corr', 'group_sizes')}, indent=1))
    plot(res, out)


if __name__ == '__main__':
    main()
