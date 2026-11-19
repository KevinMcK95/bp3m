#!/usr/bin/env python3
"""CMD / VPD panels per linked field (11-06; user: "share some CMD panels in the fields you've processed as well as VPD plots").
Per field fig_cmd_vpd_<F>.png, 2 x 2:
  (a) Rubin CMD (g vs g - i, Rubin point sources); stars within 3 r_h of the target highlighted
  (b) CMD of stars with a multi-survey linking motion (>= 2 epochs over > 1 yr), coloured by survey combination
  (c) VPD of the linking motions [mas/yr, alpha* / delta]: all (grey) and within 3 r_h (colour, |pm| error < 3 mas/yr), Gaia DR3
      (v3real3) PMs of Gaia stars within 3 r_h (open), literature system PM (cross)
  (d) linking PM vs Gaia PM for Gaia 5p stars (NOT independent: our PS1 / SDSS positions and DP2's are calibrated to Gaia)
The linking motions are bookkeeping (object mean positions of each survey, no parallax, v0 covariances): NOT science PMs."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM, link_xs as LX
F = CM.FIELDS; ARM = 'I3E2_A10_S300'
T = pd.read_csv(CM.RUBIN / 'dp2_targets' / 'targets.csv'); T['field'] = T.name.str.replace(' ', '_')
CC = {'ps1+rubin+sdss_k1': '#c0392b', 'ps1+rubin': '#7b3fb0', 'rubin+sdss_k1': '#e08a2b', 'ps1+sdss_k1': '#2a9d5c', 'ps1': '#999', 'sdss_k1': '#bbb'}


def main(f):
    L = pd.read_parquet(F / '_links' / f / 'links.parquet'); S = pd.read_parquet(F / '_links' / f / 'objects.parquet').set_index('mid')
    svs = sorted(L.survey.unique()); objs = {s: LX.objects(s, f, ARM) for s in svs}
    G = CM.field_gaia(f)[['source_id', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'sol']]                       # 11-06 15:05: the field's big Gaia table (was the Rubin table)
    G = G.set_index('source_id')
    t = T[T.field == f]; ra0, de0, _ = CM.field_query(f)
    if len(t): tra, tde, rh = float(t.ra.iloc[0]), float(t.dec.iloc[0]), float(t.rhalf_arcmin.iloc[0]); pm_lit = (t.pmra.iloc[0], t.pmdec.iloc[0])
    else: tra, tde, rh, pm_lit = ra0, de0, np.nan, (np.nan, np.nan)
    cx, cy = CM.gnom(np.r_[tra], np.r_[tde], ra0, de0); cx, cy = float(cx[0]), float(cy[0])
    # one row per star: Rubin photometry if linked to Rubin, else the first survey's; position from its first member
    rows = []
    for s in svs:
        A = objs[s].join(L[L.survey == s].set_index('obj').mid); A['sv'] = s; rows.append(A)
    A = pd.concat(rows); A['pref'] = A.sv.map({'rubin': 0, 'ps1': 1, 'sdss_k1': 2}); A = A.sort_values('pref').drop_duplicates('mid').set_index('mid')
    sid = pd.concat(rows); sid = sid[sid.sid >= 0].drop_duplicates('mid').set_index('mid').sid
    St = S.join(A[['x', 'y', 'point', 'm_g', 'm_i', 'm_r', 'sv']], how='left').join(sid.rename('source_id'))
    St['R'] = np.hypot(St.x - cx, St.y - cy) / 6e4                                                         # arcmin
    inn = St.R < 3 * rh if np.isfinite(rh) else pd.Series(False, index=St.index)                     # 11-06: Series also without r_h (COSMOS)
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 11))
    R = objs['rubin']; Rp = R[(R.point > 0.5) & np.isfinite(R.m_g) & np.isfinite(R.m_i)]
    Rr = np.hypot(Rp.x - cx, Rp.y - cy) / 6e4; ri = Rr < 3 * rh if np.isfinite(rh) else np.zeros(len(Rp), bool)
    ax = axs[0, 0]; ax.scatter(Rp.m_g - Rp.m_i, Rp.m_g, s=0.5, c='#bbb', rasterized=True, label=f'Rubin point sources ({len(Rp):,})')
    if ri.any(): ax.scatter((Rp.m_g - Rp.m_i)[ri], Rp.m_g[ri], s=3, c='#c0392b', label=f'within 3 r_h = {3 * rh:.1f}\' ({int(ri.sum()):,})')
    ax.set_xlim(-0.8, 3.2); ax.set_ylim(26, 14); ax.set_xlabel('Rubin g - i'); ax.set_ylabel('Rubin g'); ax.legend(fontsize=8, loc='lower left', markerscale=4)
    ax.set_title(f'(a) {f.replace("_", " ")}: Rubin CMD', fontsize=10)
    mv = St[np.isfinite(St.pmx) & (St.surveys.str.contains(r'\+'))]
    ax = axs[0, 1]
    for k, c in CC.items():
        m = mv[mv.surveys == k]
        if not len(m): continue
        g = np.where(np.isfinite(m.m_g), m.m_g, np.nan); col = m.m_g - m.m_i
        ax.scatter(col, g, s=2, c=c, label=f'{k} ({len(m):,})', rasterized=True)
    ax.set_xlim(-0.8, 3.2); ax.set_ylim(24, 13); ax.set_xlabel('g - i (Rubin where linked, else PS1 / SDSS)'); ax.set_ylabel('g')
    ax.legend(fontsize=7, markerscale=4, loc='lower left'); ax.set_title(f'(b) stars with a multi-survey motion ({len(mv):,})', fontsize=10)
    ax = axs[1, 0]; good = mv.spm < 3
    ax.scatter(mv.pmx[good], mv.pmy[good], s=1, c='#ccc', rasterized=True, label=f'field, sigma_pm < 3 ({int(good.sum()):,})')
    mi = mv[good & inn.reindex(mv.index).fillna(False).values]
    if len(mi): ax.scatter(mi.pmx, mi.pmy, s=8, c='#c0392b', label=f'within 3 r_h ({len(mi):,})')
    gi = St[inn & St.source_id.notna()]; gg = G.reindex(gi.source_id.astype('Int64').dropna().astype(np.int64)); gg = gg[gg.sol == 5]
    if len(gg): ax.scatter(gg.pmra, gg.pmdec, s=14, facecolors='none', edgecolors='#3b7dd8', label=f'Gaia DR3, within 3 r_h ({len(gg)})')
    if np.isfinite(pm_lit[0]): ax.plot(*pm_lit, 'kx', ms=12, mew=2, label=f'literature ({pm_lit[0]:.2f}, {pm_lit[1]:.2f})')
    ax.set_xlim(-25, 25); ax.set_ylim(-25, 25); ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.axhline(0, c='k', lw=0.5); ax.axvline(0, c='k', lw=0.5)
    ax.set_xlabel('mu_alpha* [mas/yr]'); ax.set_ylabel('mu_delta [mas/yr]'); ax.legend(fontsize=7, markerscale=2, loc='lower left')
    ax.set_title(f'(c) VPD: linking motions (median sigma {np.median(mv.spm):.1f} mas/yr; bookkeeping, not science PMs)', fontsize=9)
    ax = axs[1, 1]; gv = mv[mv.source_id.notna()]; gq = G.reindex(gv.source_id.astype(np.int64).values); ok = (gq.sol.values == 5) & (gv.spm.values < 3)
    for comp, c, lab in (('pmx', '#3b7dd8', 'alpha*'), ('pmy', '#c0392b', 'delta')):
        gpm = gq.pmra.values if comp == 'pmx' else gq.pmdec.values
        d = gv[comp].values[ok] - gpm[ok]; ax.scatter(gpm[ok], gv[comp].values[ok], s=3, c=c, alpha=0.5, label=f'{lab}: median diff {np.median(d):+.2f}, robust sd {1.4826 * np.median(np.abs(d - np.median(d))):.2f} mas/yr')
    ax.plot([-30, 30], [-30, 30], 'k-', lw=0.8); ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlabel('Gaia DR3 PM [mas/yr]'); ax.set_ylabel('linking PM [mas/yr]'); ax.legend(fontsize=7, loc='upper left')
    ax.set_title(f'(d) vs Gaia, {int(ok.sum()):,} 5p stars (not independent: positions are Gaia-calibrated)', fontsize=9)
    fig.suptitle(f'{f.replace("_", " ")}: CMD / VPD from the 11-06 cross-survey links ({" + ".join(svs)})', fontsize=12)
    fig.tight_layout(); out = CM.ROOT / 'figures' / f'fig_cmd_vpd_{f}{__import__("os").environ.get("GXY_FIG_SUFFIX", "")}.png'; fig.savefig(out, dpi=120); print(out)


if __name__ == '__main__':
    for f in sys.argv[1:]: main(f)
