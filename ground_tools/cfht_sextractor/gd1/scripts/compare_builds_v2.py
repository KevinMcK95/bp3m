"""Paired comparison of PM builds on the SAME held-out Gaia stars (10-28): v1 (full/strips) vs v2 (full/strips_v2), and v2 vs
v2g (full/strips_v2g, g frames as astrometric epochs) on the strips the g arm covers.  Held-out = gaia_fit_half False, 5p/6p,
RUWE < 1.4, excess-noise sig < 2, n_clipped == 0 in both builds.  Per (class, r bin): n, robust rms of mu - mu_Gaia per build,
robust pull sd per build (quoted errors, no pm_scale).  Class = v1 span class for v1-vs-v2; for v2-vs-v2g the v2 span class.
Output calib_sdss/v2test/compare_builds.csv + fig_compare_builds.png."""
import glob, numpy as np, pandas as pd, pyarrow.parquet as pq, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; OUT = G / 'calib_sdss/v2test'
C = ['gaia_id', 'r_new', 'r_old', 'i_new', 'i_old', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'span', 'n_clipped', 'gaia_fit_half', 'gaia_pmra', 'gaia_pmdec',
     'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_astrometric_params_solved', 'gaia_ruwe', 'gaia_astrometric_excess_noise_sig', 'n_det_sdss', 'n_det_g_astrom']
def load(d, strips=None):
    P = []
    for f in sorted(glob.glob(str(O / d / 'strip_*.parquet'))):
        if strips is not None and Path(f).name not in strips: continue
        have = set(pq.ParquetFile(f).schema.names); x = pd.read_parquet(f, columns=[c for c in C if c in have])
        x = x[(x.gaia_id > 0) & np.isfinite(x.pmra) & ~x.gaia_fit_half.astype(bool) & (x.gaia_astrometric_params_solved >= 31) & (x.gaia_ruwe < 1.4)
              & (x.gaia_astrometric_excess_noise_sig < 2) & (x.n_clipped == 0)]
        for c in C:
            if c not in x: x[c] = np.nan
        x['strip'] = Path(f).name; P.append(x)
    M = pd.concat(P, ignore_index=True); M['rmag'] = M.r_new.fillna(M.r_old).fillna(M.i_new).fillna(M.i_old)
    M['da'], M['dd'] = M.pmra - M.gaia_pmra, M.pmdec - M.gaia_pmdec
    M['za'], M['zd'] = M.da / np.sqrt(M.pm_cxx + M.gaia_pmra_error ** 2), M.dd / np.sqrt(M.pm_cyy + M.gaia_pmdec_error ** 2)
    M = M.drop_duplicates('gaia_id', keep=False)        # a Gaia star in two strips' overlap is ambiguous: drop both copies
    return M.set_index('gaia_id')
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) > 4 else np.nan
SPANS = [(0.5, 3), (3, 6), (6, 10), (10, 25)]
def pair(A, B, la, lb, tag):
    J = A.join(B, how='inner', lsuffix='_a', rsuffix='_b'); rows = []
    for s0, s1 in SPANS:
        for r0 in range(15, 22):
            s = J[J.span_a.between(s0, s1, inclusive='left') & J.rmag_a.between(r0, r0 + 1, inclusive='left')]
            if len(s) < 10: continue
            rows.append(dict(cmp=tag, span_lo=s0, r_lo=r0, n=len(s),
                             **{f'rms_{l}': (rs(s[f'da_{k}']) + rs(s[f'dd_{k}'])) / 2 for k, l in (('a', la), ('b', lb))},
                             **{f'pull_{l}': (rs(s[f'za_{k}']) + rs(s[f'zd_{k}'])) / 2 for k, l in (('a', la), ('b', lb))},
                             **{f'pullmed_{l}': (np.median(s[f'za_{k}']) + np.median(s[f'zd_{k}'])) / 2 for k, l in (('a', la), ('b', lb))},
                             **{f'sig_{l}': np.median(np.sqrt((s[f'pm_cxx_{k}'] + s[f'pm_cyy_{k}']) / 2)) for k, l in (('a', la), ('b', lb))}))
    return J, pd.DataFrame(rows)
v1, v2 = load('strips'), load('strips_v2'); J1, R1 = pair(v1, v2, 'v1', 'v2', 'v1_vs_v2')
gs = {Path(f).name for f in glob.glob(str(O / 'strips_v2g/strip_*.parquet'))}
v2s, v2g = load('strips_v2', gs), load('strips_v2g', gs); J2, R2 = pair(v2s, v2g, 'v2', 'v2g', 'v2_vs_v2g')
gpm = J2[J2.n_det_g_astrom_b > 0]; print(f'v2g: {len(J2)} paired held-out stars, {len(gpm)} with >=1 g astrometric detection')
R = pd.concat([R1, R2]); R.to_csv(OUT / 'compare_builds.csv', index=False); pd.set_option('display.width', 250)
print(R1.round(3).to_string(index=False)); print(R2.round(3).to_string(index=False))
for J, la, lb in ((J1, 'v1', 'v2'), (J2, 'v2', 'v2g')):
    for s0 in (0.5, 10):
        s = J[J.span_a.between(s0, {0.5: 3, 10: 25}[s0], inclusive='left') & (J.rmag_a < 21)]
        print(f'{la} vs {lb} span>={s0} r<21: n={len(s)} rms {la} {(rs(s.da_a)+rs(s.dd_a))/2:.3f} {lb} {(rs(s.da_b)+rs(s.dd_b))/2:.3f}; '
              f'pull sd {(rs(s.za_a)+rs(s.zd_a))/2:.3f} / {(rs(s.za_b)+rs(s.zd_b))/2:.3f}; pull med {(np.median(s.za_a)+np.median(s.zd_a))/2:+.3f} / {(np.median(s.za_b)+np.median(s.zd_b))/2:+.3f}')
fig, AX = plt.subplots(2, 2, figsize=(13, 9))
for row, (Rr, la, lb) in zip(AX, ((R1, 'v1', 'v2'), (R2, 'v2', 'v2g'))):
    for k, (s0, s1) in enumerate(SPANS):
        v = Rr[Rr.span_lo == s0]
        if not len(v): continue
        x = v.r_lo + 0.5
        row[0].plot(x, v[f'rms_{la}'], 'o:', color=f'C{k}'); row[0].plot(x, v[f'rms_{lb}'], 'o-', color=f'C{k}', label=f'span {s0}-{s1} yr')
        row[1].plot(x, v[f'pull_{la}'], 'o:', color=f'C{k}'); row[1].plot(x, v[f'pull_{lb}'], 'o-', color=f'C{k}', label=f'span {s0}-{s1} yr')
    row[0].set_yscale('log'); row[0].set_ylabel('robust rms mu - mu_Gaia (mas/yr)'); row[1].set_ylabel('robust pull sd (quoted errors)'); row[1].axhline(1, c='k', lw=0.8)
    for a in row: a.set_xlabel(f'r ({la} span class)'); a.legend(fontsize=7); a.set_title(f'same held-out Gaia stars: {la} dotted, {lb} solid', fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'fig_compare_builds.png', dpi=120); print('written')
