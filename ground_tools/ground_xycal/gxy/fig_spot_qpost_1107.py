"""11-07 cross-survey spot set on the final posterior code: held-out Gaia chi2/2 (parameter-posterior arm) by G bin, per survey and Gaia
model arm (base = v3real3; g4c = v3real4c; g4cfm = v3real4c + field modes; PS1 with the seeing error scale es1).  Bands pooled by n."""
import pandas as pd, numpy as np, glob, re, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from gxy.gt_paths import work_root
H = work_root('ground_xycal'); C = {'(base)': '#2a78d6', '_g4c': '#eb6834', '_g4cfm': '#1baf7a', '_ps1_es1': '#eb6834', '_ps1_es1_g4cfm': '#1baf7a'}; MUT = '#52514e'
GB = ['G0_17', 'G17_18', 'G18_19', 'G19_20', 'G20_21']; lab = ['< 17', '17-18', '18-19', '19-20', '20-21']
rows = []
for f in sorted(glob.glob(str(H / 'errscale' / 'validate_cov_*_h0.csv'))):
    d = pd.read_csv(f); arm = re.sub(r'^validate_cov_(\w+?)_I3E2(.*)_h0\.csv$', r'\2', Path(f).name) or '(base)'
    for _, r in d[d.arm == 'param'].iterrows(): rows.append(dict(survey=r.survey, arm=arm, band=r.band, n=r.n, chi2=r.chi2_half, **{g: r['chi2_half_' + g] for g in GB}))
T = pd.DataFrame(rows); T = T[~((T.survey == 'ps1') & (T.arm == '(base)'))]      # PS1 without the seeing scale (11-06) is not a posterior-fix arm
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, sv, title in zip(ax, ['rubin_g', 'sdss_k1', 'ps1'], ['Rubin DP2 (Aquarius II, NGC 7099)', 'SDSS K=1 (Aqr II, Aqr IV, COSMOS, NGC 6981)', 'PS1 es1 (Aqr II, Aqr IV, NGC 7099)']):
    S = T[T.survey == sv]
    for i, arm in enumerate([x for x in ['(base)', '_g4c', '_g4cfm', '_ps1_es1', '_ps1_es1_g4cfm'] if x in set(S.arm)]):
        A = S[S.arm == arm]; w = A.n.values; y = [np.average(A[g].values, weights=w) for g in GB]; tot = np.average(A.chi2.values, weights=w)
        a.plot(np.arange(5) + 0.06 * (i - 1), y, '-', marker='o', color=C[arm], lw=1.8, ms=6, label=f'{arm.strip("_") or "base (real3)"}: all {tot:.3f}')
    a.axhline(1, color=MUT, lw=1, ls=':'); a.set_xticks(np.arange(5), lab); a.set_xlabel('Gaia G'); a.set_title(title, fontsize=10.5, loc='left'); a.legend(fontsize=8, frameon=False)
    a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.25, lw=0.6)
ax[0].set_ylabel('held-out chi2 / 2 per axis (parameter posterior arm)')
fig.suptitle('Cross-survey spot set, final posterior code (11-07): Gaia model arms', fontsize=11, x=0.01, ha='left'); fig.tight_layout()
fig.savefig(H / 'figures' / 'spot_qpost_1107.png', dpi=130); print(T.groupby(['survey', 'arm']).apply(lambda A: round(np.average(A.chi2, weights=A.n), 4)).to_string())
