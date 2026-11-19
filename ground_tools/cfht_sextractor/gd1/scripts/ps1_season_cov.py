"""PS1 error correlations for the season normal points (10-29 evening; user: collapse PS1 into seasons to keep the uncertainties
honest).  The pilot PM test showed PS1 epochs are not independent (bright held-out-Gaia PM pulls 1.37 -> 1.63 with PS1).
Data: calib_ps1/heldout_residuals.parquet = PS1 detections of the 30 % held-out Gaia stars (never used in any calibration),
residual r = PS1 (calibrated) - Gaia DR3 propagated to the detection epoch.  For every pair of detections of one star in different
exposures, the product r_i r_j (each axis), minus the Gaia propagated-error covariance (approximated by sqrt(g_i g_j): the Gaia error
at 2010-2015 is nearly fully correlated between epochs; 1-3 mas against a 15-20 mas PS1 floor), estimates the covariance shared by
the two detections.  Classes: same night (< 0.5 d; TTI pairs), same season (>= 0.5 d, same observing season), different seasons.
Season = floor(epoch + 0.5) (GD-1 is unobservable around July 1).  Per star G bin: mean shared covariance (mas^2) and the
correlation coefficient in units of the current per-detection error model.
Output calib_ps1/season_cov.csv, fig_season_cov.png.  The build uses C_season(G) (within season) and C_object(G) (across seasons)."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
Q = GD1_DIR / 'calib_ps1'
H = pd.read_parquet(Q / 'heldout_residuals.parquet', columns=['source_id', 'frameID', 'epoch', 'filt', 'm', 'G', 'sig_c', 'vp', 'gxx', 'gyy', 'rx', 'ry', 'point'])
H = H[np.isfinite(H.rx) & np.isfinite(H.ry)].reset_index(drop=True)
A = pd.read_csv(Q / 'apply_summary.csv').set_index('filt')
var = np.zeros(len(H))
for f, r in A.iterrows():
    k = (H.filt == f).values; sc = json.loads(r.mag_scale); c, v = np.array(list(map(float, sc))), np.array(list(sc.values()))
    var[k] = np.interp(H.m.values[k], c, v) ** 2 * (r.a ** 2 * H.sig_c.values[k] ** 2 + r.floor_mas ** 2) + H.vp.values[k]
H['var'] = var; H['season'] = np.floor(H.epoch + 0.5).astype(int)
# one clip: |z| > 5 detections dropped (as the validation)
zx = H.rx / np.sqrt(H['var'] + H.gxx); zy = H.ry / np.sqrt(H['var'] + H.gyy); H = H[(np.abs(zx) < 5) & (np.abs(zy) < 5)].reset_index(drop=True)
GB = [14, 17, 18, 19, 19.5, 20, 20.5, 21]
acc = {}                                           # (class, G bin) -> [sum cov, sum rho, n]
for sid, ix in H.groupby('source_id').indices.items():
    if len(ix) < 2: continue
    d = H.iloc[ix]; i, j = np.triu_indices(len(ix), 1)
    ok = d.frameID.values[i] != d.frameID.values[j]; i, j = i[ok], j[ok]
    if not len(i): continue
    dt = np.abs(d.epoch.values[i] - d.epoch.values[j]) * 365.25; ss = d.season.values[i] == d.season.values[j]
    cls = np.where(dt < 0.5, 'same_night', np.where(ss, 'same_season', 'diff_season'))
    gx = np.sqrt(d.gxx.values[i] * d.gxx.values[j]); gy = np.sqrt(d.gyy.values[i] * d.gyy.values[j])
    cov = 0.5 * ((d.rx.values[i] * d.rx.values[j] - gx) + (d.ry.values[i] * d.ry.values[j] - gy))
    rho = cov / np.sqrt(d['var'].values[i] * d['var'].values[j])
    gb = np.digitize(d.G.values[0], GB) - 1
    w = 1.0 / len(i)                               # each star weighs the same within a class (stars with many detections do not dominate)
    for c_ in ('same_night', 'same_season', 'diff_season'):
        k = cls == c_
        if k.any():
            a = acc.setdefault((c_, gb), [0.0, 0.0, 0.0, 0, []]); a[0] += cov[k].mean(); a[1] += rho[k].mean(); a[2] += 1; a[3] += int(k.sum()); a[4].append(cov[k].mean())
rows = []
for (c_, gb), (sc, sr, ns, npair, per) in sorted(acc.items()):
    if gb < 0 or gb >= len(GB) - 1 or ns < 20: continue
    per = np.array(per)
    rows.append(dict(cls=c_, G_lo=GB[gb], G_hi=GB[gb + 1], n_stars=int(ns), n_pairs=npair, cov_mas2=sc / ns, cov_err=per.std() / np.sqrt(ns),
                     sd_mas=np.sign(sc) * np.sqrt(abs(sc / ns)), rho=sr / ns))
T = pd.DataFrame(rows); T.to_csv(Q / 'season_cov.csv', index=False)
pd.set_option('display.width', 200); print(T.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for i, c_ in enumerate(('same_night', 'same_season', 'diff_season')):
    w = T[T.cls == c_]; x = 0.5 * (w.G_lo + w.G_hi)
    ax[0].errorbar(x, w.cov_mas2, yerr=w.cov_err, fmt='o-', c=f'C{i}', label=c_); ax[1].plot(x, w.rho, 'o-', c=f'C{i}', label=c_)
for a in ax: a.axhline(0, c='k', lw=0.5); a.set_xlabel('Gaia G'); a.legend(fontsize=8)
ax[0].set_ylabel('shared covariance of two PS1 detections (mas^2, per axis)'); ax[1].set_ylabel('correlation (current error model)')
fig.suptitle('PS1 DR2 (recalibrated): error covariance shared by detections of one held-out Gaia star', fontsize=10)
fig.tight_layout(); fig.savefig(Q / 'fig_season_cov.png', dpi=120)
