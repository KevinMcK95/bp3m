"""Figures for the 10-26 full-area GD-1 initial analysis (full/select/):
 1 fig_full_coverage.png  per 0.25-deg cell: median CFHT PM baseline, and PM depth = 90th-percentile rr of point sources with
                          scaled sigma_mu < 2.5 mas/yr
 2 fig_full_sky.png       arm d (multi-band phot + best single PM) and arm a (Gaia only) candidates in (phi1, phi2)
 3 fig_full_cmd.png       on-stream arm-d candidates vs area-scaled off-stream in LS (g-r), CFHT (g-r), LS (g-r, r-z), SDSS (u-g)
 4 fig_full_counts.png    background-subtracted on-stream excess and S/N per 5-deg phi1 bin, arms a/b/c/d/p, bright/faint
 5 fig_full_vpd.png       CFHT-PM VPD (relative to the track) of photometric candidates rr >= 21, on vs off stream
Reads full/strips, full/select/*, full/gd1_track_full.json, full/pm_scale.csv."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import RCOEF, load_iso
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; S_ = O / 'select'
TR = json.load(open(O / 'gd1_track_full.json')); P = {k: np.array(TR[k]) for k in ('phi2_poly', 'mu1_poly', 'mu2_poly', 'dm_poly')}
LOC = json.load(open(S_ / 'locus.json')); SC = pd.read_csv(O / 'pm_scale.csv'); CN = pd.read_csv(S_ / 'counts.csv')
X = pd.read_parquet(S_ / 'candidates.parquet'); GA = pd.read_parquet(S_ / 'gaia_only_candidates.parquet')
p1lo, p1hi = TR['phi1_range']
# ---------- 1. coverage / PM depth
rows = []
for f in sorted(glob.glob(str(O / 'strips/strip_*.parquet'))):
    import pyarrow.parquet as pq; want = ['phi1', 'phi2', 'span', 'pm_cxx', 'pm_cyy', 'r_new', 'r_old', 'ebv_sfd', 'spread', 'spreaderr']
    have = set(pq.ParquetFile(f).schema.names); d = pd.read_parquet(f, columns=[c for c in want if c in have])   # strips lack bands they have no frames in
    for c in want:
        if c not in d: d[c] = np.nan
    d = d[np.isfinite(d.pm_cxx) & (d.spread - 2 * d.spreaderr < 0.003)]
    rr = d.r_new.fillna(d.r_old) - RCOEF['r'] * d.ebv_sfd; sc = np.ones(len(d))
    for r in SC.itertuples():
        m = (d.span >= r.span_lo) & (d.span < r.span_hi) & (np.clip(rr, 15, 22.99) >= r.r_lo) & (np.clip(rr, 15, 22.99) < r.r_lo + 1); sc[m.values] = r.scale
    sig = sc * np.sqrt((d.pm_cxx + d.pm_cyy) / 2)
    rows.append(pd.DataFrame(dict(c1=np.floor(d.phi1 / 0.25).astype(int), c2=np.floor(d.phi2 / 0.25).astype(int), span=d.span, rr=np.where(sig < 2.5, rr, np.nan))))
D = pd.concat(rows, ignore_index=True); Q = D.groupby(['c1', 'c2']).agg(span=('span', 'median'), depth=('rr', lambda x: np.nanpercentile(x, 90) if np.isfinite(x).sum() > 20 else np.nan), n=('span', 'size')).reset_index()
fig, ax = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
for a, q, lab, cm, vr in ((ax[0], 'span', 'median CFHT baseline (yr)', 'viridis', (0, 20)), (ax[1], 'depth', 'PM depth: 90th pct r_0 with sigma_mu < 2.5 mas/yr', 'magma', (19, 24))):
    sc_ = a.scatter((Q.c1 + 0.5) * 0.25, (Q.c2 + 0.5) * 0.25, c=Q[q], s=9, marker='s', cmap=cm, vmin=vr[0], vmax=vr[1]); plt.colorbar(sc_, ax=a, pad=0.01, label=lab)
    xx = np.linspace(p1lo, p1hi, 100); a.plot(xx, np.polyval(P['phi2_poly'], xx), 'c-', lw=0.8); a.set_ylabel('phi2 (deg)'); a.set_aspect('equal')
ax[1].set_xlabel('phi1 (deg)'); ax[0].set_title(f'CFHT MegaCam PM coverage ({len(D)} point sources with a PM; 0.25-deg cells)', fontsize=10)
fig.tight_layout(); fig.savefig(O / 'fig_full_coverage.png', dpi=130); plt.close(fig)
# ---------- 2. sky
Xd = X[X.phot_ok & X.pm_d]; fig, ax = plt.subplots(3, 1, figsize=(15, 9.5), sharex=True, layout='constrained')
for a, s, lab in ((ax[0], Xd[Xd.rr < 21], 'arm d, r_0 < 21'), (ax[1], Xd[Xd.rr >= 21], 'arm d, r_0 >= 21 (beyond Gaia)')):
    sc_ = a.scatter(s.phi1, s.phi2, c=s.rr, s=2, cmap='viridis_r', vmin=16, vmax=24.5); a.set_title(f'{lab}: {len(s)} stars', fontsize=9)
a = ax[2]; a.scatter(GA.phi1, GA.phi2, s=2, c='k'); a.set_title(f'arm a (Gaia only): {len(GA)} stars', fontsize=9)
xx = np.linspace(p1lo, p1hi, 200)
for a in ax: a.plot(xx, np.polyval(P['phi2_poly'], xx) + 0.25, 'c-', lw=0.5); a.plot(xx, np.polyval(P['phi2_poly'], xx) - 0.25, 'c-', lw=0.5)
for a in ax: a.set_ylabel('phi2'); a.set_ylim(-3.5, 3.5)
ax[2].set_xlabel('phi1 (deg)'); fig.colorbar(sc_, ax=list(ax), pad=0.01, label='r_0 (arm d)')   # one colour bar for all panels: shared x stays aligned
fig.suptitle('GD-1 candidates in the MegaCam PM footprint (|dphi2| < 3; PM within max(2, 2 sigma) of the Gaia track; multi-band locus chi2 < 95 %)', fontsize=10)
fig.savefig(O / 'fig_full_sky.png', dpi=130, bbox_inches='tight'); plt.close(fig)
# ---------- 3. CMDs (locus curves from the isochrone + offsets at the median DM)
iso = load_iso()[0]; dm0 = float(np.polyval(P['dm_poly'], -35)); kto = int(np.argmin((iso.CFHT_g - iso.CFHT_r).values))
ms = iso.iloc[:kto + 1]; rr_ = ms.CFHT_r.values + dm0
def dl(k, r):
    L = LOC.get(k, {});
    if L.get('poly'): return np.polyval(L['poly'], np.clip(r, *L['range']))
    return np.full(len(r), L.get('const') or 0.0)
cur = dict(ls_gr=(ms.CFHT_g - ms.CFHT_r).values / 0.927, ls_rz=(ms.CFHT_r - ms.CFHT_z).values, cf_gr=(ms.CFHT_g - ms.CFHT_r).values, sd_ug=(ms.CFHT_u - ms.CFHT_g).values)
on = Xd[Xd.on]; off = Xd[Xd.off]
A = CN[(CN.arm == 'd') & (CN.mag == 'all')]; k_ = A.A_on.sum() / max(A.A_off.sum(), 1e-9)
fig, ax = plt.subplots(1, 4, figsize=(19, 6))
for a, k, xl in ((ax[0], 'ls_gr', '(g-r)_0 LS DR10'), (ax[1], 'cf_gr', '(g-r)_0 CFHT'), (ax[2], 'ls_rz', '(r-z)_0 LS DR10')):
    a.scatter(off[k], off.rr, s=2, c='0.7', alpha=min(1, 3 * k_) if k_ > 0 else 0.3, label=f'off-stream (alpha ~ area ratio {k_:.2f})')
    a.scatter(on[k], on.rr, s=5, c='r', label=f'on-stream ({np.isfinite(on[k]).sum()})'); a.plot(cur[k] + dl(k, rr_), rr_, 'b-', lw=1, label=f'locus at DM {dm0:.2f}')
    a.set_xlim(-0.4, 1.6); a.set_ylim(24.6, 15.8); a.set_xlabel(xl); a.set_ylabel('r_0 (CFHT)'); a.legend(fontsize=7, loc='lower left')
a = ax[3]; a.scatter(off.ls_gr, off.sd_ug, s=2, c='0.7'); a.scatter(on.ls_gr, on.sd_ug, s=6, c='r'); a.plot(cur['ls_gr'] + dl('ls_gr', rr_), cur['sd_ug'] + dl('sd_ug', rr_), 'b-')
a.set_xlim(-0.2, 1.2); a.set_ylim(-0.2, 2.6); a.set_xlabel('(g-r)_0 LS'); a.set_ylabel('(u-g)_0 SDSS'); a.set_title('u-g (SDSS, err < 0.2)', fontsize=9)
fig.suptitle('Arm d (multi-band + best single PM): on-stream |dphi2| < 0.25 vs off-stream', fontsize=10); fig.tight_layout(); fig.savefig(O / 'fig_full_cmd.png', dpi=130); plt.close(fig)
# ---------- 4. counts
fig, ax = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True); col = dict(a='k', b='C0', c='C1', d='C3', p='C7')
for arm in 'abcdp':
    for mag, ls in (('all', '-'), ('rr>=21', ':')):
        s = CN[(CN.arm == arm) & (CN.mag == mag)].sort_values('phi1_bin')
        if not len(s) or (arm in 'ab' and mag != 'all'): continue
        ax[0].plot(s.phi1_bin + 2.5, s.excess / s.A_on.clip(1e-9), ls, marker='o', ms=3, c=col[arm], label=f'{arm} {mag}')
        ax[1].plot(s.phi1_bin + 2.5, s.SN, ls, marker='o', ms=3, c=col[arm])
ax[0].set_ylabel('excess per deg2 on-stream'); ax[0].legend(fontsize=7, ncol=4); ax[1].set_ylabel('S/N'); ax[1].set_xlabel('phi1 (deg)'); ax[1].axhline(0, c='k', lw=0.6)
ax[0].set_title('a Gaia only | b phot + Gaia PM | c phot + CFHT PM | d phot + best single PM | p phot only (dotted: r_0 >= 21)', fontsize=9)
fig.tight_layout(); fig.savefig(O / 'fig_full_counts.png', dpi=130); plt.close(fig)
# ---------- 5. VPD for faint photometric candidates (CFHT PM)
F = X[X.phot_ok & (X.rr >= 21) & np.isfinite(X.cmu1) & (X.csig < 2.5)]
t1, t2 = np.polyval(P['mu1_poly'], F.phi1), np.polyval(P['mu2_poly'], F.phi1)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for a, m, lab in ((ax[0], F.on, 'on-stream'), (ax[1], F.off, 'off-stream')):
    a.scatter((F.cmu1 - t1)[m], (F.cmu2 - t2)[m], s=3, c='k', alpha=0.5); a.add_patch(plt.Circle((0, 0), 2, fill=False, color='r'))
    a.set_xlim(-8, 8); a.set_ylim(-8, 8); a.set_xlabel('mu_phi1 - track'); a.set_title(f'{lab}: phot candidates r_0 >= 21 with CFHT sigma < 2.5 ({m.sum()})', fontsize=9)
ax[0].set_ylabel('mu_phi2 - track'); fig.tight_layout(); fig.savefig(O / 'fig_full_vpd.png', dpi=130); plt.close(fig)
print('figures written')
