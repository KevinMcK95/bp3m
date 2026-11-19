"""11-02 diagnosis: why the PS1 colours (GD1_PS1_PHOT=1, select_final_v3ps1_ps1p) lower the photometric efficiency at
unchanged purity.  Read-only on the selection outputs; re-reads the v3ps1 strips once for (i) the median colour error per
r_0 bin exactly as gd1_full_splithalf.py pass 1 builds it (the half-width uses medsig(r_0), not the star's own error) and
(ii) the raw PS1 columns (match, PSF-Kron, per-band err, E(B-V)) of the scored rows.
Scoring = the selection script's ex() with the area normalisation (k_area per (5-deg phi1, r_0) bin, bins with >= 10 control
stars on and off): checked against scores.csv before anything else.
Outputs full/diag_ps1_colours_1102/ (diag.json, csv tables, figures)."""
import sys, glob, json, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import pyarrow.parquet as pq
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; P1 = O / 'select_final_v3ps1_ps1p'; P0 = O / 'select_final_v3ps1'
OUT = O / 'diag_ps1_colours_1102'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import RCOEF
TR = json.load(open(O / 'gd1_track_full.json')); P1RANGE = TR['phi1_range']
W0, NSIG, MBE, CTRL_MIN = 0.06, 3.0, np.array([16, 18, 19, 20, 20.5, 21, 21.5, 22, 23, 24.5]), 10
R_PS = dict(g=3.172, r=2.271, i=1.682, z=1.322, y=1.087)
PSK = ['ps_gr', 'ps_ri', 'ps_iz', 'ps_zy']; BANDS = {'ps_gr': 'gr', 'ps_ri': 'ri', 'ps_iz': 'iz', 'ps_zy': 'zy'}

# ---------- isochrones (copied from gd1_full_splithalf.py, PS1 arm)
def read_iso(system, fe, age_log=10.10):
    f = glob.glob(str(G / f'isochrones/MIST_v1.2_vvcrit0.4_{system}/MIST_v1.2_feh_{fe}_*.iso.cmd'))
    if not f: raise FileNotFoundError(f'MIST {system} {fe} missing')
    names = None; rows = []
    for line in open(f[0]):
        if line.startswith('# EEP'): names = line[1:].split()
        elif line.startswith('#') or not line.strip(): continue
        else: rows.append(line.split())
    d = pd.DataFrame(np.array(rows, float), columns=names); a = d.log10_isochrone_age_yr.values
    return d[np.isclose(a, a[np.argmin(np.abs(a - age_log))]) & (d.phase <= 2)].set_index('EEP')
VEGA_AB = dict(WISE_W1=2.699, WISE_W2=3.339)
parts = [read_iso(s, 'm2.00') for s in ('CFHTugriz', 'DECam', 'SDSSugriz', 'UBVRIplus', 'WISE', 'PanSTARRS')]
keep = [['CFHT_u', 'CFHT_g', 'CFHT_r', 'CFHT_i_new', 'CFHT_i_old', 'CFHT_z', 'phase'], ['DECam_g', 'DECam_r', 'DECam_i', 'DECam_z'],
        ['SDSS_u', 'SDSS_g', 'SDSS_r', 'SDSS_i', 'SDSS_z'], ['Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3'], ['WISE_W1', 'WISE_W2'], ['PS_g', 'PS_r', 'PS_i', 'PS_z', 'PS_y']]
J = parts[0][keep[0]]
for p, k in zip(parts[1:], keep[1:]): J = J.join(p[k], how='inner')
ISO = J.sort_index().reset_index()
COLS_ISO = dict(ls_gr=('DECam_g', 'DECam_r'), ls_rz=('DECam_r', 'DECam_z'), ls_ri=('DECam_r', 'DECam_i'), ls_iz=('DECam_i', 'DECam_z'),
                sd_ug=('SDSS_u', 'SDSS_g'), sd_gr=('SDSS_g', 'SDSS_r'), sd_ri=('SDSS_r', 'SDSS_i'), ga_bprp=('Gaia_BP_EDR3', 'Gaia_RP_EDR3'),
                ps_gr=('PS_g', 'PS_r'), ps_ri=('PS_r', 'PS_i'), ps_iz=('PS_i', 'PS_z'), ps_zy=('PS_z', 'PS_y'))
KS = list(COLS_ISO)
MREF = ISO.CFHT_r.values; C0 = (ISO.CFHT_g - ISO.CFHT_r).values; KTO = int(np.argmin(C0)); MS = slice(0, KTO + 1)
OMS = np.argsort(MREF[MS]); MR_LO = float(np.nanmin(MREF[MS])) + 0.1
def iso_ms(k, Mr):
    a, b = COLS_ISO[k]; c = (ISO[a] - ISO[b]).values[MS]; return np.interp(Mr, MREF[MS][OMS], c[OMS], left=np.nan, right=np.nan)
LJ = json.load(open(P1 / 'loci.json'))
def off_at(v, k, sv, Mr):
    o = LJ[v].get(f'{k}|{sv}')
    return np.full(np.shape(Mr), np.nan) if o is None else np.polyval(o['poly'], np.clip(Mr, o['lo'], o['hi']))
sint = lambda v, k: LJ[v][f'{k}|all']['s_int'] if f'{k}|all' in LJ[v] else next(o['s_int'] for kk, o in LJ[v].items() if kk.startswith(k + '|'))

# ---------- scored rows + area-normalised excess (as the selection script)
R = pd.read_parquet(P1 / 'pm_rows.parquet'); R = R[R.on | R.off].reset_index(drop=True)
BK = pd.read_csv(P1 / 'background_k.csv').set_index(['b5', 'mb']); CTok = BK[(BK.c_on >= CTRL_MIN) & (BK.c_off >= CTRL_MIN) & BK.k_area.notna()]
R['mb'] = np.clip(np.digitize(R.rr.values, MBE) - 1, 0, len(MBE) - 2)
good = pd.MultiIndex.from_arrays([R.b5.values, R.mb.values]).isin(CTok.index); R = R[good].reset_index(drop=True)
BI = pd.MultiIndex.from_arrays([R.b5.values, R.mb.values]).map({kk: i for i, kk in enumerate(CTok.index)}).values.astype(int); NB = len(CTok)
Kb = CTok.k_area.values; ONR = R.on.values; isA = (R.half == 'A').values
def ex(m):
    m = np.asarray(m, bool); n = int((m & ONR).sum()); o = np.bincount(BI[m & ~ONR], minlength=NB); return n - Kb @ o, np.sqrt(n + (Kb ** 2) @ o), n
W = np.where(ONR, 1.0, -Kb[BI])     # per-row background-subtraction weight
T1 = pd.read_csv(P1 / 'scores.csv'); s = T1[(T1.norm == 'area') & (T1.pm == 'tbox') & (T1.phot == 'all') & (T1.subset == 'all') & (T1.score == 'heldout')].iloc[0]
E, sE, n = ex(R.pm_tbox & R.p_all_held); assert abs(E - s.excess) < 1e-6 and n == s.N_on, (E, s.excess)
print(f'scoring reproduced: held-out tbox/all excess {E:.1f} +- {sE:.1f} (scores.csv {s.excess:.1f}), N_on {n}', flush=True)

# ---------- strip pass: medsig(k, r_0) exactly as pass 1, raw PS1 columns of the scored rows
RB = np.arange(16, 24.6, 0.25); RC = 0.5 * (RB[:-1] + RB[1:]); EB = np.logspace(-4, np.log10(0.3), 901)
H = {k: np.zeros((len(RC), len(EB) - 1)) for k in PSK}
need = ['phi1', 'ra', 'dec', 'r_new', 'r_old', 'spread', 'spreaderr', 'ls_type', 'ls_r0', 'ebv_sfd', 'ps_sep', 'ps_psf_kron_r', 'ps_nDetections',
        'ps_qualityFlag'] + [f'ps_{b}{x}' for b in 'grizy' for x in ('', '_err')]
key = pd.DataFrame(dict(ra=R.ra.values, dec=R.dec.values, row=np.arange(len(R))))
RAW = []
for i, f in enumerate(sorted(glob.glob(str(O / 'strips_v3ps1/strip_*.parquet')))):
    have = set(pq.ParquetFile(f).schema.names); d = pd.read_parquet(f, columns=[c for c in need if c in have])
    for c in need:
        if c not in d: d[c] = np.nan     # as the selection script's prep()
    d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1])]
    e = d.ebv_sfd.values; r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old); rr = np.where(np.isfinite(r_cf), r_cf - RCOEF['r'] * e, d.ls_r0)
    pt = np.where(np.isfinite(d.spread), d.spread - 2 * d.spreaderr < 0.003, d.ls_type.astype(str) == 'PSF'); m0 = pt & (rr >= 16) & (rr <= 24.5)
    d = d[m0]; rr = rr[m0]; pok = d.ps_psf_kron_r.values < 0.05
    for k in PSK:
        a, b = BANDS[k]; ok = pok & (d[f'ps_{a}_err'].values < 0.1) & (d[f'ps_{b}_err'].values < 0.1)
        se = np.hypot(d[f'ps_{a}_err'].values, d[f'ps_{b}_err'].values); ok &= np.isfinite(d[f'ps_{a}'].values - d[f'ps_{b}'].values) & np.isfinite(se) & (se < 0.3)
        H[k] += np.histogram2d(rr[ok], se[ok], bins=[RB, EB])[0]
    j = d.reset_index(drop=True).merge(key, on=['ra', 'dec'], how='inner'); RAW.append(j.drop(columns=['phi1', 'r_new', 'r_old', 'spread', 'spreaderr', 'ls_type', 'ls_r0']))
    print(f'strip pass [{i + 1}] {Path(f).name}: {len(d)} point sources, {len(j)} scored rows', flush=True)
RAW = pd.concat(RAW, ignore_index=True).drop_duplicates('row').set_index('row').reindex(np.arange(len(R)))
assert RAW.ebv_sfd.notna().mean() > 0.999, 'scored rows not matched back to strips'
def hist_median(h, edges):
    c = np.sqrt(edges[:-1] * edges[1:]); cs = np.cumsum(h, 1); n = cs[:, -1]; j = np.argmax(cs >= 0.5 * n[:, None], 1); return np.where(n >= 20, c[j], np.nan)
MED = {k: hist_median(H[k], EB) for k in PSK}
def medsig(k, r):
    g = np.isfinite(MED[k]); return np.interp(r, RC[g], MED[k][g])
pd.DataFrame({'r0': RC} | {k: MED[k] for k in PSK}).to_csv(OUT / 'medsig_ps1.csv', index=False)

# ---------- residuals with the held-out loci; reconstruct the cut and check it against o_*_held
vh = np.where(isA, 'B', 'A'); Mr = R.Mr.values; rr = R.rr.values; ms = Mr >= MR_LO
for k in KS:
    sv = np.asarray(R[f'{k}_s']); o = np.full(len(R), np.nan)
    for v in ('A', 'B'):
        for s_ in np.unique(sv):
            m = (vh == v) & (sv == s_); o[m] = off_at(v, k, s_, Mr[m])
    R[f'res_{k}'] = R[k].values - iso_ms(k, Mr) - o
    R[f'sint_{k}'] = np.where(vh == 'A', sint('A', k), sint('B', k))
for k in PSK:
    R[f'med_{k}'] = medsig(k, rr); hw = np.maximum(W0, NSIG * np.hypot(R[f'med_{k}'], R[f'sint_{k}']))
    R[f'hw_{k}'] = hw; rec = np.abs(R[f'res_{k}']) < hw; m = ms & R[f'h_{k}_held'].values
    agree = float((rec[m] == R[f'o_{k}_held'].values[m]).mean()); print(f'{k}: cut reconstruction agrees on {agree:.4f} of {m.sum()} MS rows', flush=True)
    assert agree > 0.995, f'{k}: reconstruction of the half-width failed'
    R[f'pown_{k}'] = R[f'res_{k}'] / np.hypot(R[f'{k}_e'], R[f'sint_{k}']); R[f'pmed_{k}'] = R[f'res_{k}'] / np.hypot(R[f'med_{k}'], R[f'sint_{k}'])

# ---------- (1) leave-one-out efficiency per PS1 colour vs r_0 (held loci), background subtracted
KSall = [k for k in KS if f'h_{k}_held' in R]
Hh = np.stack([R[f'h_{k}_held'].values for k in KSall], 1); Oh = np.stack([R[f'o_{k}_held'].values for k in KSall], 1); nfail = (Hh & ~Oh).sum(1)
RBIN = [16, 19, 20, 20.5, 21, 21.5, 22, 24.5]; rows = []
for j, k in enumerate(KSall):
    base = R.pm_tbox.values & Hh[:, j] & ((nfail - (Hh[:, j] & ~Oh[:, j])) == 0)
    for lo, hi in zip(RBIN[:-1], RBIN[1:]):
        mb = base & (rr >= lo) & (rr < hi); Eb, _, nb = ex(mb); Ef, sEf, nf = ex(mb & ~Oh[:, j])
        rows.append(dict(colour=k, r_lo=lo, r_hi=hi, N_on=nb, E_base=Eb, E_fail=Ef, sE_fail=sEf, loss=Ef / Eb if Eb > 0 else np.nan))
LOO = pd.DataFrame(rows); LOO.to_csv(OUT / 'loo_by_r0.csv', index=False)
print(LOO[LOO.colour.str.startswith('ps') | LOO.colour.isin(['sd_gr', 'ls_rz'])].round(3).to_string(index=False), flush=True)

# member sample for pulls: on-stream, tbox, passes every other available colour (held loci), MS, the colour present
def mem(k):
    j = KSall.index(k); return R.pm_tbox.values & Hh[:, j] & ((nfail - (Hh[:, j] & ~Oh[:, j])) == 0) & ms
def wstats(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w) / w.sum(); q = lambda p: float(np.interp(p, c, x))
    return q(0.5), 0.7413 * (q(0.75) - q(0.25))
PULL = []
for k in PSK:
    m = mem(k)
    for lo, hi in zip(RBIN[:-1], RBIN[1:]):
        mm = m & (rr >= lo) & (rr < hi) & ONR
        if mm.sum() < 15: continue
        po, pm_ = R[f'pown_{k}'].values[mm], R[f'pmed_{k}'].values[mm]
        rat = (R[f'{k}_e'] / R[f'med_{k}']).values; mf = m & (rr >= lo) & (rr < hi) & ~ONR
        PULL.append(dict(colour=k, r_lo=lo, r_hi=hi, n_on=int(mm.sum()), res_med=float(np.median(R[f'res_{k}'].values[mm])),
                         pull_own_mu=float(np.median(po)), pull_own_sig=float(1.4826 * np.median(np.abs(po - np.median(po)))),
                         pull_med_mu=float(np.median(pm_)), pull_med_sig=float(1.4826 * np.median(np.abs(pm_ - np.median(pm_)))),
                         frac_out_3_own=float((np.abs(po) > 3).mean()), err_ratio_members=float(np.median(rat[mm])),
                         err_ratio_offstream=float(np.median(rat[mf])) if mf.sum() >= 15 else np.nan,
                         hw_med=float(np.median(R[f'hw_{k}'].values[mm]))))
PULL = pd.DataFrame(PULL); PULL.to_csv(OUT / 'pulls_by_r0.csv', index=False); print(PULL.round(3).to_string(index=False), flush=True)

# ---------- (2) correlated failures: shared bands
mm = R.pm_tbox.values & ONR & ms; fz = {k: R[f'h_{k}_held'].values & ~R[f'o_{k}_held'].values for k in PSK}; hz = {k: R[f'h_{k}_held'].values for k in PSK}
corr = {}
for a, b in (('ps_gr', 'ps_ri'), ('ps_ri', 'ps_iz'), ('ps_iz', 'ps_zy'), ('ps_gr', 'ps_iz'), ('ps_gr', 'ps_zy')):
    both = mm & hz[a] & hz[b]; ra_, rb_ = R[f'res_{a}'].values[both], R[f'res_{b}'].values[both]
    # expected correlation from the shared band alone: -sig_shared^2 / sqrt(var_a var_b)
    sh = BANDS[a][1] if BANDS[a][1] == BANDS[b][0] else None
    rho_exp = float(np.median(-RAW[f'ps_{sh}_err'].values[both] ** 2 / (R[f'{a}_e'].values[both] * R[f'{b}_e'].values[both]))) if sh else 0.0
    sp = pd.Series(ra_).corr(pd.Series(rb_), method='spearman')
    pf = float((fz[a] & fz[b] & both).sum() / max(1, (fz[b] & both).sum()))
    corr[f'{a}~{b}'] = dict(n=int(both.sum()), spearman=float(sp), rho_expected_shared_band=rho_exp, p_fail_a_given_fail_b=pf,
                            p_fail_a=float((fz[a] & both).sum() / max(1, both.sum())))
print(json.dumps(corr, indent=1), flush=True)

# ---------- (3) PS1 coverage of on-stream PM members (marginalised when missing) + PSF-Kron
m_on = R.pm_tbox.values & ONR; cov = []
for lo, hi in zip(RBIN[:-1], RBIN[1:]):
    mb = m_on & (rr >= lo) & (rr < hi); Rw = RAW[mb]; n_ = int(mb.sum())
    cov.append(dict(r_lo=lo, r_hi=hi, n_on=n_, ps1_match=float(Rw.ps_g.notna().mean() if n_ else np.nan) if 'ps_g' in Rw else np.nan,
                    matched=float((Rw.ps_sep.notna()).mean()), psfkron_fail=float(((Rw.ps_psf_kron_r >= 0.05) & Rw.ps_sep.notna()).mean()),
                    **{f'has_{k}': float(R[f'h_{k}_held'].values[mb].mean()) for k in PSK}))
COV = pd.DataFrame(cov); COV.to_csv(OUT / 'ps1_coverage_members.csv', index=False); print(COV.round(3).to_string(index=False), flush=True)
# PSF-Kron distribution of on-stream members vs magnitude (does the 0.05 cut remove faint point sources?)
pk = RAW.ps_psf_kron_r.values

# ---------- (4) extinction: residual vs E(B-V) for members (dR = slope / dE)
ext = {}
for k in PSK:
    m = mem(k) & ONR & np.isfinite(R[f'res_{k}'].values); x = RAW.ebv_sfd.values[m]; y = R[f'res_{k}'].values[m]
    A = np.vstack([np.ones(m.sum()), x]).T; w = 1 / (R[f'{k}_e'].values[m] ** 2 + R[f'sint_{k}'].values[m] ** 2)
    cf, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None); cvm = np.linalg.inv((A * w[:, None]).T @ A)
    ext[k] = dict(n=int(m.sum()), ebv_range=[float(np.percentile(x, 5)), float(np.percentile(x, 95))], slope=float(cf[1]), s_slope=float(np.sqrt(cvm[1, 1])),
                  max_effect_mag=float(abs(cf[1]) * (np.percentile(x, 95) - np.percentile(x, 5))))
print(json.dumps(ext, indent=1), flush=True)

# ---------- (5) truncation bias: z-y and i-z residual vs the per-band S/N of the redder band, members
trunc = {}
for k in PSK:
    b = BANDS[k][1]; m = mem(k) & ONR; eb = RAW[f'ps_{b}_err'].values
    rows_ = []
    for lo, hi in ((0, 0.03), (0.03, 0.05), (0.05, 0.07), (0.07, 0.1)):
        mm_ = m & (eb >= lo) & (eb < hi)
        if mm_.sum() >= 15: rows_.append(dict(err_lo=lo, err_hi=hi, n=int(mm_.sum()), res_med=float(np.median(R[f'res_{k}'].values[mm_])),
                                             raw_off_med=float(np.median((R[k] - iso_ms(k, Mr)).values[mm_]))))
    trunc[k] = rows_
print(json.dumps(trunc, indent=1), flush=True)
json.dump(dict(corr=corr, ext=ext, trunc=trunc, MR_LO=MR_LO), open(OUT / 'diag.json', 'w'), indent=1)
R_out = pd.concat([R[['ra', 'dec', 'phi1', 'rr', 'Mr', 'half', 'on', 'off', 'pm_tbox', 'p_all_held', 'p_tol1u_held'] + [f'{x}_{k}' for k in PSK for x in ('res', 'pown', 'pmed', 'med', 'hw', 'sint')]
                     + [f'{k}{x}' for k in PSK for x in ('', '_e')] + [f'{t}_{k}_held' for k in KSall for t in ('h', 'o')] + [f'res_{k}' for k in KS if k not in PSK]],
                   RAW[['ebv_sfd', 'ps_sep', 'ps_psf_kron_r', 'ps_nDetections'] + [f'ps_{b}{x}' for b in 'grizy' for x in ('', '_err')]].reset_index(drop=True)], axis=1)
R_out['w'] = W; R_out['mb'] = R.mb.values; R_out['bi'] = BI; R_out.to_parquet(OUT / 'rows_diag.parquet', index=False)
print('done', flush=True)
