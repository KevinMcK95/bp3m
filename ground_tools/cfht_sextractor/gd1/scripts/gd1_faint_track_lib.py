"""11-02 diag (gd1_faint_track_*): the production selection functions of gd1_full_splithalf.py (GD1_CONFIG=final, GD1_BUILD=v3ps1,
GD1_PS1_PHOT=0) WITHOUT running its passes.  The script's preamble and its locus-function section are executed verbatim from the
file; the pass-1 statistics they need (median colour errors MED, median PM error MEDPM, footprint FP) come from the diag
extraction (gd1_faint_track_extract.py: the same prep() over the same 76 strips), and the loci from select_final_v3ps1/loci.json.
validate() checks pm_tboxe and p_tol1u_{all,A,B} against select_final_v3ps1/pm_rows.parquet.
11-03 (user: "yes, regenerate gd1 figures" on the v4ps1 = full 5D Gaia propagation build): the build is a setting, GD1_FT_BUILD
(default v3ps1 = everything above, unchanged); v4ps1 -> strips_v4ps1, select_final_v4ps1, outputs full/diag_faint_track_v4ps1/,
analysis figure names with _v4ps1 in place of _v3ps1 (FIGSFX) and a _v4ps1 suffix on the formerly unsuffixed ones (PSFX)."""
import os, sys, json, numpy as np, pandas as pd
from pathlib import Path
FT_BUILD = os.environ.get('GD1_FT_BUILD', 'v3ps1')
FT_BUILDS = {'v3ps1': dict(diag='diag_faint_track_1102', psfx=''), 'v4ps1': dict(diag='diag_faint_track_v4ps1', psfx='_v4ps1')}
if FT_BUILD not in FT_BUILDS: raise ValueError(f'GD1_FT_BUILD={FT_BUILD}: one of {list(FT_BUILDS)}')
STRIPS = f'strips_{FT_BUILD}'; FIGSFX = f'_{FT_BUILD}'; PSFX = FT_BUILDS[FT_BUILD]['psfx']
os.environ.update(GD1_CONFIG='final', GD1_BUILD=FT_BUILD, GD1_PS1_PHOT='0'); os.environ.pop('GD1_SMOKE', None)
SCR = Path(__file__).resolve().parent; SRC = open(SCR / 'gd1_full_splithalf.py').read()
G = {'__file__': str(SCR / 'gd1_full_splithalf.py'), '__name__': 'gd1_prep'}
_argv = sys.argv; sys.argv = [G['__file__']]
exec(compile(SRC.split('# ---------- pass 1')[0], 'splithalf_preamble', 'exec'), G)
sys.argv = _argv
DIAG = G['O'] / FT_BUILDS[FT_BUILD]['diag']; SEL = G['O'] / f'select_final_{FT_BUILD}'
np_ = np
G['RB'] = RB = np.arange(16, 24.6, 0.25); G['RC'] = RC = 0.5 * (RB[:-1] + RB[1:]); G['EB'] = EB = np.logspace(-4, np.log10(0.3), 901)
G['PB'] = PB = np.logspace(-3, np.log10(G['SIGMAX']), 901)
def hist_median(h, edges):   # verbatim from pass 1
    c = np.sqrt(edges[:-1] * edges[1:]); cs = np.cumsum(h, 1); n = cs[:, -1]; j = np.argmax(cs >= 0.5 * n[:, None], 1); return np.where(n >= 20, c[j], np.nan)
def interp_med(med, r):
    g = np.isfinite(med); return np.interp(r, RC[g], med[g]) if g.sum() >= 2 else np.full(np.shape(r), np.nan)
HC = np.load(DIAG / 'h_colour_err.npz'); G['MED'] = MED = {k: hist_median(HC[k], EB) for k in G['KS']}
G['MEDPM'] = MEDPM = hist_median(np.load(DIAG / 'hp.npy'), PB)
G['hist_median'], G['interp_med'] = hist_median, interp_med
G['medsig'] = lambda k, r: interp_med(MED[k], r)
fpc = pd.read_parquet(DIAG / 'fp_cells.parquet'); fpc = fpc.groupby(['cell1', 'cell2']).n.sum()
FP = set(fpc[fpc >= 3].index); G['FP'] = FP
FPKEY = set(int(a) * 100000 + int(b) for a, b in FP)
def in_fp(c1, c2): return np.isin(np.asarray(c1, np.int64) * 100000 + np.asarray(c2, np.int64), np.fromiter(FPKEY, np.int64))
loc = SRC.split('# ---------- loci')[1].split('LOCI = {')[0]
exec(compile('# ---------- loci' + loc, 'splithalf_loci', 'exec'), G)
LJ = json.load(open(SEL / 'loci.json'))
def load_loci(v):
    L = dict(offs={}, sint={k: 0.0 for k in G['KS']}, n_train=LJ[v]['_n_train'])
    for key, o in LJ[v].items():
        if key.startswith('_'): continue
        k, sv = key.split('|'); L['offs'][(k, sv)] = dict(poly=o['poly'], lo=o['lo'], hi=o['hi'], bins=o['bins']); L['sint'][k] = o['s_int']
    return L
LOCI = {v: load_loci(v) for v in ('all', 'A', 'B')}
HW_PM, NSIG_PM, SIGMAX = np.array(G['HW_PM']), G['NSIG_PM'], G['SIGMAX']
def hw_pm(rr):
    hw = np.maximum.outer(NSIG_PM * interp_med(MEDPM, np.asarray(rr, float)), HW_PM); return np.where(np.isfinite(hw), hw, HW_PM)
def tboxe(dmu1, dmu2, sig, plx_ok, rr):
    hw = hw_pm(rr); return (np.abs(dmu1) < hw[:, 0]) & (np.abs(dmu2) < hw[:, 1]) & (sig < SIGMAX) & plx_ok
phot_flags = G['phot_flags']; KS = G['KS']; iso_ms = G['iso_ms']; off_at = G['off_at']; MR_LO = G['MR_LO']
TR = json.load(open(G['O'] / 'gd1_track_full.json')); PHI2 = np.array(TR['phi2_poly']); DMP = np.array(TR['dm_poly'])
MBE = np.array([16, 18, 19, 20, 20.5, 21, 21.5, 22, 23, 24.5])
def mbin(rr): return np.clip(np.digitize(rr, MBE) - 1, 0, len(MBE) - 2)
SPUR = dict(p1=(-36, -24), d2=(0.4, 2.0))     # production background mask
def dedup_keys(df, what, tol=1e-4):
    """11-03 (v4ps1): a source exactly on a strip boundary is in both strips with the same PM (v4ps1: (168.965484, 53.215912) at
    phi1 -18.000013, sigma 2.39, a control star; v3ps1's one boundary duplicate has sigma 15 and never reaches these tables).  Production
    (gd1_full_splithalf pass 1) counts both rows, so the per-star tables keep both; a right-hand per-strip table joined on (ra, dec) is
    reduced to one row per key after checking that the copies agree (numeric |max - min| <= tol, others equal).  No-op without duplicates."""
    d = df.duplicated(['ra', 'dec'], keep=False)
    if not d.any(): return df
    X = df[d]; gb = X.groupby(['ra', 'dec'])
    for c in X.columns.drop(['ra', 'dec']):
        if pd.api.types.is_bool_dtype(X[c]) or not pd.api.types.is_numeric_dtype(X[c]): bad = (gb[c].nunique(dropna=False) > 1).any()
        else: bad = ((gb[c].max() - gb[c].min()).abs() > tol).any()
        if bad: raise RuntimeError(f'{what}: duplicate (ra, dec) rows disagree in {c}')
    print(f'dedup_keys {what}: {int(d.sum())} rows -> {X[["ra", "dec"]].drop_duplicates().shape[0]} keys (strip-boundary duplicates; copies agree)', flush=True)
    return df.drop_duplicates(['ra', 'dec']).reset_index(drop=True)
def spur_mask(p1, d2, box=SPUR): return (p1 >= box['p1'][0]) & (p1 <= box['p1'][1]) & (d2 >= box['d2'][0]) & (d2 <= box['d2'][1])
