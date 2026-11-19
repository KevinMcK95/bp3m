"""Input switch for the GD-1 talk figures (11-02): GD1_TALK_INPUT selects the catalogue the figures are drawn from; the figure
code is unchanged.
  v3ps1   (default) full/strips_v3ps1 build (CFHT v3 per-detection errors + SDSS + PS1 season normal points), p0 selection arm
          (no PS1 colours): full/select_final_v3ps1.  Output suffix _v3ps1.
  v3ps1p2 same build, arm p2 (PS1 colours, own-error half-widths, one joint PS1 chi^2 test): full/select_final_v3ps1_ps1p2.  Suffix _v3ps1p2.
  v4ps1   (11-03) full/strips_v4ps1 build = the v3ps1 chain with every Gaia calibrator propagated in full 5D (PM + L21-corrected
          parallax, full covariance; full/V4_STATUS.md, LAB_drafts/gd1_v4_5d_1102.md), p0 arm: full/select_final_v4ps1.  Suffix _v4ps1.
  r1      release/r1/gd1_megacam_r1.parquet (v2p build, select_final_v2p): the 11-02 r1 figures, no suffix.
candidates(tag) -> DataFrame with the release-r1 column names the figures use: ra, dec, gaia_id, gaia_astrometric_params_solved,
phi1, sel_dphi2, sel_r0, sel_member (one row per production candidate = tboxe + tol1u with the all-star loci, |dphi2| < 3).
For the v3ps1 arms the selection columns come from pm_rows.parquet and the Gaia columns from the strips (exact (ra, dec) match;
every candidate must match exactly once, and the member count must equal the selection's members.csv)."""
import os, numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq
from pathlib import Path
from gd1_common import GD1_DIR as G   # $GROUND_WORK_ROOT/cfht_sextractor/gd1
G = Path(G); O = G / 'full'
INPUTS = {'r1': dict(sel='select_final_v2p', release=G / 'release/r1/gd1_megacam_r1.parquet', sfx='', n=(7520, 2296), label='release r1'),
          'v3ps1': dict(sel='select_final_v3ps1', strips='strips_v3ps1', sfx='_v3ps1', label='v3ps1 build, p0 arm'),
          'v3ps1p2': dict(sel='select_final_v3ps1_ps1p2', strips='strips_v3ps1', sfx='_v3ps1p2', label='v3ps1 build, p2 arm'),
          'v4ps1': dict(sel='select_final_v4ps1', strips='strips_v4ps1', sfx='_v4ps1', label='v4ps1 build (5D Gaia), p0 arm')}
TAG = os.environ.get('GD1_TALK_INPUT', 'v3ps1')
if TAG not in INPUTS: raise ValueError(f'GD1_TALK_INPUT={TAG}: one of {list(INPUTS)}')
CFG = INPUTS[TAG]; SEL_DIR = O / CFG['sel']; SFX = CFG['sfx']

def candidates(tag=TAG):
    c = INPUTS[tag]
    if 'release' in c:
        cols = ['ra', 'dec', 'gaia_id', 'gaia_astrometric_params_solved', 'phi1', 'sel_dphi2', 'sel_r0', 'sel_member']
        C = ds.dataset(c['release']).to_table(columns=cols, filter=ds.field('sel_candidate')).to_pandas()
        assert (len(C), int(C.sel_member.sum())) == c['n'], (len(C), C.sel_member.sum())      # = summary_r1.json
        return C
    S_ = O / c['sel']
    R = pd.read_parquet(S_ / 'pm_rows.parquet', columns=['ra', 'dec', 'phi1', 'd2', 'rr', 'on', 'sky', 'pm_tboxe', 'p_tol1u_all'])
    C = R[R.pm_tboxe & R.p_tol1u_all & R.sky].reset_index(drop=True)            # = gd1_final_maps.py candidates_sky (production arm)
    if C.duplicated(['ra', 'dec']).any(): raise RuntimeError('candidates: duplicate (ra, dec) keys')
    C = C.rename(columns={'d2': 'sel_dphi2', 'rr': 'sel_r0'}); C['sel_member'] = C.on.astype(bool)
    key = C[['ra', 'dec']]; J = []
    for f in sorted((O / c['strips']).glob('strip_*.parquet')):
        have = set(pq.ParquetFile(f).schema.names)
        if not {'gaia_id', 'gaia_astrometric_params_solved'} <= have: raise RuntimeError(f'{f.name}: Gaia columns missing')
        d = pd.read_parquet(f, columns=['ra', 'dec', 'gaia_id', 'gaia_astrometric_params_solved'])
        J.append(d.merge(key, on=['ra', 'dec'], how='inner'))
    J = pd.concat(J, ignore_index=True)
    if J.duplicated(['ra', 'dec']).any(): raise RuntimeError('a candidate matched more than one strip row')
    C = C.merge(J, on=['ra', 'dec'], how='left', validate='one_to_one')
    if C.gaia_id.isna().any(): raise RuntimeError(f'{int(C.gaia_id.isna().sum())} candidates not found in the strips')
    nm = len(pd.read_csv(S_ / 'members.csv', usecols=['ra']))
    if int(C.sel_member.sum()) != nm: raise RuntimeError(f'members {int(C.sel_member.sum())} vs members.csv {nm}')
    return C[['ra', 'dec', 'gaia_id', 'gaia_astrometric_params_solved', 'phi1', 'sel_dphi2', 'sel_r0', 'sel_member']]
