#!/usr/bin/env python3
"""11-02 diag (user: faint GD-1 stars / spur / gaps / width): per-star table of every point source with |dphi2| < 3 in the
v3ps1 build, with the production prep() (gd1_full_splithalf.py preamble executed verbatim up to pass 1, GD1_CONFIG=final,
GD1_BUILD=v3ps1, GD1_PS1_PHOT=0; nothing written by it) plus the per-star coverage columns of the strips.
Outputs full/diag_faint_track_1102/stars/strip_*.parquet, fp_cells.parquet (cell counts of PM sources, as pass 1 FP), hp.npy (the
pass-1 r0 x sigma histogram -> MEDPM).  Read-only on every existing output."""
import os, sys, glob, numpy as np, pandas as pd
from pathlib import Path
FT_BUILD = os.environ.get('GD1_FT_BUILD', 'v3ps1')     # 11-03: build setting, same mapping as gd1_faint_track_lib.FT_BUILDS
FT_DIAG = {'v3ps1': 'diag_faint_track_1102', 'v4ps1': 'diag_faint_track_v4ps1'}[FT_BUILD]
os.environ.update(GD1_CONFIG='final', GD1_BUILD=FT_BUILD, GD1_PS1_PHOT='0'); os.environ.pop('GD1_SMOKE', None)
SCR = Path(__file__).resolve().parent; src = open(SCR / 'gd1_full_splithalf.py').read()
pre = src.split('# ---------- pass 1')[0]
sys.argv = [str(SCR / 'gd1_full_splithalf.py')]; g = {'__file__': str(SCR / 'gd1_full_splithalf.py'), '__name__': 'gd1_prep'}
exec(compile(pre, 'gd1_full_splithalf_preamble', 'exec'), g)
EXTRA = ['n_season_cfht', 'span_cfht', 'n_det_sdss', 'n_det_ps1', 'n_det_early', 'n_det_mid', 'n_det_cfis', 'n_det_r', 'n_det_i',
         'pm_src', 'n_season', 'epoch_first', 'epoch_last']
g['COLS'] += [c for c in EXTRA if c not in g['COLS']]
OUT = g['O'] / FT_DIAG; (OUT / 'stars').mkdir(parents=True, exist_ok=True)
RB = np.arange(16, 24.6, 0.25); PB = np.logspace(-3, np.log10(g['SIGMAX']), 901);   # = pass 1
HP = np.zeros((len(RB) - 1, len(PB) - 1)); FPC = []
EB = np.logspace(-4, np.log10(0.3), 901); H = {k: np.zeros((len(RB) - 1, len(EB) - 1)) for k in g['KS']}   # = pass 1 colour-error histograms (medsig)
strips = sorted(glob.glob(str(g['O'] / f'strips_{FT_BUILD}/strip_*.parquet'))); assert len(strips) == 76, len(strips)
keep = ['ra', 'dec', 'phi1', 'd2', 'cell1', 'cell2', 'b5', 'rr', 'sig', 'dmu1', 'dmu2', 'plx_ok', 'pm_tbox', 'gaia_id',
        'gaia_astrometric_params_solved', 'gaia_phot_g_mean_mag', 'span', 'ls_r0', 'ls_g0'] + EXTRA
for i, f in enumerate(strips):
    d = g['prep'](f)
    FPC.append(d[d.sig.notna() & d.pmra.notna()].groupby(['cell1', 'cell2']).size())
    for k in g['KS']:
        mk = np.isfinite(d[f'{k}_e']); H[k] += np.histogram2d(d.rr[mk], d[f'{k}_e'][mk], bins=[RB, EB])[0]
    m = d.sig < g['SIGMAX']; HP += np.histogram2d(d.rr[m], d.sig[m], bins=[RB, PB])[0]
    # per-axis PM errors in the GD-1 frame of the PM prep() used (CFHT combined vs Gaia; v3: unit PM scale)
    to_gd1 = g['to_gd1']
    C = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
    Cc = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values, C)[4]
    ge, gd_, gcr = d.gaia_pmra_error, d.gaia_pmdec_error, d.gaia_pmra_pmdec_corr
    Cg = np.stack([np.stack([ge ** 2, gcr * ge * gd_], -1), np.stack([gcr * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, gmu1, _, Cgg = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values, d.gaia_pmdec.values, Cg)
    csig = np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2); gsig = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
    gok = ((d.gaia_id > 0) & (d.gaia_astrometric_params_solved >= 31) & (d.gaia_ruwe < 1.4) & np.isfinite(gmu1)).values
    useg = gok & (gsig < np.where(np.isfinite(csig), csig, np.inf))
    d['useg'] = useg; d['s1'] = np.where(useg, np.sqrt(Cgg[:, 0, 0]), np.sqrt(Cc[:, 0, 0])); d['s2'] = np.where(useg, np.sqrt(Cgg[:, 1, 1]), np.sqrt(Cc[:, 1, 1]))
    d['r12'] = np.where(useg, Cgg[:, 0, 1], Cc[:, 0, 1]) / (d.s1 * d.s2)
    chk = np.where(useg, gsig, csig); ok = np.isfinite(d.sig.values)
    assert np.allclose(chk[ok], d.sig.values[ok], rtol=1e-6, atol=1e-9), 'per-axis PM error reconstruction != prep sig'
    s = d[np.abs(d.d2) < 3.0][keep + ['useg', 's1', 's2', 'r12', 'Mr', 'half'] + [f'{k}{x}' for k in g['KS'] for x in ('', '_e', '_s')]].copy()
    for c in s.columns:
        if s[c].dtype == np.float64 and c not in ('ra', 'dec', 'phi1', 'd2'): s[c] = s[c].astype(np.float32)
    s['gaia_id'] = s.gaia_id.fillna(-1).astype(np.int64)
    s.to_parquet(OUT / 'stars' / Path(f).name, index=False)
    print(f'[{i + 1}/{len(strips)}] {Path(f).name}: {len(d)} point sources, {len(s)} in |dphi2| < 3, sig<2.5 {int((s.sig < 2.5).sum())}', flush=True)
pd.concat(FPC).groupby(level=[0, 1]).sum().rename('n').reset_index().to_parquet(OUT / 'fp_cells.parquet', index=False)
np.save(OUT / 'hp.npy', HP); np.savez(OUT / 'h_colour_err.npz', **H); print('done', flush=True)
