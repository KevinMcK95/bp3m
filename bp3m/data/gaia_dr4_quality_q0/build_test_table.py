"""build_test_table.py -- test table for gaia_dr4_quality.py: every AllSourceAstrometry row (all pipelines) of three cones, joined with
photometry / flags / ApClass / GaiaSource on the local DR4 mirror, + is_qso (Gaia-CRF4 id list) + the expected outputs."""
import os, sys, copy, numpy as np, pandas as pd
sys.dont_write_bytecode = True
H = '/bootes_raid6/users/kmckinnon/bp3m/pop_fit_review/dr4_online/'; D = H + 'bp3m_quality_dr4_1203/'
os.environ.setdefault('GAIA_DR4_ROOT', '/bootes_raid6/users/kmckinnon/gaia_dr4')
sys.path.insert(0, H + 'src/src_unit_1203/dr4_local'); sys.path.insert(0, D)
import gaia_dr4_local as G4, gaia_dr4_quality as Q
IN = ['astro_pipeline', 'astrometric_params', 'quality_flag', 'visibility_periods_used', 'astrometric_sigma5d_max', 'astrometric_gof_al',
      'ipd_frac_multi_peak', 'ipd_gof_harmonic_amplitude', 'phot_g_mean_mag', 'bp_rp', 'phot_g_mean_flux', 'phot_bp_mean_flux',
      'phot_rp_mean_flux', 'phot_proc_flag', 'non_single_star', 'classprob_dsc_combmod_galaxy']
cols = copy.deepcopy(G4.COLS); cols['gaia_source'] = ['source_id', 'phot_proc_flag', 'classprob_dsc_combmod_galaxy']
for n in list(cols): cols[n] = ['source_id'] + [c for c in dict.fromkeys(cols[n]) if c in IN + ['ra', 'dec', 'ruwe']]
crf = np.load(H + 'popfit_data/gaiadr4_crf4_in_crf4_source_ids.npy')
parts = []
for name, ra, dec, r in [('leo_1', 152.1146, 12.3059, 0.30), ('ngc_6121', 245.8968, -26.5258, 0.08), ('highlat_qso', 190.0, 40.0, 1.0)]:
    t, log = G4.cone_joined(ra, dec, r, spec=['all_source_astrometry', 'all_source_photometry', 'all_source_flags', 'gaia_source'], cols=cols)
    d = t.to_pandas(); d.insert(0, 'field', name); d['source_id'] = d.source_id.astype(np.int64)
    print(name, len(d), log['missing_join'], flush=True); parts.append(d)
T = pd.concat(parts, ignore_index=True)
if T.source_id.duplicated().any(): print('note: duplicated source_id rows (several pipelines per source):', int(T.source_id.duplicated().sum()))
T['is_qso'] = np.isin(T.source_id.to_numpy(np.int64), crf)
T = T[(T.field != 'highlat_qso') | T.is_qso | (np.arange(len(T)) % 7 == 0)].reset_index(drop=True)
o = Q.quality_dr4(T, is_qso=T.is_qso.to_numpy())
for k, v in o.items(): T['exp_' + k] = v
T = T[['field', 'source_id', 'ra', 'dec', 'ruwe'] + IN + ['is_qso'] + ['exp_' + k for k in o]]
T.to_parquet(D + 'test_table_q0.parquet', index=False)
print(len(T), 'rows'); print(T.groupby('field').agg(n=('source_id', 'size'), full=('exp_sol', lambda s: (s == 'full').sum()), twop=('exp_sol', lambda s: (s == '2p').sum()),
      twop_flagged=('exp_sol', lambda s: (s == '2p_flagged').sum()), none=('exp_sol', lambda s: (s == 'none').sum()), ref_ok=('exp_ref_ok', 'sum'), astrom_ok=('exp_astrom_ok', 'sum'), clean=('exp_clean', 'sum'), qso=('is_qso', 'sum')))
print(T.exp_reason.value_counts()); print(pd.crosstab(T.exp_sol, T.exp_phot_class))
F = T[T.exp_sol == 'full']; g = F.phot_g_mean_mag
print('quality_flag of astrometric_params 3 rows:', T[(T.astro_pipeline == 3) & (T.astrometric_params == 3)].quality_flag.value_counts().to_dict())
print('2p rows: finite G %.3f, finite bp_rp %.3f, z evaluated %.3f' % tuple(np.isfinite(T[T.exp_sol == '2p'][c]).mean() for c in ['phot_g_mean_mag', 'bp_rp', 'exp_z_cstar']))
for fld in ['leo_1', 'ngc_6121', 'highlat_qso']:
    f = F[(F.field == fld) & ~F.is_qso]
    for lo, hi in [(0, 17), (17, 19), (19, 20), (20, 21.5)]:
        m = f[(f.phot_g_mean_mag >= lo) & (f.phot_g_mean_mag < hi)]
        if len(m): print(f'{fld} G {lo}-{hi}: n {len(m)}, astrom_ok {m.exp_astrom_ok.mean():.3f}, clean {m.exp_clean.mean():.3f}, DR3-style ruwe<=1.4 {(m.ruwe <= 1.4).mean():.3f}, clean & ruwe>1.4 {(m.exp_clean & (m.ruwe > 1.4)).mean():.3f}, ruwe<=1.4 & ~astrom_ok {((m.ruwe <= 1.4) & ~m.exp_astrom_ok).mean():.3f}')
q = F[F.is_qso]; print('QSOs (full):', len(q), 'astrom_ok', q.exp_astrom_ok.mean().round(3), '|z|>5 if stellar C* were applied:', (q.exp_z_cstar.abs() > 5).mean().round(3))
