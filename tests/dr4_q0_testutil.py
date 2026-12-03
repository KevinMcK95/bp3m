"""Test helper (12-03, q0): make a SYNTHETIC Gaia DR4 cone readable under the q0 rule -- fill the q0 cone inputs it lacks with
good-star values and write a matching DR4 input sidecar (what `python -m bp3m.gaia_dr4_inputs backfill` writes from the mirror).
Never used on real data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

GOOD = dict(astro_pipeline=3, quality_flag=0, visibility_periods_used=15, astrometric_sigma5d_max=0.1, astrometric_gof_al=0.0,
            ipd_frac_multi_peak=0, ipd_gof_harmonic_amplitude=0.01, gmag=19.0, bp_rp=1.0, phot_g_mean_flux=np.nan,
            phot_bp_mean_flux=np.nan, phot_rp_mean_flux=np.nan, non_single_star=0, classprob_dsc_combmod_galaxy=0.0,
            in_gaia_source=True)


def q0_ready(cone, phot_proc_flag=7):
    """Rewrite the synthetic cone with every missing q0 input (good-star values; C* not evaluated) and write its sidecar."""
    from bp3m import gaia_dr4_inputs as GI
    cone = Path(cone)
    df = pd.read_csv(cone, dtype={'source_id': np.int64})
    if 'astrometric_params' not in df.columns:
        src = df['astrometric_params_solved'] if 'astrometric_params_solved' in df.columns else \
            pd.Series(np.where(np.isfinite(pd.to_numeric(df.get('pmra', np.nan), errors='coerce')), 95, 3))
        df['astrometric_params'] = np.asarray(src)
    for k, v in GOOD.items():
        if k not in df.columns:
            df[k] = v
    df.to_csv(cone, index=False)
    ex = pd.DataFrame({'source_id': df['source_id'].to_numpy(np.int64)})
    for c in GI.sidecar_columns():
        if c == 'source_id':
            continue
        ex[c] = {'phot_proc_flag': float(phot_proc_flag), 'n10': 0, 'n10_56': 0, 'gaia_crf_source': False}.get(c, np.nan)
    P = GI.sidecar_paths(cone)
    ex.to_parquet(P['extra'], index=False)
    df.iloc[:0].to_parquet(P['2pf'], index=False)
    pd.DataFrame({'source_id': pd.Series([], dtype=np.int64)}).to_parquet(P['nbr'], index=False)
    meta = dict(version=GI.SIDECAR_VERSION, cone=str(cone), cone_md5=GI._hash(cone), manifest=GI.manifest()['version'],
                manifest_sha256=GI.manifest_sha256(), extra_md5=GI._hash(P['extra']), **{'2pf_md5': GI._hash(P['2pf'])},
                nbr_md5=GI._hash(P['nbr']), synthetic_test_sidecar=True)
    P['meta'].write_text(json.dumps(meta))
    return df
