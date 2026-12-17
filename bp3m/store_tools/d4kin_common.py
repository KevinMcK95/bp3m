"""12-16 store5: vendored from pop_fit_review/dr4_online/systematics_dr4/count_n10_dr4.py (the parts the d4kin builder uses: R10,
CHORD, NS12, uvec, load), reading through bp3m's own gaia_dr4_local instead of the pop_fit src_5ba5d2c copy.  No path is set
here: the local Gaia DR4 archive comes ONLY from the caller's GAIA_DR4_ROOT (--gaia_data_path); unset -> the builder refuses."""
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bp3m.gaia_dr4_local import gaia_dr4_local as G4

R10 = 10.0 / 3600; CHORD = 2 * np.sin(np.radians(R10) / 2)
NS12 = 2 ** 12


def uvec(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def load(table, reg):
    cols = ['source_id', 'ra', 'dec'] + (['astro_pipeline', 'astrometric_params', 'quality_flag'] if table == 'all_source_astrometry' else [])
    parts = []
    for f in G4.files_in_regions(table, [reg]):
        t = pq.read_table(f, columns=cols)
        if table == 'all_source_astrometry':
            t = t.filter(pc.and_(pc.and_(pc.equal(t['astro_pipeline'], 3), pc.equal(t['astrometric_params'], 95)), pc.equal(t['quality_flag'], 0)))
        parts.append(np.column_stack([t['source_id'].to_numpy().astype(np.int64).view(np.float64), t['ra'].to_numpy(), t['dec'].to_numpy()]))
    a = np.concatenate(parts) if parts else np.zeros((0, 3))
    return a[:, 0].view(np.int64), a[:, 1], a[:, 2]
