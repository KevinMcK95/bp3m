"""12-02: Gaia DR4 from the local Parquet copy (bp3m/gaia_dr4_local vendored + bp3m/pipeline/download_gaia_dr4_local.py).

Synthetic tests always run; the real-data identity test (local == Heidelberg TAP, every cell of the Leo I raw table and the
candidate tables) runs when the local copy and the Leo I TAP files are present."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

ROOT = '/bootes_raid6/users/kmckinnon/gaia_dr4'
LEO = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results/Leo_I/Gaia_dr4')
STEM = 'Leo_I_ra152.1172_dec+12.3065_w0.7779_h0.7600'
BOX = (152.1172, 12.3065, 0.77787447, 0.76)


def test_vendored_layout_selftest():
    from bp3m.gaia_dr4_local import dr4_layout
    dr4_layout._selftest()


def test_vendored_provenance():
    import hashlib
    import bp3m.gaia_dr4_local as V
    d = Path(V.__file__).parent
    assert hashlib.md5((d / 'dr4_layout.py').read_bytes()).hexdigest() == V.SOURCE_MD5['dr4_layout.py']
    src = (d / 'gaia_dr4_local.py').read_text().replace(
        'from . import dr4_layout   # vendored: package-relative import (the only change)', 'import dr4_layout')
    assert hashlib.md5(src.encode()).hexdigest() == V.SOURCE_MD5['gaia_dr4_local.py']


def test_parse_select_matches_tap_columns():
    import bp3m.pipeline.download_gaia as D
    from bp3m.pipeline.download_gaia_dr4_local import parse_cols
    it = parse_cols(f"{D._DR4_ASTROMETRY_COLS}, {D._DR4_PHOTOMETRY_COLS}, {D._DR4_FLAGS_COLS}, {D._DR4_DSC_COLS}")
    outs = [o for _, _, o in it]
    assert len(outs) == len(set(outs)) == 91
    assert ('a', 'astrometric_params', 'astrometric_params_solved') in it and ('p', 'phot_g_mean_mag', 'gmag') in it
    with pytest.raises(ValueError):
        parse_cols('a.x + 1')


def test_box_mask_wraps_ra():
    from bp3m.pipeline.download_gaia_dr4_local import box_mask
    ra = np.array([359.9, 0.1, 0.3, 359.6, 10.0]); dec = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    assert box_mask(ra, dec, 0.0, 0.0, 0.5, 0.2).tolist() == [True, True, False, False, False]
    assert box_mask(np.array([100.0, 100.0]), np.array([10.09, 10.11]), 100.0, 10.0, 1.0, 0.2).tolist() == [True, False]


def test_to_pandas_tap_forms():
    from bp3m.pipeline.download_gaia_dr4_local import _to_pandas
    t = pa.table({'source_id': pa.array([128, 256], pa.int64()), 'b': pa.array([True, None]), 'i': pa.array([3, None], pa.int32()),
                  'f': pa.array([18.116175, None], pa.float32()), 's': pa.array(['NON_VARIABLE', None])})
    buf = io.StringIO(); _to_pandas(t).to_csv(buf, index=False)
    assert buf.getvalue().splitlines() == ['source_id,b,i,f,s', '128,1,3,18.116175,NON_VARIABLE', '256,,,,']


def test_enabled_needs_root(monkeypatch):
    import bp3m.pipeline.download_gaia_dr4_local as LQ
    monkeypatch.delenv('GAIA_DR4_ROOT', raising=False)
    assert not LQ.enabled()
    with pytest.raises(SystemExit):
        LQ._lib()


_REAL = os.path.isdir(ROOT) and (LEO / f'{STEM}_G0.0_gaia_raw_asa.csv').exists()


@pytest.mark.skipif(not _REAL, reason='local DR4 copy or the Leo I TAP files absent')
def test_local_equals_tap_leo_i(monkeypatch):
    """Every cell of the local Leo I box and candidates equals the Heidelberg TAP download (CSV text)."""
    monkeypatch.setenv('GAIA_DR4_ROOT', ROOT)
    import bp3m.pipeline.download_gaia as D
    import bp3m.pipeline.download_gaia_dr4_local as LQ

    def text(df):
        b = io.StringIO(); df.to_csv(b, index=False); return b.getvalue()
    loc = LQ.query_box(*BOX, 0.0, 22.0, f"{D._DR4_ASTROMETRY_COLS}, {D._DR4_PHOTOMETRY_COLS}, {D._DR4_FLAGS_COLS}, "
                                        f"{D._DR4_DSC_COLS}", mag_col='phot_g_mean_mag')
    assert text(loc.sort_values('source_id').reset_index(drop=True)) == (LEO / f'{STEM}_G0.0_gaia_raw_asa.csv').read_text()
    for kind, cols in (('qso', D._QSO_CANDIDATES_COLS_DR4), ('galaxy', D._GALAXY_CANDIDATES_COLS_DR4)):
        c = LQ.query_candidates_box(kind, *BOX, cols)
        c = D._add_secular_aberration(c, release='dr4'); c['gaia_release'] = 'dr4'
        c = c.sort_values('source_id', kind='mergesort').reset_index(drop=True)
        assert text(c) == (LEO / f'{STEM}_{kind}_candidates.csv').read_text(), kind
