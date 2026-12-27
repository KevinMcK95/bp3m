"""11-28 fixes2: (1) user decision 8 / audit A13 -- the v2 cross-match projection applies the fitted 8p chip-offset
column exactly as the v1 solver (no longer dropped); (2) --skip_crossmatch records, per image, the cross-match settings
of the reused matches that differ from the run's (WARNING, not an error)."""
import contextlib
import io
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m.pipeline import hst_catalog_crossmatch as HCX          # noqa: E402
from bp3m.astro_utils import build_X_matrices                    # noqa: E402
from bp3m.coords import plane_project_inverse                     # noqa: E402
from bp3m.data_loader_flc import chip_hi_mask                    # noqa: E402
from bp3m.solver import BP3MSolver                                # noqa: E402


def _quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def _v1_sky(x, y, r, meta, name, ra0, dec0, ps, Xo=2048.0, Yo=2048.0, raw_y=None):
    """Sky position of detections through v1's OWN 8p solution: the solver's design (build_X_matrices + the chip columns
    of BP3MSolver._append_chip_cols, upper-chip mask data_loader_flc.chip_hi_mask on the raw y) and the tangent plane."""
    n = len(x); z = np.zeros(n)
    X = build_X_matrices(x - Xo, y - Yo, z, z, z, z, poly_order=1)
    s = types.SimpleNamespace(N_R=8)
    X = BP3MSolver._append_chip_cols(s, X, chip_hi_mask(meta, raw_y if raw_y is not None else y, name))
    p = np.einsum('nij,j->ni', X, r)
    return plane_project_inverse(p[:, 0], p[:, 1], ra0, dec0, ps)


@pytest.mark.parametrize('det', [('ACS', 'WFC', 2048.0), ('WFC3', 'UVIS', 2047.0)])
def test_projection_applies_chip_offset_like_v1(det):
    inst, dname, ysplit = det
    rng = np.random.default_rng(3)
    meta = {'instrument': inst, 'detector': dname}
    n = 400
    x = rng.uniform(10, 4086, n); y = rng.uniform(10, 4086, n)
    th = np.radians(37.0); sc = 1.0002
    r = np.array([sc * np.cos(th), sc * np.sin(th), -sc * np.sin(th), sc * np.cos(th), 0.0, 0.0, 0.08, -0.05])
    ra0, dec0, ps = 150.1, 2.2, 50.0
    ra_v1, dec_v1 = _v1_sky(x, y, r, meta, 'jabc01xyq', ra0, dec0, ps)
    C_r = np.diag(np.r_[np.full(4, 1e-12), 1e-6, 1e-6, 1e-6, 1e-6])
    hi = chip_hi_mask(meta, y, 'jabc01xyq')
    assert 0 < hi.sum() < n and np.array_equal(hi, y > ysplit)
    c = np.full(n, 1e-4)
    ra, dec, sra, sdec, crd = HCX._project_to_radec(x, y, c, c, 0 * c, r, C_r, ra0, dec0, ps, poly_order=1, n_chip=2,
                                                    chip_hi=hi)
    cosd = np.cos(np.radians(dec0))
    d_mas = np.hypot((ra - ra_v1) * cosd, dec - dec_v1) * 3.6e6
    assert d_mas.max() < 1e-6, d_mas.max()                                   # exactly v1's own solution
    # the old projection (chip columns dropped) is off by the chip offset on the upper chip only
    ra_o, dec_o = HCX._project_to_radec(x, y, c, c, 0 * c, r[:6], C_r[:6, :6], ra0, dec0, ps, poly_order=1)[:2]
    d_old = np.hypot((ra_o - ra_v1) * cosd, dec_o - dec_v1) * 3.6e6
    assert d_old[~hi].max() < 1e-6
    assert np.allclose(d_old[hi], np.hypot(0.08, -0.05) * ps, rtol=1e-3)    # |offset| px x scale (mas)
    # the chip covariance enters the projected errors of upper-chip detections only
    s_lo = HCX._project_to_radec(x, y, c, c, 0 * c, r, np.diag(np.r_[np.full(4, 1e-12), 1e-6, 1e-6, 0, 0]),
                                 ra0, dec0, ps, poly_order=1, n_chip=2, chip_hi=hi)[2]
    assert np.allclose(sra[~hi], s_lo[~hi]) and np.all(sra[hi] > s_lo[hi])


def test_projection_split_half_and_single_chip_no_offset():
    r = np.array([1.0, 0, 0, 1, 0, 0, 0.1, 0.1])
    meta = {'instrument': 'ACS', 'detector': 'WFC'}
    assert chip_hi_mask(meta, np.array([3000.0]), 'jx_hi') is None              # split halves: no chip column
    assert chip_hi_mask({'instrument': 'WFC3', 'detector': 'IR'}, np.array([900.0]), 'jx') is None
    x = np.array([100.0, 200.0]); y = np.array([3000.0, 3500.0]); c = np.full(2, 1e-4)
    a = HCX._project_to_radec(x, y, c, c, 0 * c, r, np.eye(8) * 1e-12, 10.0, 20.0, 50.0, n_chip=2, chip_hi=None)
    b = HCX._project_to_radec(x, y, c, c, 0 * c, r[:6], np.eye(6) * 1e-12, 10.0, 20.0, 50.0)
    assert np.allclose(a[0], b[0], rtol=0, atol=1e-12) and np.allclose(a[1], b[1], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match='chip columns'):
        HCX._project_to_radec(x, y, c, c, 0 * c, r[:7], np.eye(7), 10.0, 20.0, 50.0, n_chip=2, chip_hi=None)


def test_chip_offset_cols_and_prealign_padding(tmp_path, monkeypatch):
    (tmp_path / 'run_config.json').write_text(json.dumps({'fit_chip_offset': True}))
    assert HCX.chip_offset_cols(tmp_path, 8) == 2
    with pytest.raises(ValueError):
        HCX.chip_offset_cols(tmp_path, 6)
    (tmp_path / 'run_config.json').write_text(json.dumps({'fit_chip_offset': False}))
    assert HCX.chip_offset_cols(tmp_path, 6) == 0
    # a visit-prealigned image joins an 8p alignment with zero chip columns
    td = pd.DataFrame({'image_name': ['ja'], 'a': [1.0], 'b': [0.0], 'c': [0.0], 'd': [1.0], 'r_6': [0.05], 'r_7': [0.01]})
    C = np.eye(8)
    pre = pd.DataFrame({'image_name': ['jb'], 'a': [1.0], 'b': [0.0], 'c': [0.0], 'd': [1.0]})
    import bp3m.pipeline.visit_prealign as VP
    monkeypatch.setattr(VP, 'load_prealign', lambda fd: (pre, 2 * np.eye(6)))
    monkeypatch.setattr(VP, 'epoch_override_names', lambda p: set())
    df, C2, names = _quiet(lambda: HCX._append_prealign(tmp_path, td, C, 8, None, n_chip=2))
    assert names == {'jb'} and C2.shape == (16, 16)
    assert df.loc[df.image_name == 'jb', ['r_6', 'r_7']].to_numpy().tolist() == [[0.0, 0.0]]
    assert np.allclose(C2[8:14, 8:14], 2 * np.eye(6)) and not C2[14:, :].any()


def test_phase4_needs_chip_column():
    det = pd.DataFrame({'sub_name': ['a'], 'catalog_index': [0], 'x_gdc': [1.0]})
    with pytest.raises(ValueError, match='chip_hi'):
        HCX._measure_astrometry_proper(pd.DataFrame(), det, np.zeros(8), np.eye(8), ['a'], 8, 1, 0.0, 0.0, 50.0, n_chip=2)


# ── --skip_crossmatch audit ──────────────────────────────────────────────────────────────────────────────────────────
def _img(root, name, params):
    d = root / 'F' / 'HST' / 'mastDownload' / 'HST' / name
    d.mkdir(parents=True)
    (d / f'{name}_flc.fits').write_text('x'); (d / f'{name}_flc_catalog.fits').write_text('x')
    (d / 'matched_gaia.csv').write_text('hst_index,gaia_source_id\n')
    if params is not None:
        (d / 'xmatch_status.json').write_text(json.dumps({'status': 'success', 'params': params}))


def test_skip_crossmatch_audit(tmp_path):
    from bp3m.pipeline.cross_match import xmatch_params, skip_crossmatch_audit
    v4 = '/x/ml/v4/gdc_basis_v2:C_r2'; v7 = '/x/ml/v7x/models_v7dX_pinned:v7dX'
    pm_old = _quiet(lambda: xmatch_params(pos_corr_model=v4))[0]
    pm_new = _quiet(lambda: xmatch_params(pos_corr_model=v7, prior_sigma_scale=1e-4))[0]
    assert pm_old['pos_corr_model'] == v4 and pm_new['sigma_scale'] == 1e-4
    _img(tmp_path, 'ja', dict(pm_old, gdc_id=None)); _img(tmp_path, 'jb', dict(pm_new, gdc_id=None)); _img(tmp_path, 'jc', None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = skip_crossmatch_audit(tmp_path, 'F', pm_new)
    assert out['n_checked'] == 3 and out['n_mismatch'] == 1 and out['n_no_status'] == 1
    assert set(out['images']) == {'ja'} and out['images']['ja']['pos_corr_model'] == [v4, v7]
    assert out['keys']['sigma_scale'] == 1 and 'WARNING --skip_crossmatch' in buf.getvalue()
    out2 = _quiet(lambda: skip_crossmatch_audit(tmp_path, 'F', pm_new, restrict_to_obsids=['jb']))
    assert out2['n_checked'] == 1 and out2['n_mismatch'] == 0
    json.dumps(out)                                                       # run_config-serialisable


def test_xmatch_params_same_as_run_cross_match_key():
    """run_cross_match builds its cache key through xmatch_params (one code path): the source says so."""
    src = open(os.path.join(ROOT, 'bp3m/pipeline/cross_match.py')).read()
    i = src.index('def run_cross_match(')
    # 12-27 (d7ce68b): run_cross_match reaches xmatch_params through telescope_params (the per-telescope set, one place);
    # the assertion follows the call one level down.  Same claim: one code path, no second copy of the key in run_cross_match.
    j = src.index('def telescope_params(')
    assert j < i and 'params_meta, prior_sigma_rot_deg, prior_sigma_scale, prior_sigma_skew = xmatch_params(' in src[j:i]
    assert 'discovery_max_offset = telescope_params(' in src[i:] and ' = xmatch_params(' not in src[i:]
    assert "'xmatch_algo_version':  XMATCH_ALGO_VERSION" not in src[j:]


def test_v2_suffix_for_check_runs():
    from bp3m.pipeline import result_dirs as RD
    try:
        assert RD.set_from_v1(None, 'dec8chk') == {'v1': 'BP3M_results', 'v2': 'BP3M_v2_results_dec8chk',
                                                   'xmatch': 'hst_xmatch_dec8chk'}
        assert RD.set_from_v1('BP3M_results_ab', None)['v2'] == 'BP3M_v2_results_ab'
        with pytest.raises(SystemExit):
            RD.set_from_v1(None, '../x')
    finally:
        RD.reset()
