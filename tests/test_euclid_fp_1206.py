"""12-06 euclid-cal step 1: the fp lookup of a given detector pixel must not depend on the header RA/DEC (boresight)."""
import json
import tempfile
from pathlib import Path
import numpy as np

from bp3m.pipeline import euclid_fp as EF


def _ungn(xi, eta, ra0, de0):
    xi, eta = np.radians(xi / 3.6e6), np.radians(eta / 3.6e6); a0, d0 = np.radians(ra0), np.radians(de0)
    den = np.cos(d0) - eta * np.sin(d0)
    return np.degrees(a0 + np.arctan2(xi, den)) % 360, np.degrees(np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den)))


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    S = np.zeros((144, 2, len(EF.MON)))
    for qd in range(144):                                                    # quadrant centres on a 12 x 12 grid, ~205" apart, plus small cubic terms
        S[qd, 0, 0] = (qd % 12 - 5.5) * 205e3; S[qd, 1, 0] = (qd // 12 - 5.5) * 205e3
        S[qd, 0, 1] = 102.4e3; S[qd, 1, 2] = 103.3e3                         # ~0.1"/px x 1024 px
        S[qd, :, 3:] = rng.normal(0, 20.0, (2, len(EF.MON) - 3))
    n = 4000; quad = rng.integers(0, 144, n); x = rng.uniform(0, 2048, n); y = rng.uniform(0, 2066, n)
    return S, quad, x, y


def _sky(ux, uy, ra_axis, de_axis, q):
    """true sky of the base positions: optical axis at (ra_axis, de_axis), fp frame rotated by q."""
    cq, sq = np.cos(q), np.sin(q)
    xi, eta = cq * ux + sq * uy, -sq * ux + cq * uy                          # R(q)^T fp -> tangent plane
    return _ungn(xi, eta, ra_axis, de_axis)


def test_fp_independent_of_header_radec():
    for q in (0.97, -2.44, 2.40):
        _check_q(q)


def _check_q(q):
    S, quad, x, y = _setup()
    ux, uy = EF.base_coords(x, y, quad, S)
    ra_axis, de_axis = 58.3, -49.6
    ra, dec = _sky(ux, uy, ra_axis, de_axis, q)
    ref = EF.FPReference(np.array([[0.0, EF.U0, 0.0], [0.0, 0.0, EF.U0]]))
    fp_true = ref.fp_pixels(x, y, quad, S)
    legacy, new = [], []
    for dra, dde in ((0.0, 0.0), (3.0 / 3600, 38.0 / 3600), (-20.0 / 3600, 5.0 / 3600)):     # header RA/DEC off the optical axis
        A_e, rms = EF.exposure_affine(ux, uy, ra, dec, ra_axis + dra / np.cos(np.radians(de_axis)), de_axis + dde, q)
        assert rms < 50.0                                                     # mas: the affine linearisation is adequate on this toy
        legacy.append(EF.fp_legacy(ux, uy, A_e)); new.append(ref.fp_pixels(x, y, quad, S))
    for f in new:                                                              # pixel-defined fp: identical whatever the header says
        np.testing.assert_array_equal(f[0], new[0][0]); np.testing.assert_array_equal(f[1], new[0][1])
        np.testing.assert_allclose(f[0], fp_true[0]); np.testing.assert_allclose(f[1], fp_true[1])
    # the legacy fp moves with the header boresight (by ~the header offset, arcsec)
    d = np.hypot(legacy[1][0] - legacy[0][0], legacy[1][1] - legacy[0][1]) * EF.U0 / 1e3
    assert 30.0 < np.median(d) < 45.0
    assert np.allclose(ref.offset_arcsec(EF.exposure_affine(ux, uy, ra, dec, ra_axis, de_axis, q)[0]), (0.0, 0.0), atol=0.05)


def test_reference_roundtrip_and_median():
    with tempfile.TemporaryDirectory() as td:
        _roundtrip(Path(td))


def _roundtrip(tmp_path):
    S, quad, x, y = _setup(1)
    pb = tmp_path / 'pb.json'; json.dump(dict(mon=EF.MON, S=S.tolist()), open(pb, 'w'))
    A1 = np.array([[1.0, 1.5e6, 0.0], [2.0, 0.0, 1.5e6]]); A2 = A1 + np.array([[3.0, 10.0, 0.0], [-1.0, 0.0, -10.0]]); A3 = A1 - 1.0
    R = EF.FPReference.from_exposures([A1, A2, A3], meta=dict(visits=[1, 2, 3]))
    np.testing.assert_allclose(R.A, np.median(np.stack([A1, A2, A3]), 0))
    R.to_json(tmp_path / 'ref.json', pixel_base_path=pb)
    R2 = EF.FPReference.from_json(tmp_path / 'ref.json', pixel_base_path=pb)
    np.testing.assert_array_equal(R.A, R2.A)
    np.testing.assert_array_equal(EF.load_pixel_base(pb), S)
    pb2 = tmp_path / 'pb2.json'; json.dump(dict(mon=EF.MON, S=(S + 1).tolist()), open(pb2, 'w'))
    try:
        EF.FPReference.from_json(tmp_path / 'ref.json', pixel_base_path=pb2)
        raise AssertionError('a different pixel base must be refused')
    except ValueError:
        pass


def test_mons_match_pix_base_definition():
    x = np.array([0.0, 1024.5, 2047.0]); y = np.array([0.0, 1033.5, 2065.0])
    M = EF.mons(x, y)
    assert M.shape == (3, 10) and np.allclose(M[:, 0], 1.0) and np.allclose(M[1, 1:], 0.0)


if __name__ == '__main__':
    for _n, _f in sorted(globals().items()):
        if _n.startswith('test_') and callable(_f):
            _f(); print('ok', _n)


# ── 12-07: production guard + arm-B f(m) ──────────────────────────────────────────────────────────────────────────────
def test_check_fp_registration_guard():
    import os
    from bp3m.pipeline import euclid_store as ES
    old = os.environ.pop(ES.LEGACY_FP_ENV, None)
    try:
        ES.check_fp_registration('r', 'calibration_x.json', {'fp_registration': {'kind': 'pixel', 'fp_ref': 'a.json'}})
        for c in ({}, {'fp_registration': None}, {'fp_registration': {'kind': 'header'}}):
            try:
                ES.check_fp_registration('r', 'calibration_x.json', c); raise AssertionError('legacy fp must be refused')
            except SystemExit as e:
                assert 'pixel' in str(e)
        os.environ[ES.LEGACY_FP_ENV] = '1'
        ES.check_fp_registration('r', 'calibration_x.json', {})
    finally:
        os.environ.pop(ES.LEGACY_FP_ENV, None)
        if old is not None:
            os.environ[ES.LEGACY_FP_ENV] = old


def _cn_imgs(rng, mags):
    import pandas as pd
    out = {}
    for name, det, obs, ex in (('euclid_1_5', 5, 11, 0), ('euclid_2_5', 5, 11, 1), ('euclid_3_9', 9, 12, 2)):
        n = len(mags); vx, vy = rng.uniform(0.5, 2, n), rng.uniform(0.5, 2, n)
        out[name] = pd.DataFrame({'Gaia_id': np.arange(n, dtype=np.int64) + 7, 'x_hst_err': np.sqrt(vx) / 100, 'y_hst_err': np.sqrt(vy) / 100,
                                  'xy_hst_corr': 0.0, '_cn_vx': vx, '_cn_vy': vy, '_cn_f2': 0.0, '_cn_px': rng.uniform(0, 2000, n) + 30 * ex,
                                  '_cn_py': rng.uniform(0, 2000, n), '_cn_det': det, '_cn_obs': obs, '_cn_ps': 100.0,
                                  '_cn_m': np.asarray(mags, float) + rng.normal(0, 0.01, n)})
    return out


def test_corr_noise_f_of_m_equals_scalar_at_each_star():
    from bp3m.data_loader_ground import apply_corr_noise
    rng = np.random.default_rng(5)
    mags = [17.0, 18.6, 20.9]
    kn, fv = [17.0, 18.5, 20.5], [0.9, 0.3, 0.0]
    base = dict(s_x_mas=0.7, s_y_mas=0.8, ell_arcsec=10.0, f_mas=99.0, pix_arcsec=0.1, id='t')
    A = _cn_imgs(rng, mags); raw = {k: v.copy() for k, v in A.items()}
    apply_corr_noise(A, dict(base, f_knots_vis=kn, f_vals_mas=fv))
    for i, m in enumerate(mags):
        fs = float(np.interp(np.median(raw['euclid_1_5']._cn_m.iloc[[i]].tolist() + raw['euclid_2_5']._cn_m.iloc[[i]].tolist()
                                       + raw['euclid_3_9']._cn_m.iloc[[i]].tolist()), kn, fv))
        B = {k: v.copy() for k, v in raw.items()}
        apply_corr_noise(B, dict(base, f_mas=fs))
        for k in A:
            assert np.isclose(A[k].x_hst_err.iloc[i], B[k].x_hst_err.iloc[i], rtol=1e-12)
            assert np.isclose(A[k].y_hst_err.iloc[i], B[k].y_hst_err.iloc[i], rtol=1e-12)
    # missing magnitude with f(m) set: refused
    C = {k: v.assign(_cn_m=np.nan) for k, v in raw.items()}
    try:
        apply_corr_noise(C, dict(base, f_knots_vis=kn, f_vals_mas=fv)); raise AssertionError('f(m) without magnitudes must raise')
    except SystemExit:
        pass


def test_load_corr_noise_f_of_m_validation():
    import os
    from bp3m.data_loader_ground import load_corr_noise, CORRNOISE_ENV
    old = os.environ.pop(CORRNOISE_ENV, None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, 'cn.json'); os.environ[CORRNOISE_ENV] = f
            ok = dict(s_x_mas=0, s_y_mas=0, ell_arcsec=10, f_mas=0.0, pix_arcsec=0.1, id='x')
            for bad in (dict(f_knots_vis=[17, 18]), dict(f_knots_vis=[18, 17], f_vals_mas=[1, 1]), dict(f_knots_vis=[17, 18], f_vals_mas=[1, -1]),
                        dict(f_knots_vis=[17, 18], f_vals_mas=[1])):
                json.dump(dict(ok, **bad), open(f, 'w'))
                try:
                    load_corr_noise(); raise AssertionError(f'{bad} must raise')
                except SystemExit:
                    pass
            json.dump(dict(ok, f_knots_vis=[17, 18], f_vals_mas=[1, 0.5]), open(f, 'w'))
            assert load_corr_noise()['f_vals_mas'] == [1, 0.5]
    finally:
        os.environ.pop(CORRNOISE_ENV, None)
        if old is not None:
            os.environ[CORRNOISE_ENV] = old
