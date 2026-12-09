"""12-05 euclid-cal step 4 (user: the CHEAPER route first): Euclid correlated camera error in BP3M.

  * Euclid-mode latents (map-uncertainty / faint-term modes): K shared N(0, 1) coefficients e with per-detection loadings
    (stars_df em_dx_<k> / em_dy_<k> -> d['EM']), model  xys = X r - JU v + EM e.
      - the dense v1 step and the pop-fit step equal a brute-force solve of the full (r, v, mu, e) normal equations, and their
        shared covariances equal the brute-force marginals (pop fit: marginalised over e);
      - modes off: the dense step and the pop-fit step are bit-identical to the pre-change code (HEAD 6cda350);
  * the loader's correlated-noise equivalent factor (BP3M_EUCLID_CORRNOISE) reproduces the correlated star-mean variance exactly
    and replaces the store's per-object factor (err_scale); s = f = 0 gives the E1x2 detection variance (+ floor);
  * mode loadings: missing rows are a hard error; the pseudo-pixel sign convention X = -xi / ps.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp3m.solver import BP3MSolver                                      # noqa: E402
import test_sibling_paths as TSP                                        # noqa: E402

BASE = '6cda350'          # branch head before the step-4 change
K_EM = 3


def _with_modes(seed=12, k=K_EM, imgs=('jabc02', 'jabc01a0'), scale=0.8):
    s = TSP._prep_v1(TSP._problem(seed)); s._sib_groups = []
    rng = np.random.default_rng(seed + 100)
    e_true = rng.standard_normal(k)
    s.n_em, s.em_names, s.em_z = k, [f'em{i}' for i in range(k)], np.zeros(k); s.n_gz = 0
    s.stars_per_image = {}
    for img in s.image_names:
        d = s._img_data[img]
        if any(img.startswith(p) for p in imgs):
            EM = scale * rng.standard_normal((d['n'], 2, k))
            d['EM'] = EM; d['B_mat'] = EM
            d['xys'] = d['xys'] + np.einsum('nkl,l->nk', EM, e_true)
        else:
            d['EM'] = None; d['B_mat'] = None
    return s, e_true


def _brute(s, kind):
    """TSP._brute with the e block: D[:, e] = -EM (D[:, r] = -X), N(0, I) prior on e.  Returns (z, A) over (r, v, mu, e)."""
    P = TSP.POP
    nr, ni, ns, k = s.N_R, len(s.image_names), s.n_stars, s.n_em
    R, V = nr * ni, 5 * ns; N = R + V + 2 + k; E0 = R + V + 2
    A = np.zeros((N, N)); b = np.zeros(N)
    for j, img in enumerate(s.image_names):
        d = s._img_data[img]; W = np.linalg.inv(d['Cs'])
        for q in range(d['n']):
            D = np.zeros((2, N)); D[:, j * nr:(j + 1) * nr] = -d['X_mat'][q]
            st = R + 5 * d['sidx'][q]; D[:, st:st + 5] = d['JU'][q]
            if d.get('EM') is not None:
                D[:, E0:] = -d['EM'][q]
            A += D.T @ W[q] @ D; b -= D.T @ W[q] @ d['xys'][q]
        A[j * nr:(j + 1) * nr, j * nr:(j + 1) * nr] += d['C_r_prior_inv']
        b[j * nr:(j + 1) * nr] += d['C_r_prior_inv'] @ d['r_prior']
    for i in range(ns):
        st = R + 5 * i
        A[st:st + 5, st:st + 5] += s.C_survey_inv[i]; b[st:st + 5] += s.C_survey_inv_dot_v[i]
        if kind == 'v1':
            continue
        for c in (0, 1):
            D = np.zeros(N); D[st + 2 + c] = 1; D[R + V + c] = -1
            A += P['sigma_pm'] ** -2 * np.outer(D, D)
        A[st + 4, st + 4] += P['sigma_plx'] ** -2; b[st + 4] += P['sigma_plx'] ** -2 * P['plx_pop']
    A[R + V:R + V + 2, R + V:R + V + 2] += P['Cpop']; b[R + V:R + V + 2] += P['Cpop'] @ P['mu_prior']
    A[E0:, E0:] += np.eye(k)
    dg = 1.0 / np.sqrt(np.diag(A))
    z = dg * np.linalg.solve(dg[:, None] * A * dg[None, :], dg * b)
    return z, A, R, V


def _marg(A, keep):
    C = np.linalg.inv(A)
    return C[np.ix_(keep, keep)]


def test_dense_v1_step_matches_brute_force_with_modes():
    s, e_true = _with_modes()
    z, A, R, V = _brute(s, 'v1')
    r0 = TSP._r0(s)
    r_d, C_d = BP3MSolver._solve_one_pass(s, r0)[:2]
    assert len(r_d) == R + K_EM
    sd = np.sqrt(np.diag(C_d))
    zb = np.r_[z[:R], z[R + V + 2:]]
    assert np.max(np.abs(r_d - zb) / sd) < 1e-6, np.max(np.abs(r_d - zb) / sd)
    keep = np.r_[np.arange(R), np.arange(R + V + 2, R + V + 2 + K_EM)]
    Cb = _marg(A, keep)
    assert np.allclose(C_d, Cb, rtol=1e-6, atol=1e-9 * np.abs(Cb).max())
    # the latents are recovered (loadings ~0.8 px, noise 0.5 px, ~100 detections)
    assert np.all(np.abs(r_d[R:] - e_true) < 4 * sd[R:])


def test_popfit_step_matches_brute_force_with_modes_and_marginalises():
    from bp3m.pipeline.run_pop_fit import _joint_solve_pop
    P = TSP.POP
    s, _ = _with_modes(seed=13)
    z, A, R, V = _brute(s, 'pop')
    r0, mu0 = TSP._r0(s), np.array([0.1, -0.2])
    o = _joint_solve_pop(s, s.image_names, np.arange(s.n_stars), mu0, P['sigma_pm'], P['plx_pop'], P['sigma_plx'],
                         P['Cpop'], P['mu_prior'], r0)
    keep = np.r_[np.arange(R), R + V, R + V + 1]
    Cb = _marg(A, keep)
    assert o[2].shape == (R + 2, R + 2)                                  # marginalised over e
    sd = np.sqrt(np.diag(Cb))
    assert np.max(np.abs(o[0] - z[:R]) / sd[:R]) < 1e-6
    assert np.max(np.abs(o[1] - z[R + V:R + V + 2]) / sd[R:]) < 1e-6
    assert np.allclose(o[2], Cb, rtol=1e-6, atol=1e-9 * np.abs(Cb).max())
    Ce = _marg(A, np.arange(R + V + 2, R + V + 2 + K_EM))
    assert np.max(np.abs(s.em_z - z[R + V + 2:]) / np.sqrt(np.diag(Ce))) < 1e-6
    assert np.allclose(s.em_z_cov, Ce, rtol=1e-6, atol=1e-9)
    # fix_r: mu (and e) with r held: brute force with r fixed = conditional
    s2, _ = _with_modes(seed=13)
    o2 = _joint_solve_pop(s2, s2.image_names, np.arange(s2.n_stars), mu0, P['sigma_pm'], P['plx_pop'], P['sigma_plx'],
                          P['Cpop'], P['mu_prior'], z[:R].copy(), fix_r=True)
    free = np.arange(R, A.shape[0])
    Af = A[np.ix_(free, free)]; bf = (A @ z)[free] - A[np.ix_(free, np.arange(R))] @ z[:R]
    zf = np.linalg.solve(Af, bf)
    assert np.allclose(o2[1], zf[V:V + 2], atol=1e-8)
    assert np.allclose(s2.em_z, zf[V + 2:], atol=1e-8)


def _load_old(relpath, tag):
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{BASE}:{relpath}'], check=True, capture_output=True, text=True).stdout
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, f'_old_{tag}.py'); open(p, 'w').write(src)
    pkg = 'bp3m' if relpath.count('/') == 1 else 'bp3m.pipeline'
    spec = importlib.util.spec_from_file_location(f'{pkg}._old_{tag}', p)
    m = importlib.util.module_from_spec(spec); m.__package__ = pkg
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    return m


def test_modes_off_bitwise_old_dense_and_popfit():
    from bp3m.pipeline.run_pop_fit import _joint_solve_pop
    P = TSP.POP
    old_s = _load_old('bp3m/solver.py', 'solver_em')
    old_p = _load_old('bp3m/pipeline/run_pop_fit.py', 'popfit_em')
    s = TSP._prep_v1(TSP._problem(5)); s._sib_groups = []; s.n_em = 0; s.em_z = np.zeros(0); s.stars_per_image = {}
    r0, mu0 = TSP._r0(s), np.array([0.1, -0.2])
    new = BP3MSolver._solve_one_pass(s, r0)
    old = old_s.BP3MSolver._solve_one_pass(s, r0)
    for a, b in zip(new[:2], old[:2]):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    args = (s, s.image_names, np.arange(s.n_stars), mu0, P['sigma_pm'], P['plx_pop'], P['sigma_plx'], P['Cpop'], P['mu_prior'], r0)
    on, oo = _joint_solve_pop(*args), old_p._joint_solve_pop(*args)
    for a, b in zip(on[:3], oo[:3]):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_detect_em_modes_mismatch_raises():
    s = BP3MSolver.__new__(BP3MSolver)
    s.image_names = ['a', 'b']
    s.stars_per_image = {'a': pd.DataFrame({'em_dx_0': [0.], 'em_dy_0': [0.]}),
                         'b': pd.DataFrame({'em_dx_0': [0.], 'em_dy_0': [0.], 'em_dx_1': [0.], 'em_dy_1': [0.]})}
    try:
        s._detect_em_modes(); raise AssertionError('different K must raise')
    except ValueError as e:
        assert 'different K' in str(e)
    s.stars_per_image['b'] = pd.DataFrame({'em_dx_0': [0.], 'em_dy_1': [0.]})
    try:
        s._detect_em_modes(); raise AssertionError('unmatched columns must raise')
    except ValueError:
        pass
    s.stars_per_image = {'a': pd.DataFrame({'x': [0.]}), 'b': pd.DataFrame({'x': [0.]})}
    assert s._detect_em_modes() == (0, [])


# ── loader: correlated-noise equivalent factor ────────────────────────────────────────────────────────────────────────
def _cn_images(rng, ps=100.0, f2=0.0):
    """Two quadrant images, the same 3 stars; star 7 has two detections in the same quadrant (two exposures)."""
    out = {}
    for name, det, obs, ex in (('euclid_1_5', 5, 11, 0), ('euclid_2_5', 5, 11, 1), ('euclid_3_9', 9, 12, 2)):
        n = 3
        vx, vy = rng.uniform(0.5, 2, n), rng.uniform(0.5, 2, n)
        es = rng.uniform(1.0, 1.5, n)
        cxx, cyy = vx * es, vy * es
        out[name] = pd.DataFrame({'Gaia_id': np.array([7, 8, 9], np.int64), 'x_hst_err': np.sqrt(cxx + f2) / ps,
                                  'y_hst_err': np.sqrt(cyy + f2) / ps, 'xy_hst_corr': 0.1,
                                  '_cn_vx': vx, '_cn_vy': vy, '_cn_f2': f2, '_cn_px': rng.uniform(0, 2000, n) + 30 * ex,
                                  '_cn_py': rng.uniform(0, 2000, n), '_cn_det': det, '_cn_obs': obs, '_cn_ps': ps})
    return out


def test_corr_noise_factor_exact_and_replaces_err_scale():
    from bp3m.data_loader_ground import apply_corr_noise
    from bp3m.pipeline.euclid_corr_noise import star_mean_variance
    rng = np.random.default_rng(3)
    P = dict(s_x_mas=0.9, s_y_mas=1.1, ell_arcsec=40.0, f_mas=0.3, pix_arcsec=0.1, id='t')
    imgs = _cn_images(rng, f2=0.04); raw = {k: v.copy() for k, v in imgs.items()}
    apply_corr_noise(imgs, P)
    for k, d in imgs.items():
        assert not any(c.startswith('_cn_') for c in d.columns)
    T = pd.concat([raw[k].assign(_img=k, _r=np.arange(3)) for k in raw], ignore_index=True)
    for sid, g in T.groupby('Gaia_id'):
        for col, ax, s_ in (('_cn_vx', 'x_hst_err', 0.9), ('_cn_vy', 'y_hst_err', 1.1)):
            v = g[col].to_numpy()
            S = star_mean_variance(v, g._cn_px.to_numpy() * 0.1, g._cn_py.to_numpy() * 0.1, g._cn_det.to_numpy(), g._cn_obs.to_numpy(),
                                   s_, 0.3, 40.0)
            new_v = np.array([(imgs[i][ax].to_numpy()[r] * 100.0) ** 2 - 0.04 for i, r in zip(g._img, g._r)])
            # inverse-variance mean of the new independent variances = the correlated star-mean variance
            assert np.isclose(1.0 / (1.0 / new_v).sum(), S, rtol=1e-10)
    for k in imgs:
        assert np.array_equal(imgs[k].xy_hst_corr.to_numpy(), raw[k].xy_hst_corr.to_numpy())
    # s = f = 0: the E1x2 variance (store cov / err_scale) + floor, i.e. the per-object factor is removed
    imgs = _cn_images(rng, f2=0.04); raw = {k: v.copy() for k, v in imgs.items()}
    apply_corr_noise(imgs, dict(P, s_x_mas=0.0, s_y_mas=0.0, f_mas=0.0))
    for k in imgs:
        assert np.allclose(imgs[k].x_hst_err.to_numpy() * 100.0, np.sqrt(raw[k]._cn_vx.to_numpy() + 0.04))
        assert np.allclose(imgs[k].corrnoise_fac_y.to_numpy(), 1.0)


def test_load_corr_noise_validation(monkeypatch=None):
    from bp3m.data_loader_ground import load_corr_noise, CORRNOISE_ENV
    old = os.environ.pop(CORRNOISE_ENV, None)
    try:
        assert load_corr_noise() is None
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, 'cn.json'); json.dump(dict(s_x_mas=1, s_y_mas=1, ell_arcsec=40, f_mas=0.2, pix_arcsec=0.1), open(f, 'w'))
            os.environ[CORRNOISE_ENV] = f
            try:
                load_corr_noise(); raise AssertionError('missing id must raise')
            except SystemExit as e:
                assert 'id' in str(e)
            json.dump(dict(s_x_mas=1, s_y_mas=1, ell_arcsec=0, f_mas=0.2, pix_arcsec=0.1, id='x'), open(f, 'w'))
            try:
                load_corr_noise(); raise AssertionError('ell 0 must raise')
            except SystemExit:
                pass
            json.dump(dict(s_x_mas=1, s_y_mas=1, ell_arcsec=40, f_mas=0.2, pix_arcsec=0.1, id='x'), open(f, 'w'))
            assert load_corr_noise()['id'] == 'x'
    finally:
        os.environ.pop(CORRNOISE_ENV, None)
        if old is not None:
            os.environ[CORRNOISE_ENV] = old


def test_mode_store_loadings_and_missing_rows():
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip('no parquet engine in this interpreter (run under the bp3m-test env)')
    from bp3m.data_loader_ground import EuclidModeStore, MODES_ENV
    old = os.environ.get(MODES_ENV)
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, 'm1'))
        json.dump(dict(K=2, kind='test'), open(os.path.join(tmp, 'm1', 'modes.json'), 'w'))
        pd.DataFrame({'det': [5, 5, 6], 'src_index': [1, 2, 1], 'me_0': [1., 2., 3.], 'me_1': [0., 0., 0.],
                      'mn_0': [-1., -2., -3.], 'mn_1': [4., 5., 6.]}).to_parquet(os.path.join(tmp, 'm1', '77.parquet'))
        os.environ[MODES_ENV] = 'm1'
        try:
            M = EuclidModeStore(tmp)
            L = M.loadings(77, 5, np.array([2, 1]))
            assert L.shape == (2, 2, 2) and np.array_equal(L[:, 0, 0], [2., 1.]) and np.array_equal(L[:, 1, 1], [5., 4.])
            try:
                M.loadings(77, 6, np.array([1, 2])); raise AssertionError('missing row must raise')
            except SystemExit as e:
                assert 'without mode loadings' in str(e)
            try:
                M.loadings(78, 5, np.array([1])); raise AssertionError('missing unit file must raise')
            except SystemExit:
                pass
        finally:
            if old is None:
                os.environ.pop(MODES_ENV, None)
            else:
                os.environ[MODES_ENV] = old
