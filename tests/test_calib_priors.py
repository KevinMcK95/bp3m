"""11-27 calib_priors: calibrated chip-offset prior, same-visit/orbit sibling coupling, affine8k gauge (keep the model's chip step)."""
import os, sys, json, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp3m import hst_prior as HP
from bp3m.solver import _make_image_prior, BP3MSolver, DEG2RAD
from bp3m.pos_corr_gauge import GaugeFixedPosCorr

F = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/priorC/calib_priors/bp3m_prior_calib_v13c_r2.json'
V13 = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/models_v13a_pinned_dmclamp:v13a'
REF = 'prior:/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/priorC/rows8f_prior_model_v13c_g8.json'
MJD = lambda yr: 51544.5 + (yr - 2000.0) * 365.25


def _meta(rot_deg=30.0, s=1.0, mjd=MJD(2015.0), inst='ACS', det='WFC', filt='F606W'):
    return dict(dec0=0.0, orig_rot_deg=rot_deg, initial_scale_ratio=s, hst_time_mjd=mjd, instrument=inst, detector=det, filter=filt,
                sigma_rot_deg=0.03, sigma_scale=2e-5, sigma_skew=1e-5, sigma_pointing=5000.0)


def test_chip_prior_det_eras_and_clamp():
    HP.set_model(F); J = json.load(open(F))['per_det']['ACS/WFC']['chip']
    c, S = HP.chip_prior_det('ACS', 'WFC', MJD(2015.0))
    er = J['eras'][1]; exp = [er['centre_px'][k] + er['slope_px_per_yr'][k] * (2015.0 - er['ref_year']) for k in (0, 1)]
    assert np.allclose(c, exp) and np.allclose(np.diag(S), np.array(J['sigma_px']) ** 2)
    assert HP.chip_prior_det('ACS', 'WFC', MJD(2008.0)) is None                 # SM-gap: no era -> zero-centred default
    er2 = J['eras'][2]; c30, _ = HP.chip_prior_det('ACS', 'WFC', MJD(2029.0))  # clamped at the last data year
    assert np.allclose(c30, [er2['centre_px'][k] + er2['slope_px_per_yr'][k] * (er2['year_max'] - er2['ref_year']) for k in (0, 1)])
    HP.set_model(None)


def test_image_prior_chip_off_identical_and_on_mapped():
    m = _meta(); r0, P0 = _make_image_prior(dict(m, sigma_chip_px=0.01), n_chip=2)
    assert np.all(r0[-2:] == 0) and np.allclose(np.diag(P0)[-2:], 0.01 ** -2)
    c, S = np.array([0.004, -0.003]), np.diag([0.007, 0.011]) ** 2
    r1, P1 = _make_image_prior(dict(m, chip_prior_det=[c.tolist(), S.tolist()]), n_chip=2)
    A = np.array([[r1[0], r1[1]], [r1[2], r1[3]]])
    assert np.allclose(r1[-2:], -A @ c) and np.allclose(P1[-2:, -2:], np.linalg.inv(A @ S @ A.T))
    assert np.allclose(r1[:-2], r0[:-2]) and np.allclose(P1[:-2, :-2], P0[:-2, :-2])   # nothing else changes
    r2, P2 = _make_image_prior(dict(m, chip_prior_det=[c.tolist(), S.tolist()]), n_chip=2, sigma_chip_px=0.02)
    assert np.allclose(r2[-2:], -A @ c) and np.allclose(P2[-2:, -2:], np.linalg.inv(A @ (0.02 ** 2 * np.eye(2)) @ A.T))


def _fake_solver(names, metas, n_chip=2):
    s = BP3MSolver.__new__(BP3MSolver); s.image_names = names; s.images = dict(zip(names, metas)); s.N_CHIP = n_chip; s.N_R = 6 + n_chip
    s._img_data = {}
    for i, (n, m) in enumerate(zip(names, metas)):          # 11-28: the hierarchical sibling form needs the per-image priors
        rp, P = _make_image_prior(m, n_chip=n_chip)
        s._img_data[n] = dict(r_prior=rp + np.arange(s.N_R, dtype=float) * (i + 1) * 1e-6, C_r_prior_inv=P)
    return s


def test_sibling_grouping_and_weights():
    """11-28 (H11): groups as before; the group precision is the hierarchical one (per-image marginal = the image prior)."""
    HP.set_model(F)
    t0 = MJD(2015.0); mn = 1 / 1440
    names = ['jabc01a1q', 'jabc01a2q', 'jabc01a3q', 'jabc01b1q', 'jabc01b2q', 'jabc02a1q', 'jabc01c1q']
    metas = [_meta(mjd=t0), _meta(mjd=t0 + 10 * mn), _meta(mjd=t0 + 20 * mn),          # orbit 1, F606W: 3 images
             _meta(mjd=t0 + 95 * mn), _meta(mjd=t0 + 105 * mn),                        # orbit 2 (gap 75 min): 2 images
             _meta(mjd=t0 + 5 * mn),                                                   # other visit: alone
             _meta(mjd=t0 + 15 * mn, filt='F814W')]                                    # other filter: alone
    HP.set_sibling(False); s = _fake_solver(names, metas); s._build_sibling_couplings(); assert s._sib_groups == []   # off = none
    HP.set_sibling(True); s = _fake_solver(names, metas); s._build_sibling_couplings()
    assert [list(g[0]) for g in s._sib_groups] == [[0, 1, 2], [3, 4]]
    nr = s.N_R
    for idx, D in s._sib_groups:                            # prior-only covariance of the group = each image's own prior
        Hg = D.copy()
        for k, j in enumerate(idx):
            Hg[k*nr:(k+1)*nr, k*nr:(k+1)*nr] += s._img_data[names[j]]['C_r_prior_inv']
        C = np.linalg.inv(Hg)
        for k, j in enumerate(idx):
            Ck = C[k*nr:(k+1)*nr, k*nr:(k+1)*nr]
            T = np.linalg.inv(s._img_data[names[j]]['C_r_prior_inv']); dd = np.sqrt(np.outer(np.diag(T), np.diag(T)))
            assert np.allclose(Ck / dd, T / dd, rtol=0, atol=1e-8)
    HP.set_sibling(False); HP.set_model(None)


def test_sibling_H_rhs_are_the_quadratic_prior():
    HP.set_model(F); HP.set_sibling(True)
    t0 = MJD(2015.0); names = ['jabc01a1q', 'jabc01a2q', 'jabc01a3q']
    s = _fake_solver(names, [_meta(mjd=t0 + k / 1440) for k in range(3)]); s._build_sibling_couplings(); nr = s.N_R
    rng = np.random.default_rng(3); r = np.concatenate([s._img_data[n]['r_prior'] for n in names]) + rng.normal(size=3 * nr) * 1e-5
    def E(r):
        e = 0.0
        for idx, D in s._sib_groups:
            dev = np.concatenate([r[j*nr:(j+1)*nr] - s._img_data[names[j]]['r_prior'] for j in idx])
            e += 0.5 * dev @ D @ dev
        return e
    H = np.zeros((3 * nr, 3 * nr)); s._sib_add_H(H, nr); rhs = np.zeros(3 * nr); s._sib_add_rhs(rhs, r, nr)
    D = s._sib_groups[0][1]
    dev = np.concatenate([r[j*nr:(j+1)*nr] - s._img_data[names[j]]['r_prior'] for j in range(3)])
    assert np.allclose(H, D) and np.allclose(H, H.T) and np.allclose(rhs, -D @ dev)
    v = rng.normal(size=3 * nr) * 1e-5                     # E is the quadratic with Hessian H and gradient -rhs
    assert np.isclose(E(r + v) - E(r), (-rhs) @ v + 0.5 * v @ H @ v, rtol=1e-8)
    HP.set_sibling(False); HP.set_model(None)


def test_affine8k_keeps_chip_step():
    import test_pos_corr_gauge as TG
    with tempfile.TemporaryDirectory() as tmp:
        flc, cat = TG._catalog(tmp)
        k8 = [0.3, 0.05, -0.02, 0.07, -0.1, 0.01, 0.04, -0.03]
        g8k = GaugeFixedPosCorr(TG._Fake(lambda xg, yg, hi: TG._affine(xg, yg, hi, k8)), 'affine8k')
        bx, by = g8k.bias(cat, g8k.read_header(flc)); hi = (np.asarray(cat['y'], float) >= 2048).astype(float)
        assert np.allclose(bx, k8[3] * hi, atol=1e-9) and np.allclose(by, k8[7] * hi, atol=1e-9)   # only the chip step remains


def test_prior_file_needs_affine8k():
    HP.set_model(F)
    HP.check_consistent(f'{V13}#gauge=affine8k,gauge_ref={REF}')
    with pytest.raises(ValueError):
        HP.check_consistent(f'{V13}#gauge=affine8,gauge_ref={REF}')
    HP.set_model(None)
