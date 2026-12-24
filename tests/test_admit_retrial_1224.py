"""BP3M_ADMIT_RETRIAL (12-24, audit LV-1, fourteenth review): a star with no admitted detection is judged on a trial
solution (prior + its initial alignment detections), not on the Gaia prior against itself."""
import numpy as np
import pytest
from bp3m import solver as S
from tests import test_sibling_paths as TSP

TH5, TH2, THD = 15.1, 9.2, 11.1


_MODE = {'m': 'alone'}


@pytest.fixture(autouse=True, params=['alone', 'default_path'])
def _retrial_mode(request, monkeypatch):
    """12-24: these tests call the trial directly.  'alone': the retrial without its image term (no image covariance passed).
    'default_path' (audit review 38): NOTHING set, so the defaults apply (retrial on, image term on), and the trial gets an
    image covariance of ZERO: the default code path runs (X C_r X^T is formed and added) and the result must equal the
    retrial alone, which two of these tests check against an independent closed-form solution to 1e-9.  (A covariance of
    1e-12 already moved that solution by 1e-7, so a non-zero one cannot be used without loosening those tolerances; the
    effect of a covariance that matters is tested in test_trial_image_term and in the field runs.)"""
    _MODE['m'] = request.param
    if request.param == 'alone':
        monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '1'); monkeypatch.setenv('BP3M_ADMIT_RETRIAL_IMGCOV', '0')
    else:
        monkeypatch.delenv('BP3M_ADMIT_RETRIAL', raising=False); monkeypatch.delenv('BP3M_ADMIT_RETRIAL_IMGCOV', raising=False)
    yield
    _MODE['m'] = 'alone'


def _cr(r):
    return None if _MODE['m'] == 'alone' else np.zeros((len(r), len(r)))


def _setup(seed=5):
    s = TSP._prep_v1(TSP._problem(seed, n_star=40, sig=0.05)); s._sib_groups = []
    ns = s.n_stars
    C = np.linalg.inv(s.C_survey_inv); s.C_survey = C; s.v_survey = np.einsum('nij,nj->ni', C, s.C_survey_inv_dot_v)
    s._sigma_diff_per_star = np.full((ns, 5), 1e6)
    s._ed_disp = lambda img, r: 0.0
    for d in s._img_data.values():
        n = d['n']; d['use_for_astrom'] = d['use_for_fit'].copy(); d['use_for_align_init'] = np.ones(n, bool); d['use_for_fit_max'] = np.ones(n, bool)
    r = np.concatenate([s.r_true[n] for n in s.image_names])
    return s, r


def _empty(s, i):
    for d in s._img_data.values():
        m = d['sidx'] == i; d['use_for_fit'] = d['use_for_fit'] & ~m; d['use_for_astrom'] = d['use_for_astrom'] & ~m


def _chi2_resid(s, r, v, i):
    out = []
    for j, n in enumerate(s.image_names):
        d = s._img_data[n]; m = d['sidx'] == i
        if m.any():
            res = d['xys'][m] - (np.einsum('nij,j->ni', d['X_mat'][m], r[j * s.N_R:(j + 1) * s.N_R]) - np.einsum('nij,j->ni', d['JU'][m], v))
            out.append(float(np.einsum('ni,nij,nj->n', res, np.linalg.inv(d['Cs'][m]), res)[0]))
    return np.array(out)


def test_switch_values(monkeypatch):
    monkeypatch.delenv('BP3M_ADMIT_RETRIAL', raising=False); assert S.admit_retrial_on()          # default ON since 12-24 (Kevin)
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '0'); assert not S.admit_retrial_on()
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '1'); assert S.admit_retrial_on()
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', 'yes')
    with pytest.raises(ValueError):
        S.admit_retrial_on()


def test_trap_and_trial_pass():
    """An emptied star with a good prior: against the prior its detections fail (the trap); the trial passes tests 1-2,
    and against the trial every detection passes."""
    s, r = _setup(); i = 3; _empty(s, i)
    v = s.v_survey.copy(); Cv = s.C_survey.copy(); ok = np.ones(s.n_stars, bool)
    before = _chi2_resid(s, r, v[i], i)
    assert np.median(before) > 20, before                      # prior 0.3 against a 0.05 measurement: the present logic keeps it out
    v2, C2, passed = s._admit_retrial(r, v, Cv, ok, TH2, TH5, THD, C_r=_cr(r))
    assert passed[i] and passed.sum() == 1 and ok[i]
    assert v2 is not v and np.array_equal(v, s.v_survey)       # inputs are not modified
    k = [j for j in range(s.n_stars) if j != i]
    assert np.array_equal(v2[k], v[k]) and np.array_equal(C2[k], Cv[k])
    after = _chi2_resid(s, r, v2[i], i)
    assert np.max(after) < 9.2, after
    # the trial is the exact posterior: prior + all detections of the star
    H = s.C_survey_inv[i].copy(); b = s.C_survey_inv_dot_v[i].copy()
    for j, n in enumerate(s.image_names):
        d = s._img_data[n]; m = d['sidx'] == i
        if m.any():
            JU = d['JU'][m][0]; W = np.linalg.inv(d['Cs'][m][0]); y = d['X_mat'][m][0] @ r[j * s.N_R:(j + 1) * s.N_R] - d['xys'][m][0]
            H += JU.T @ W @ JU; b += JU.T @ W @ y
    assert np.allclose(v2[i], np.linalg.solve(H, b), atol=1e-9) and np.allclose(C2[i], np.linalg.inv(H), atol=1e-12)


def test_trial_fails_when_gaia_is_wrong():
    """Gaia position shifted by 8 prior sigma: the trial fails test 1; ok_star False, state 2, trial kept for output."""
    s, r = _setup(); i = 7; _empty(s, i)
    s.v_survey[i, 0] += 8 * 0.3; s.C_survey_inv_dot_v[i] = s.C_survey_inv[i] @ s.v_survey[i]
    v = s.v_survey.copy(); ok = np.ones(s.n_stars, bool)
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert not passed.any() and not ok[i] and ok.sum() == s.n_stars - 1
    assert s.admit_retrial_state[i] == 2 and s.admit_retrial_chi2[i] > TH5 and np.isfinite(s.admit_retrial_v[i]).all()
    assert v2 is v                                              # nothing passed: no copy, nothing changed


def test_one_readmission_only():
    """A star emptied again after its readmission gets no second trial: state 4, ok_star False."""
    s, r = _setup(); i = 3; _empty(s, i)
    s._admit_retrial_arrays()[i] = 1
    ok = np.ones(s.n_stars, bool)
    v2, C2, passed = s._admit_retrial(r, s.v_survey.copy(), s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert not passed.any() and not ok[i] and s.admit_retrial_state[i] == 4 and np.isnan(s.admit_retrial_chi2[i])


def test_stars_with_detections_untouched():
    """No star with a detection in use is a candidate; a star with no initial alignment detection is not either."""
    s, r = _setup(); ok = np.ones(s.n_stars, bool)
    v = s.v_survey.copy()
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert v2 is v and not passed.any() and ok.all() and (s.admit_retrial_state == 0).all()
    i = 3; _empty(s, i)
    for d in s._img_data.values():
        d['use_for_align_init'] = d['use_for_align_init'] & (d['sidx'] != i)
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert not passed.any() and ok.all() and s.admit_retrial_state[i] == 0


def _shift_det(s, i, k, dx):
    """Shift the k-th detection of star i by dx px in x; returns (image, row)."""
    c = 0
    for n in s.image_names:
        d = s._img_data[n]; w = np.flatnonzero(d['sidx'] == i)
        if len(w):
            if c == k:
                d['xys'] = d['xys'].copy(); d['xys'][w[0], 0] += dx; return n, int(w[0])
            c += 1
    raise AssertionError('star has fewer detections')


def test_one_bad_detection_does_not_condemn_the_star():
    """One detection off by 20 measurement errors: the first trial fails the Gaia test; without its worst detection the
    trial passes, equals the posterior without that detection, and that detection alone disagrees with it."""
    s, r = _setup(); i = 3; _empty(s, i)
    img, row = _shift_det(s, i, 2, 25.0)
    v = s.v_survey.copy(); ok = np.ones(s.n_stars, bool)
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert passed[i] and ok[i] and s.admit_retrial_ndrop[i] == 1
    H = s.C_survey_inv[i].copy(); b = s.C_survey_inv_dot_v[i].copy()
    for j, n in enumerate(s.image_names):
        d = s._img_data[n]; m = d['sidx'] == i
        if m.any() and n != img:
            JU = d['JU'][m][0]; W = np.linalg.inv(d['Cs'][m][0]); y = d['X_mat'][m][0] @ r[j * s.N_R:(j + 1) * s.N_R] - d['xys'][m][0]
            H += JU.T @ W @ JU; b += JU.T @ W @ y
    assert np.allclose(v2[i], np.linalg.solve(H, b), atol=1e-9)
    c = dict(zip([n for n in s.image_names if (s._img_data[n]['sidx'] == i).any()], _chi2_resid(s, r, v2[i], i)))
    assert c[img] > 1000 and max(v for k, v in c.items() if k != img) < 9.2, c


def test_second_trial_does_not_rescue_a_wrong_gaia_value():
    """Gaia shifted by 8 sigma: dropping one detection must not make the trial pass."""
    s, r = _setup(); i = 7; _empty(s, i)
    s.v_survey[i, 0] += 8 * 0.3; s.C_survey_inv_dot_v[i] = s.C_survey_inv[i] @ s.v_survey[i]
    ok = np.ones(s.n_stars, bool)
    v2, C2, passed = s._admit_retrial(r, s.v_survey.copy(), s.C_survey.copy(), ok, TH2, TH5, THD, C_r=_cr(r))
    assert not passed.any() and not ok[i] and s.admit_retrial_state[i] == 2 and s.admit_retrial_ndrop[i] == 0


def test_trial_image_term(monkeypatch):
    """BP3M_ADMIT_RETRIAL_IMGCOV (audit, twenty-fourth review): off, or C_r = 0 -> the trial is unchanged bit for bit;
    a large image covariance lowers the trial chi2 of a star whose Gaia value is wrong and widens the trial covariance."""
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '1'); monkeypatch.setenv('BP3M_ADMIT_RETRIAL_IMGCOV', '0')
    def run(C_r):
        s, r = _setup(); i = 3; s.v_survey[i, 2] += 40 * np.sqrt(s.C_survey[i, 2, 2]); s.v_prior = s.v_survey; s.C_prior = s.C_survey; _empty(s, i)
        ok = np.ones(s.n_stars, bool); s._admit_retrial(r, s.v_survey.copy(), s.C_survey.copy(), ok, TH2, TH5, THD, C_r=C_r)
        return float(s.admit_retrial_chi2[i]), s.admit_retrial_C[i].copy(), len(r)
    c0, C0, nr = run(None)
    cA, CA, _ = run(np.eye(nr))                      # switch off: C_r ignored
    assert cA == c0 and np.array_equal(CA, C0)
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL_IMGCOV', '1')
    cB, CB, _ = run(np.zeros((nr, nr)))
    assert cB == c0 and np.array_equal(CB, C0)
    cC, CC, _ = run(np.eye(nr) * 1e-2)
    assert cC < c0 and np.all(np.diag(CC) >= np.diag(C0) - 1e-15) and np.trace(CC) > np.trace(C0)
    with pytest.raises(ValueError):
        run(None)                                    # switch on without an image covariance: an error, not silence
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '0')
    with pytest.raises(ValueError):
        S.admit_retrial_imgcov_on()
