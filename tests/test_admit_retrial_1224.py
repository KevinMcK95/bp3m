"""BP3M_ADMIT_RETRIAL (12-24, audit LV-1, fourteenth review): a star with no admitted detection is judged on a trial
solution (prior + its initial alignment detections), not on the Gaia prior against itself."""
import numpy as np
import pytest
from bp3m import solver as S
from tests import test_sibling_paths as TSP

TH5, TH2, THD = 15.1, 9.2, 11.1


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
    monkeypatch.delenv('BP3M_ADMIT_RETRIAL', raising=False); assert not S.admit_retrial_on()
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
    v2, C2, passed = s._admit_retrial(r, v, Cv, ok, TH2, TH5, THD)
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
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD)
    assert not passed.any() and not ok[i] and ok.sum() == s.n_stars - 1
    assert s.admit_retrial_state[i] == 2 and s.admit_retrial_chi2[i] > TH5 and np.isfinite(s.admit_retrial_v[i]).all()
    assert v2 is v                                              # nothing passed: no copy, nothing changed


def test_one_readmission_only():
    """A star emptied again after its readmission gets no second trial: state 4, ok_star False."""
    s, r = _setup(); i = 3; _empty(s, i)
    s._admit_retrial_arrays()[i] = 1
    ok = np.ones(s.n_stars, bool)
    v2, C2, passed = s._admit_retrial(r, s.v_survey.copy(), s.C_survey.copy(), ok, TH2, TH5, THD)
    assert not passed.any() and not ok[i] and s.admit_retrial_state[i] == 4 and np.isnan(s.admit_retrial_chi2[i])


def test_stars_with_detections_untouched():
    """No star with a detection in use is a candidate; a star with no initial alignment detection is not either."""
    s, r = _setup(); ok = np.ones(s.n_stars, bool)
    v = s.v_survey.copy()
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD)
    assert v2 is v and not passed.any() and ok.all() and (s.admit_retrial_state == 0).all()
    i = 3; _empty(s, i)
    for d in s._img_data.values():
        d['use_for_align_init'] = d['use_for_align_init'] & (d['sidx'] != i)
    v2, C2, passed = s._admit_retrial(r, v, s.C_survey.copy(), ok, TH2, TH5, THD)
    assert not passed.any() and ok.all() and s.admit_retrial_state[i] == 0
