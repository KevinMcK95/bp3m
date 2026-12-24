"""BP3M_GAIA_TEST_STAT (12-24, audit eighteenth review): 'sum' is the test as it was; 'sub' divides by C_prior - C_fit."""
import numpy as np
import pytest
from scipy.stats import chi2
from bp3m import solver as S


def _one(D, h, n=1):
    """Prior N(0, I5); HST measures component 2 with error h at D prior sigma.  Returns delta, C_fit, C_prior."""
    Cp = np.eye(5); P = np.eye(5); P[2, 2] += h ** -2; Cf = np.linalg.inv(P); v = Cf @ (np.eye(5)[2] * D / h ** 2)
    return np.tile(v, (n, 1)), np.tile(Cf, (n, 1, 1)), np.tile(Cp, (n, 1, 1))


def test_switch(monkeypatch):
    monkeypatch.delenv('BP3M_GAIA_TEST_STAT', raising=False); monkeypatch.delenv('BP3M_ADMIT_RETRIAL', raising=False)
    assert S.gaia_test_stat() == 'sum'
    monkeypatch.setenv('BP3M_GAIA_TEST_STAT', 'sub')
    with pytest.raises(ValueError):
        S.gaia_test_stat()                                 # needs the retrial switch
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '1'); assert S.gaia_test_stat() == 'sub'
    monkeypatch.setenv('BP3M_GAIA_TEST_STAT', 'x')
    with pytest.raises(ValueError):
        S.gaia_test_stat()


def test_sum_is_the_old_formula():
    rng = np.random.default_rng(1); n = 50
    A = rng.normal(size=(n, 5, 5)); Cp = A @ np.swapaxes(A, 1, 2) + np.eye(5); B = rng.normal(size=(n, 5, 5)); Cf = B @ np.swapaxes(B, 1, 2) * 0.1 + 0.01 * np.eye(5)
    d = rng.normal(size=(n, 5)); old = np.einsum('ni,nij,nj->n', d, np.linalg.inv(Cf + Cp), d)
    assert np.array_equal(S.gaia_test_chi2(d, Cf, Cp, np.zeros(n, bool), 'sum'), old)


@pytest.mark.parametrize('h', [0.1, 0.5, 1.0, 1.5, 2.0])
def test_sub_is_the_hst_only_test(h):
    """One informative direction: the statistic is D^2 / (1 + h^2) at 1 degree of freedom (HST alone against Gaia),
    returned at the same tail probability for 5 degrees of freedom."""
    for D in (2.0, 4.0, 6.0):
        d, Cf, Cp = _one(D, h); got = S.gaia_test_chi2(d, Cf, Cp, np.zeros(1, bool), 'sub')[0]
        want = chi2.isf(chi2.sf(D ** 2 / (1 + h ** 2), 1), 5)
        assert np.isclose(got, want, rtol=1e-6), (h, D, got, want)


def test_power_sum_weak_sub_not():
    """The audit's table: with HST alone as precise as Gaia (h = 1) the old statistic lets a 9 sigma error pass the
    1 % limit of 5 degrees of freedom; the new one fails it from about 3.6 sigma."""
    lim = chi2.isf(0.01, 5); z = np.zeros(1, bool)
    d, Cf, Cp = _one(9.0, 1.0); assert S.gaia_test_chi2(d, Cf, Cp, z, 'sum')[0] < lim < S.gaia_test_chi2(d, Cf, Cp, z, 'sub')[0]
    d, Cf, Cp = _one(3.0, 1.0); assert S.gaia_test_chi2(d, Cf, Cp, z, 'sub')[0] < lim
    d, Cf, Cp = _one(4.0, 1.0); assert S.gaia_test_chi2(d, Cf, Cp, z, 'sub')[0] > lim


def test_sub_null_distribution_is_calibrated():
    """HST-only values drawn from the model: the returned statistic has the 5-dof tail (1 % above the 1 % limit)."""
    rng = np.random.default_rng(3); n = 40000; h = np.array([0.3, 0.5, 1.0, 2.0, 0.8])
    truth = rng.normal(size=(n, 5)); hst = truth + h * rng.normal(size=(n, 5))
    Cf1 = np.diag(1 / (1 + h ** -2)); fit = hst * (h ** -2) / (1 + h ** -2)
    got = S.gaia_test_chi2(fit, np.tile(Cf1, (n, 1, 1)), np.tile(np.eye(5), (n, 1, 1)), np.zeros(n, bool), 'sub')
    frac = (got > chi2.isf(0.01, 5)).mean(); assert 0.008 < frac < 0.012, frac
    old = S.gaia_test_chi2(fit, np.tile(Cf1, (n, 1, 1)), np.tile(np.eye(5), (n, 1, 1)), np.zeros(n, bool), 'sum')
    assert (old > chi2.isf(0.01, 5)).mean() < 0.001          # the old statistic is far too small under the same model


def test_sub_untestable_and_two_parameter():
    d, Cf, Cp = _one(50.0, 30.0)                              # HST removes 0.1 % of the prior variance: not testable
    assert S.gaia_test_chi2(d, Cf, Cp, np.zeros(1, bool), 'sub')[0] == 0.0
    # two-parameter star: only the position block is used; a huge PM difference against a diffuse PM prior is ignored
    Cp = np.diag([1., 1., 1e6, 1e6, 1e6])[None]; Cf = np.diag([0.2, 0.2, 0.5, 0.5, 1e6])[None]; dl = np.array([[0.5, -0.3, 40., 40., 0.]])
    got = S.gaia_test_chi2(dl, Cf, Cp, np.ones(1, bool), 'sub')[0]
    assert np.isclose(got, 0.25 / 0.8 + 0.09 / 0.8, rtol=1e-9)
