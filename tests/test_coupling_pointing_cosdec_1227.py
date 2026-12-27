"""12-27 (audit reviews 186, 187 item 2; author reply R427): the pointing width of the sibling / pair / Euclid group coupling is
a width ON THE SKY (the Euclid group value was measured on tangent-plane residuals), while the solver's r[4] is the shift of
the RA COORDINATE (ra0_current -= r[4] / 3.6e6).  The map from the coupled parameters to r must therefore carry 1 / cos(dec)
on the RA pointing term.  At dec 0 nothing may change; rotation, scale, skew, declination and chip terms never change."""
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m.solver import BP3MSolver   # noqa: E402


def _G(dec, chip=True, n_chip=2, rot=33.0, s=1.0007):
    stub = types.SimpleNamespace(N_CHIP=n_chip)
    return BP3MSolver._sibling_param_map(stub, {'orig_rot_deg': rot, 'initial_scale_ratio': s, 'dec0': dec, 'dec0_current': dec}, chip)


@pytest.mark.parametrize('chip', [True, False])
def test_equator_map_is_unchanged(chip):
    G = _G(0.0, chip)
    assert G[4, 4] == 1.0 and G[5, 5] == 1.0                      # exact: the guard that nothing changes at dec 0


@pytest.mark.parametrize('dec', [-72.0, -60.0, 30.0, 66.0])
def test_ra_pointing_carries_one_over_cosdec(dec):
    G = _G(dec); G0 = _G(0.0)
    assert G[4, 4] == pytest.approx(1.0 / np.cos(np.radians(dec)), rel=1e-12)
    assert G[5, 5] == 1.0
    M = np.ones_like(G, bool); M[4, 4] = False
    assert np.array_equal(G[M], G0[M])                            # every other element as at the equator


@pytest.mark.parametrize('dec', [0.0, -60.0, -72.0])
def test_stated_width_is_the_sky_width(dec):
    """Coupled-parameter deviations of 0.2 mas in both pointing terms map to an RA COORDINATE deviation whose sky size is 0.2 mas."""
    G = _G(dec); d = np.zeros(G.shape[0]); d[4] = d[5] = 0.2
    r = G @ d
    assert r[4] * np.cos(np.radians(dec)) == pytest.approx(0.2, rel=1e-12) and r[5] == pytest.approx(0.2, rel=1e-12)


def test_group_precision_in_ra_scales_with_cos2():
    """Two images with no own prior: the coupling's precision on the RA coordinate is cos^2(dec) of the equator's; declination equal."""
    def prec(dec):
        nr = 8; names = ['a', 'b']
        stub = types.SimpleNamespace(N_R=nr, N_CHIP=2, image_names=names, _SIB_PARAM_NAMES=BP3MSolver._SIB_PARAM_NAMES,
                                     images={n: {'orig_rot_deg': 0.0, 'initial_scale_ratio': 1.0, 'dec0': dec, 'dec0_current': dec} for n in names},
                                     _img_data={n: {'C_r_prior_inv': np.zeros((nr, nr))} for n in names})
        stub._sib_coupled_idx = lambda chip=True: np.arange(6)
        stub._sibling_param_map = lambda meta, chip=True, **k: BP3MSolver._sibling_param_map(stub, meta, chip, **k)
        stub._sibling_param_var = lambda w, chip=True: BP3MSolver._sibling_param_var(stub, w, chip)
        w = {'sigma_rot_deg': 1e-3, 'sigma_scale': 1e-5, 'sigma_skew': 1e-5, 'sigma_pointing_mas': 0.2, 'sigma_chip_px': [0.0, 0.0]}
        return np.asarray(BP3MSolver._sibling_group_precision(stub, [0, 1], w, chip=False))
    D0, D = prec(0.0), prec(-60.0); c2 = np.cos(np.radians(-60.0)) ** 2
    assert D0[4, 4] > 0
    assert D[4, 4] == pytest.approx(c2 * D0[4, 4], rel=1e-9) and D[5, 5] == pytest.approx(D0[5, 5], rel=1e-12)
    assert D[0, 0] == pytest.approx(D0[0, 0], rel=1e-12)


# ---- audit review 192 item 4: a (own prior in the same unit), b (header declination), c, d (members at different tangent points), e (pole)
from bp3m.solver import _make_image_prior, _pointing_cosdec, POLE_GUARD_DEG   # noqa: E402


def _meta(dec, on_sky=False, pt=1.0, **k):
    m = {'orig_rot_deg': 0.0, 'initial_scale_ratio': 1.0, 'dec0': dec, 'sigma_rot_deg': 1e-2, 'sigma_scale': 1e-4, 'sigma_skew': 1e-4,
         'sigma_pointing': pt}
    if on_sky: m['sigma_pointing_on_sky'] = True
    m.update(k); return m


@pytest.mark.parametrize('dec', [0.0, -60.0, -72.0])
def test_a_own_prior_without_the_mark_is_unchanged(dec):
    """HST and every image without sigma_pointing_on_sky: the prior on r[4] is sigma^-2 exactly, at any declination."""
    _, P = _make_image_prior(_meta(dec, pt=5000.0))
    assert P[4, 4] == 5000.0 ** -2 and P[5, 5] == 5000.0 ** -2


@pytest.mark.parametrize('dec', [0.0, -60.0, -72.0, 80.0])
def test_a_own_prior_on_the_sky_is_the_couplings_unit(dec):
    """With the mark the own prior, taken to the coupling's space by G^-1, is the stated width in BOTH pointing terms: prior and
    coupling are in one unit (before: cos(dec) x 1.0 mas against a 0.22 mas coupling; equal at |dec| = 77, an error above)."""
    m = _meta(dec, on_sky=True, pt=1.0); _, P = _make_image_prior(m)
    G = BP3MSolver._sibling_param_map(types.SimpleNamespace(N_CHIP=0), m, False); Gi = np.linalg.inv(G)
    Tth = Gi @ np.linalg.inv(P[:6, :6]) @ Gi.T
    assert Tth[4, 4] == pytest.approx(1.0, rel=1e-12) and Tth[5, 5] == pytest.approx(1.0, rel=1e-12)
    if dec == 0.0: assert P[4, 4] == 1.0                               # exact at the equator


def test_a_euclid_loader_sets_the_mark_and_no_other_survey():
    import inspect
    from bp3m import data_loader_ground as DG
    src = inspect.getsource(DG)
    assert src.count("'sigma_pointing_on_sky': True") == 1 and "startswith('euclid')" in src[src.index("'sigma_pointing_on_sky': True"):][:120]


def test_b_header_declination_not_the_updated_one():
    m = _meta(-60.0, on_sky=True, dec0_current=-10.0, dec0_final=-10.0)
    assert _pointing_cosdec(m) == pytest.approx(0.5, rel=1e-12)


def _group(decs, on_sky, pt, w_pt=0.2):
    nr = 6; names = [f'i{k}' for k in range(len(decs))]; metas = {n: _meta(d, on_sky=on_sky, pt=pt) for n, d in zip(names, decs)}
    stub = types.SimpleNamespace(N_R=nr, N_CHIP=0, image_names=names, _SIB_PARAM_NAMES=BP3MSolver._SIB_PARAM_NAMES, images=metas,
                                 _img_data={n: {'C_r_prior_inv': _make_image_prior(metas[n])[1]} for n in names})
    stub._sib_coupled_idx = lambda chip=True: np.arange(6)
    stub._sibling_param_map = lambda meta, chip=True, **k: BP3MSolver._sibling_param_map(stub, meta, chip, **k)
    stub._sibling_param_var = lambda w, chip=True: BP3MSolver._sibling_param_var(stub, w, chip)
    w = {'sigma_rot_deg': 1e-3, 'sigma_scale': 1e-5, 'sigma_skew': 1e-5, 'sigma_pointing_mas': w_pt, 'sigma_chip_px': [0.0, 0.0]}
    D = np.asarray(BP3MSolver._sibling_group_precision(stub, list(range(len(names))), w, chip=False))
    P = np.zeros_like(D)
    for a, n in enumerate(names): P[a*nr:(a+1)*nr, a*nr:(a+1)*nr] = stub._img_data[n]['C_r_prior_inv']
    return D, np.linalg.inv(D + P), [BP3MSolver._sibling_param_map(stub, metas[n], False) for n in names]


def _checks(decs, on_sky, pt, w_pt=0.2):
    """Full prior (own + coupling) of the group: each member keeps exactly its own prior; the DIFFERENCE of two members' sky
    pointing has variance 2 x sigma_sib^2 in declination and close to it in RA."""
    D, C, G = _group(decs, on_sky, pt, w_pt); nr = 6
    _d = 1.0 / np.sqrt(np.diag(C)); _Cn = _d[:, None] * (0.5 * (C + C.T)) * _d[None, :]        # scaled to unit diagonal: the terms span 1e-8 .. 2.5e7,
    assert np.linalg.eigvalsh(_Cn).min() > 0                                                    # an unscaled eigenvalue test fails on rounding (-1.6e-9 of 2.5e7)
    own = [(pt / np.cos(np.radians(d))) ** 2 if on_sky else pt ** 2 for d in decs]
    for a in range(len(decs)): assert C[a*nr + 4, a*nr + 4] == pytest.approx(own[a], rel=1e-6) and C[a*nr + 5, a*nr + 5] == pytest.approx(pt ** 2, rel=1e-6)
    c0, c1 = np.cos(np.radians(decs[0])), np.cos(np.radians(decs[1]))
    v_ra = c0 ** 2 * C[4, 4] + c1 ** 2 * C[nr + 4, nr + 4] - 2 * c0 * c1 * C[4, nr + 4]      # var of the sky RA difference
    v_de = C[5, 5] + C[nr + 5, nr + 5] - 2 * C[5, nr + 5]
    return v_ra, v_de


def test_c_two_euclid_members_02_deg_apart_at_dec_72():
    v_ra, v_de = _checks([-72.0, -72.2], on_sky=True, pt=1.0)
    assert v_de == pytest.approx(2 * 0.2 ** 2, rel=1e-6) and v_ra == pytest.approx(2 * 0.2 ** 2, rel=1e-6)


def test_d_hst_group_at_different_tangent_points_does_not_stop():
    """HST own prior 5000 mas in the COORDINATE: on the sky the members differ by ~2 % in variance at dec -72 over 0.2 deg.
    The builder must not stop; declination exact; RA: the coupling is not tighter than stated, and looser by at most the
    members' difference (5000^2 x (cos^2 - cos^2) ~ (720 mas)^2 here, harmless against 5000 and said in the code)."""
    v_ra, v_de = _checks([-72.0, -72.2], on_sky=False, pt=5000.0)
    assert v_de == pytest.approx(2 * 0.2 ** 2, rel=1e-4)
    c0, c1 = np.cos(np.radians(-72.0)), np.cos(np.radians(-72.2))
    assert v_ra >= 2 * 0.2 ** 2 * (1 - 1e-6) and v_ra <= 2 * 0.2 ** 2 + 5000.0 ** 2 * (c0 ** 2 - c1 ** 2) * (1 + 1e-6)


def test_d_hst_group_at_one_tangent_point_is_exact():
    v_ra, v_de = _checks([-72.0, -72.0], on_sky=False, pt=5000.0)
    assert v_ra == pytest.approx(2 * 0.2 ** 2, rel=1e-4) and v_de == pytest.approx(2 * 0.2 ** 2, rel=1e-4)


@pytest.mark.parametrize('dec', [89.95, -89.99, 90.0, float('nan')])
def test_e_near_the_pole_is_an_error_with_a_text(dec):
    with pytest.raises(ValueError, match='within 0.1 deg of a pole'):
        _G(dec)
    with pytest.raises(ValueError, match='within 0.1 deg of a pole'):
        _make_image_prior(_meta(dec, on_sky=True))
    _make_image_prior(_meta(dec if dec == dec else 0.0, pt=5000.0))          # without the mark: no use of the declination, no error


def test_e_just_inside_the_guard_works():
    assert _G(POLE_GUARD_DEG)[4, 4] == pytest.approx(1.0 / np.cos(np.radians(POLE_GUARD_DEG)))


# ---- audit review 193 items 2-4: an HST group (own prior in the coordinate) keeps its RA coupling for a normal dither
@pytest.mark.parametrize('sep_arcsec', [1.0, 10.0, 60.0, 600.0])
def test_193_hst_members_apart_keep_the_stated_ra_coupling(sep_arcsec, capsys):
    """Two HST members (own prior 5000 mas in the COORDINATE) apart in declination at dec -72.

    THE MARK WAS CHANGED AFTER A FAILURE (audit review 194 item 1, decision (i); 12-27).  First form (review 193 item 4): the
    variance of the SKY difference of the two RA pointings = 2 sigma^2 within 2 %, at 1 arcsec and 10 arcmin.  At 10 arcmin
    it gave 191.6 for 0.08 with the cure in.  Ground of the change, algebra and not a number looked for: one coordinate shift
    is two different sky shifts at two declinations, so  var(sky difference) = 2 sigma^2 + (cos_a - cos_b)^2 x cov(r_a, r_b)
    exactly, and the second term is the 5000 mas prior on the visit's COMMON coordinate shift; no form that keeps HST's prior
    in the coordinate can remove it.  The mark now: coordinate difference x cos(group) has variance 2 sigma^2 to 1e-6 at 1,
    10, 60 and 600 arcsec; declination exact; own priors exact (in _checks); the identity above to 1e-6; the sky value and
    the geometric term are printed.  The code before the cure (e6928fc) fails this mark too (71 and 42,574 for 0.08)."""
    decs = [-72.0, -72.0 - sep_arcsec / 3600.0]
    v_ra, v_de = _checks(decs, on_sky=False, pt=5000.0)
    D, C, G = _group(decs, False, 5000.0); nr = 6
    c0, c1 = np.cos(np.radians(decs)); cg = np.cos(np.radians(np.mean(decs)))
    v_co = cg ** 2 * (C[4, 4] + C[nr + 4, nr + 4] - 2 * C[4, nr + 4]); geo = (c0 - c1) ** 2 * C[4, nr + 4]
    with capsys.disabled():
        print(f'\n[HST group, dec -72, members {sep_arcsec:g} arcsec apart] coordinate difference x cos(group): {v_co:.8f} (2 sigma^2 = 0.08) | '
              f'sky difference: {v_ra:.4f} | geometric term: {geo:.4f}')
    assert v_co == pytest.approx(2 * 0.2 ** 2, rel=1e-6)
    assert v_de == pytest.approx(2 * 0.2 ** 2, rel=1e-4)
    assert v_ra == pytest.approx(v_co + geo, rel=1e-3)       # sky value = the coupling's 2 sigma^2 + the geometric term (C[4, nr+4] ~ the mean's variance)


def test_193_group_mixing_sky_and_coordinate_priors_is_an_error():
    nr = 6; names = ['a', 'b']; metas = {'a': _meta(-60.0, on_sky=True, pt=1.0), 'b': _meta(-60.0, on_sky=False, pt=1.0)}
    stub = types.SimpleNamespace(N_R=nr, N_CHIP=0, image_names=names, _SIB_PARAM_NAMES=BP3MSolver._SIB_PARAM_NAMES, images=metas,
                                 _img_data={n: {'C_r_prior_inv': _make_image_prior(metas[n])[1]} for n in names})
    stub._sib_coupled_idx = lambda chip=True: np.arange(6)
    stub._sibling_param_map = lambda meta, chip=True, **k: BP3MSolver._sibling_param_map(stub, meta, chip, **k)
    stub._sibling_param_var = lambda w, chip=True: BP3MSolver._sibling_param_var(stub, w, chip)
    w = {'sigma_rot_deg': 1e-3, 'sigma_scale': 1e-5, 'sigma_skew': 1e-5, 'sigma_pointing_mas': 0.2, 'sigma_chip_px': [0.0, 0.0]}
    with pytest.raises(ValueError, match='mixes'):
        BP3MSolver._sibling_group_precision(stub, [0, 1], w, chip=False)


def test_194_condition_and_cosine_ratio_are_said():
    import inspect
    from bp3m import hst_prior as HP, solver as SV
    assert 'CONDITION BEFORE PRODUCTION USE' in HP.__doc__ and 'sigma_pointing_on_sky' in HP.__doc__
    assert 'largest ratio of cos(dec) among the members of a group' in inspect.getsource(SV.BP3MSolver._build_sibling_couplings)
