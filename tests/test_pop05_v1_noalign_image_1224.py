"""Audit POP-05, v1/v2 part (12-24): in the joint alignment an image with NO alignment detection must not change any star
through its astrometry-only detections (opt-in BP3M_ASTROM_IMGCOV=noalign).  Real BP3MSolver._solve_one_pass on the linear
problem of tests/test_sibling_paths."""
import numpy as np
import pytest

from bp3m import solver as S
from bp3m.solver import BP3MSolver
from tests import test_sibling_paths as TSP

N_AST = 6


def _make(with_ast, prior_sigma=5000.0, shift=30.0):
    s = TSP._prep_v1(TSP._problem(3)); s._sib_groups = []
    img = s.image_names[-1]; d = s._img_data[img]               # the lone exposure of the third visit
    d['use_for_fit'] = np.zeros(d['n'], bool)
    ua = np.zeros(d['n'], bool)
    if with_ast:
        ua[:N_AST] = True
    d['use_for_astrom'] = ua
    d['r_prior'] = d['r_prior'].copy(); d['r_prior'][4:6] = s.r_true[img][4:6] + shift
    P = d['C_r_prior_inv'].copy(); P[4, 4] = P[5, 5] = prior_sigma ** -2; d['C_r_prior_inv'] = P
    for n in s.image_names[:-1]:
        s._img_data[n]['use_for_astrom'] = s._img_data[n]['use_for_fit'].copy()
    return s, img


def _solve(s):
    r = np.concatenate([s._img_data[n]['r_prior'] for n in s.image_names])
    for _ in range(3):
        r, C, a, K, CvT = BP3MSolver._solve_one_pass(s, r)[:5]
    return r, C, a, CvT


def _shifts(mode, monkeypatch, **kw):
    if mode is None:
        monkeypatch.delenv('BP3M_ASTROM_IMGCOV', raising=False)
    else:
        monkeypatch.setenv('BP3M_ASTROM_IMGCOV', mode)
    (sa, img), (sb, _) = _make(True, **kw), _make(False, **kw)
    ra, Ca, aa, CvA = _solve(sa); rb, Cb, ab, CvB = _solve(sb)
    nr = sa.N_R; other = np.ones(len(rb), bool); other[-nr:] = False
    d_img = np.max(np.abs(ra - rb)[other] / np.sqrt(np.diag(Cb))[other])
    sg = np.sqrt(np.diagonal(CvB, axis1=1, axis2=2))
    d_star = np.max(np.abs(aa - ab) / sg)
    d_sig = np.max(np.abs(np.sqrt(np.diagonal(CvA, axis1=1, axis2=2)) / sg - 1.0))
    return d_img, d_star, d_sig, sa, img


def test_off_is_the_old_behaviour(monkeypatch):
    """Default: the other images do not move (alignment-only Schur sums), but the stars do: this is the v1 form of POP-05."""
    d_img, d_star, d_sig, s, img = _shifts(None, monkeypatch)
    assert d_img < 1e-6
    assert d_star > 5.0
    assert s._astrom_imgcov == {'mode': 'off', 'images': {}}


def test_noalign_leaves_stars_and_images_unchanged(monkeypatch):
    d_img, d_star, d_sig, s, img = _shifts('noalign', monkeypatch)
    assert d_img < 1e-6 and d_star < 1e-3 and d_sig < 1e-3, (d_img, d_star, d_sig)
    assert s._astrom_imgcov['images'][img][0] == N_AST and s._astrom_imgcov['images'][img][1] < 1e-3


def test_noalign_keeps_detections_of_a_tight_prior_image(monkeypatch):
    monkeypatch.setenv('BP3M_ASTROM_IMGCOV', 'noalign')
    s, img = _make(True, prior_sigma=1e-3, shift=0.0)
    s._img_data[img]['C_r_prior_inv'][:4, :4] = np.eye(4) / 1e-9 ** 2
    _solve(s)
    assert s._astrom_imgcov['images'][img][1] > 0.99


def test_noalign_does_not_touch_images_with_alignment_detections(monkeypatch):
    """Same numbers as off when every image has alignment detections."""
    s1 = TSP._prep_v1(TSP._problem(4)); s2 = TSP._prep_v1(TSP._problem(4)); s1._sib_groups = []; s2._sib_groups = []
    monkeypatch.delenv('BP3M_ASTROM_IMGCOV', raising=False); o1 = _solve(s1)
    monkeypatch.setenv('BP3M_ASTROM_IMGCOV', 'noalign'); o2 = _solve(s2)
    assert all(np.array_equal(x, y) for x, y in zip(o1, o2)) and s2._astrom_imgcov['images'] == {}


def test_bad_mode_is_refused(monkeypatch):
    monkeypatch.setenv('BP3M_ASTROM_IMGCOV', '1')
    with pytest.raises(ValueError):
        S.astrom_imgcov_mode()
