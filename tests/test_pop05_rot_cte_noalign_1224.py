"""Audit POP-05 (12-24), rotation population fit and CTE alignment: with BP3M_POP_ASTROM_IMGCOV=noalign an image with no
alignment detection and a wide prior changes nothing through its astrometry-only detections; off keeps the old numbers
(the bitwise-old tests of test_sibling_paths cover 'off' against the pre-change modules)."""
import numpy as np
import pytest

from tests import test_sibling_paths as TSP
from bp3m.pipeline import run_alignment_cte as RAC
from bp3m.pipeline import run_pop_fit_rotation as RPR

N_AST = 6


def _make(with_ast, two_tier=False):
    s = TSP._problem(5, n_chip=2); s._sib_groups = []
    if two_tier:
        s._use_two_tier = True
    img = s.image_names[-1]; d = s._img_data[img]
    d['use_for_fit'] = np.zeros(d['n'], bool)
    ua = np.zeros(d['n'], bool)
    if with_ast:
        ua[:N_AST] = True
    d['use_for_astrom'] = ua
    d['r_prior'] = d['r_prior'].copy(); d['r_prior'][4:6] = s.r_true[img][4:6] + 30.0
    P = d['C_r_prior_inv'].copy(); P[4, 4] = P[5, 5] = 5000.0 ** -2; d['C_r_prior_inv'] = P
    for n in s.image_names[:-1]:
        s._img_data[n]['use_for_astrom'] = s._img_data[n]['use_for_fit'].copy()
    return s


def _rot(s):
    rot = np.random.default_rng(6).normal(0, 0.05, (s.n_stars, 2))
    r = np.concatenate([s._img_data[n]['r_prior'] for n in s.image_names]); mu = np.array([0.1, -0.2])
    for _ in range(4):
        o = TSP._run_rot(RPR, s, r, mu, rot); r, mu = o[0], o[1]
    return r, mu, o[4], o[5], o[6]            # r, mu, C_shared, C_vT, a


def _cte(s):
    r = np.concatenate([s._img_data[n]['r_prior'] for n in s.image_names]); mu = np.array([0.1, -0.2])
    o = TSP._run_cte(RAC, s, r, mu)
    return [x for x in o if isinstance(x, np.ndarray) and x.dtype.kind == 'f']


def _rot_shifts(mode, monkeypatch):
    if mode is None:
        monkeypatch.delenv('BP3M_POP_ASTROM_IMGCOV', raising=False)
    else:
        monkeypatch.setenv('BP3M_POP_ASTROM_IMGCOV', mode)
    ra, mua, Ca, CvA, aa = _rot(_make(True)); rb, mub, Cb, CvB, ab = _rot(_make(False))
    nr = 8; nR = len(rb); other = np.ones(nR, bool); other[-nr:] = False
    sd = np.sqrt(np.diag(Cb)); sg = np.sqrt(np.diagonal(CvB, axis1=1, axis2=2))
    return (np.max(np.abs(ra - rb)[other] / sd[:nR][other]), np.max(np.abs(aa - ab) / sg), np.max(np.abs(mua - mub) / sd[nR:nR + 2]))


def test_rotation_off_shows_the_bug(monkeypatch):
    d_img, d_star, d_mu = _rot_shifts(None, monkeypatch)
    assert d_star > 5.0


def test_rotation_noalign_changes_nothing(monkeypatch):
    d_img, d_star, d_mu = _rot_shifts('noalign', monkeypatch)
    assert d_img < 1e-3 and d_star < 1e-3 and d_mu < 1e-3, (d_img, d_star, d_mu)


def _cte_maxdiff(mode, monkeypatch):
    if mode is None:
        monkeypatch.delenv('BP3M_POP_ASTROM_IMGCOV', raising=False)
    else:
        monkeypatch.setenv('BP3M_POP_ASTROM_IMGCOV', mode)
    A = _cte(_make(True, two_tier=True)); B = _cte(_make(False, two_tier=True))
    assert len(A) == len(B) and len(A) >= 2
    return max(float(np.max(np.abs(x - y) / (np.abs(y) + 1e-3))) for x, y in zip(A, B) if x.shape == y.shape and x.size)


def test_cte_two_tier_off_shows_the_bug(monkeypatch):
    assert _cte_maxdiff(None, monkeypatch) > 1e-2


def test_cte_two_tier_noalign_changes_nothing(monkeypatch):
    assert _cte_maxdiff('noalign', monkeypatch) < 1e-5
