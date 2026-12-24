"""Audit POP-05 (12-24): an image with NO alignment detection and a wide prior must not change any star or any other image
through its astrometry-only detections.  Synthetic field of tests/test_cte_popfit_v2.FakeSolver, real _joint_solve_pop."""
import copy
import os

import numpy as np
import pytest

from tests.test_cte_popfit_v2 import FakeSolver, SIG_PM, SIG_PLX
from bp3m.pipeline import run_pop_fit as rp

J = 3          # the image made unconstrained
N_AST = 9
SHIFT = 30.0   # px: its prior centre is this far from the truth


def _make(with_ast, prior_sigma=100.0, shift=SHIFT):
    s = FakeSolver(seed=5, fit_chip_offset=False)
    img = s.image_names[J]; d = s._img_data[img]
    d['use_for_fit'] = np.zeros(d['n'], bool)
    ua = np.zeros(d['n'], bool)
    if with_ast:
        ua[:N_AST] = True
    d['use_for_astrom'] = ua
    d['r_prior'] = d['r_prior'].copy(); d['r_prior'][4:6] += shift
    pri = d['C_r_prior_inv'].copy(); pri[4, 4] = pri[5, 5] = prior_sigma ** -2; d['C_r_prior_inv'] = pri
    return s


def _run(s, n=6):
    m = np.flatnonzero(s.member); mu = np.zeros(2)
    r = np.concatenate([s._img_data[i]['r_prior'] for i in s.image_names])
    for _ in range(n):
        r, mu, C_sh, C_vT, a, _ = rp._joint_solve_pop(s, s.image_names, m, mu, SIG_PM, 0.0, SIG_PLX, np.eye(2) / 0.5 ** 2,
                                                      np.zeros(2), r)[:6]
    return r, mu, C_sh, C_vT, a


def _max_shift(mode, monkeypatch, **kw):
    if mode is None:
        monkeypatch.delenv('BP3M_POP_ASTROM_IMGCOV', raising=False)
    else:
        monkeypatch.setenv('BP3M_POP_ASTROM_IMGCOV', mode)
    sa, sb = _make(True, **kw), _make(False, **kw)
    ra, mua, Ca, CvA, aa = _run(sa); rb, mub, Cb, CvB, ab = _run(sb)
    nr = sa.N_R; other = np.ones(len(ra), bool); other[J * nr:(J + 1) * nr] = False
    sig_r = np.sqrt(np.diag(Cb)[:len(rb)]); ok = other & (sig_r > 0)
    d_img = np.max(np.abs(ra - rb)[ok] / sig_r[ok])
    sig_a = np.sqrt(np.diagonal(CvB, axis1=1, axis2=2)); oka = sig_a > 0
    d_star = np.max(np.abs(aa - ab)[oka] / sig_a[oka])
    d_mu = np.max(np.abs(mua - mub) / np.sqrt(np.diag(Cb)[len(rb):len(rb) + 2]))
    return d_img, d_star, d_mu, sa


def test_default_is_the_old_behaviour_and_shows_the_bug(monkeypatch):
    """Switch off: the nine detections move stars by many sigma (this is POP-05; the numbers of 'off' must not change)."""
    d_img, d_star, d_mu, s = _max_shift(None, monkeypatch)
    assert d_star > 5.0
    assert rp.no_align_images(s, s.image_names)[0][:2] == (s.image_names[J], N_AST)


@pytest.mark.parametrize('mode', ['noalign', 'all'])
def test_unconstrained_image_changes_nothing(mode, monkeypatch):
    d_img, d_star, d_mu, s = _max_shift(mode, monkeypatch)
    assert d_img < 1e-3 and d_star < 1e-3 and d_mu < 1e-3, (d_img, d_star, d_mu)
    rec = s._pop_astrom_imgcov
    assert rec['mode'] == mode and rec['images'][s.image_names[J]][0] == N_AST and rec['images'][s.image_names[J]][2] < 1e-3


def test_tight_prior_image_keeps_its_detections(monkeypatch):
    """Euclid-like case: no alignment detection, but a prior far tighter than the measurement -> weight kept."""
    monkeypatch.setenv('BP3M_POP_ASTROM_IMGCOV', 'noalign')
    s = _make(True, prior_sigma=1e-4, shift=0.0)
    img = s.image_names[J]; s._img_data[img]['C_r_prior_inv'][:4, :4] = np.eye(4) / 1e-9 ** 2
    _run(s, n=2)
    assert s._pop_astrom_imgcov['images'][img][2] > 0.99


def test_bad_mode_is_refused(monkeypatch):
    monkeypatch.setenv('BP3M_POP_ASTROM_IMGCOV', 'yes')
    with pytest.raises(ValueError):
        rp._pop_astrom_imgcov_mode()


def test_image_r_cov_zero_information_direction():
    H = np.diag([4e8, 0.0, 4e-8]); C = rp._image_r_cov(H)
    assert np.isclose(C[0, 0], 2.5e-9) and C[1, 1] >= 1e29 and np.isclose(C[2, 2], 2.5e7)
