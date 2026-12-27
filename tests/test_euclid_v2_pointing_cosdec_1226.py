"""Euclid v2 frame: the pointing term of the position variance is on the SKY (audit review 186 item 2b, 187 item 3).

image_transformations.csv stores the RA shift and its error in the RA COORDINATE (sigma_dra0_mas = sqrt of the covariance
of (ra0_final - ra0) x 3.6e6), not on the sky.  euclid_v2.Frame.s_pt used it as sky px, so the RA part was too large by
1 / cos(dec).  What is written is NOT changed; the reader applies cos(dec)."""
from types import SimpleNamespace

import numpy as np
import pytest

from bp3m.pipeline.euclid_v2 import Frame


def _row(dec, s_ra, s_dec, ps=50.0):
    return SimpleNamespace(a=1.0, b=0.0, c=0.0, d=1.0, pixel_scale_mas=ps, ra0_final=10.0, dec0_final=dec, Xo_pivot=2048.0,
                           Yo_pivot=2048.0, sigma_dra0_mas=s_ra, sigma_ddec0_mas=s_dec, sigma_a=1e-6, sigma_b=1e-6,
                           sigma_c=1e-6, sigma_d=1e-6)


def test_equator_unchanged():
    """Guard: at dec 0 the value is the old one (passes before and after the change)."""
    f = Frame(_row(0.0, 0.6, 0.4))
    assert f.s_pt == pytest.approx(np.hypot(0.6, 0.4) / np.sqrt(2) / 50.0, rel=1e-12)


@pytest.mark.parametrize('dec', [-72.0, 72.0, -45.0])
def test_ra_part_gets_cos_dec(dec):
    f = Frame(_row(dec, 0.6, 0.4)); c = np.cos(np.radians(dec))
    assert f.s_pt == pytest.approx(np.sqrt(((0.6 * c) ** 2 + 0.4 ** 2) / 2) / 50.0, rel=1e-12)


@pytest.mark.parametrize('dec', [0.0, -30.0, -72.0, 85.0])
def test_isotropic_sky_error_gives_the_same_px_at_any_declination(dec):
    """The same pointing error on the sky (s mas in both directions) is stored as s / cos(dec) in RA: s_pt must not depend
    on the declination."""
    s = 0.5; f = Frame(_row(dec, s / np.cos(np.radians(dec)), s))
    assert f.s_pt == pytest.approx(s / 50.0, rel=1e-12)


def test_var_frame_at_the_pivot_is_the_pointing_term():
    f = Frame(_row(-72.0, 0.6, 0.4)); c = np.cos(np.radians(-72.0))
    assert float(f.var_frame(np.array([2048.0]), np.array([2048.0]))[0]) == pytest.approx((((0.6 * c) ** 2 + 0.4 ** 2) / 2) / 50.0 ** 2, rel=1e-12)
