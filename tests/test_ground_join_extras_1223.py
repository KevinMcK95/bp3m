"""Audit YE-01 / YE-02 (12-23): faint detections appended to HST images follow the loader's chip rule, with no Y window."""
import numpy as np
import pandas as pd
from bp3m.pipeline.ground_join import extras_for_base

ACS = {'instrument': 'ACS', 'detector': 'WFC'}
UVIS = {'instrument': 'WFC3', 'detector': 'UVIS'}


def _extra(n=1000, seed=0):
    r = np.random.default_rng(seed); y = r.uniform(0, 4096, n)
    return pd.DataFrame({'Gaia_id': np.arange(n), 'X': r.uniform(0, 4096, n), 'Y': y + 3.0, 'X_orig': 0.0, 'Y_orig': y})


def _old_rule(extra, spi):                      # ground_join.py before 12-23, as written
    return extra[(extra.Y >= spi.Y.min() - 300) & (extra.Y <= spi.Y.max() + 300)]


def test_split_halves_take_each_detection_once():
    e = _extra()
    lo, hi = extras_for_base(e, 'img_lo', 'img', ACS), extras_for_base(e, 'img_hi', 'img', ACS)
    assert len(lo) + len(hi) == len(e) and not set(lo.Gaia_id) & set(hi.Gaia_id)
    assert (hi.Y_orig > 2048).all() and (lo.Y_orig <= 2048).all()
    # the old window gave the gap region to both halves (the audit counted 136 of 1000)
    spi_lo, spi_hi = pd.DataFrame({'Y': [50.0, 2040.0]}), pd.DataFrame({'Y': [2060.0, 4050.0]})
    both_old = set(_old_rule(e, spi_lo).Gaia_id) & set(_old_rule(e, spi_hi).Gaia_id)
    assert len(both_old) > 100


def test_uvis_split_is_at_2047():
    e = pd.DataFrame({'Gaia_id': [1, 2], 'Y': [0.0, 0.0], 'Y_orig': [2047.5, 2046.5]})
    assert list(extras_for_base(e, 'i_hi', 'i', UVIS).Gaia_id) == [1] and list(extras_for_base(e, 'i_lo', 'i', UVIS).Gaia_id) == [2]
    assert list(extras_for_base(e, 'i_hi', 'i', ACS).Gaia_id) == []


def test_unsplit_image_keeps_everything():
    e = _extra()
    assert len(extras_for_base(e, 'img', 'img', ACS)) == len(e)
    spi = pd.DataFrame({'Y': [1500.0, 2500.0]})                  # few Gaia stars, short Y range
    assert len(_old_rule(e, spi)) < 0.5 * len(e)                 # what the old window kept


def test_falls_back_to_y_without_y_orig():
    e = _extra().drop(columns='Y_orig')
    lo, hi = extras_for_base(e, 'img_lo', 'img', ACS), extras_for_base(e, 'img_hi', 'img', ACS)
    assert len(lo) + len(hi) == len(e)
