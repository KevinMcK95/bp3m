"""12-03 (user): Gaia DR4 keeps its own reference epoch (2017.5) in the ground / Euclid x,y calibration chain -- never re-epoched to
2016.0.  The gxy / dev_euclid chain propagates Gaia with extract_xy.propagate (Rubin calib_explore, outside this repo) from the table's
epoch (extract_xy.t0_mjd).  Synthetic check: the same star given at 2016.0 (DR3-style table) and at 2017.5 (DR4-style table, position
moved linearly by its PM) lands on the same position at a Euclid epoch; DR3 tables keep exactly the old constant T2016; mixed epochs
and re-epoched DR4 tables are refused (gxy.common.check_dr4)."""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

XY = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/Rubin/LSST/calib_explore/xy')
GXY = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal/dev_euclid')
pytestmark = pytest.mark.skipif(not (XY / 'extract_xy.py').exists() or not (GXY / 'gxy' / 'common.py').exists(),
                                reason='gxy / Rubin extraction code not on this machine')

NM = ['ra', 'dec', 'parallax', 'pmra', 'pmdec']
MAS = 3.6e6


@pytest.fixture(scope='module')
def EX():
    for p in (str(XY.parent), str(XY)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module('extract_xy')


def _row(ra, dec, plx, pmra, pmdec, epoch=None):
    d = dict(ra=[ra], dec=[dec], parallax=[plx], pmra=[pmra], pmdec=[pmdec], sol=[5])
    for n in NM:
        d[f'{n}_error'] = [0.1]
    for i in range(5):
        for j in range(i + 1, 5):
            d[f'{NM[i]}_{NM[j]}_corr'] = [0.0]
    if epoch is not None:
        d['ref_epoch'] = [epoch]
    return pd.DataFrame(d)


def test_t0_dr3_is_exactly_the_old_constant(EX):
    assert EX.t0_mjd(_row(10, 20, 1, 2, 3)) == EX.T2016                     # no ref_epoch column
    assert EX.t0_mjd(_row(10, 20, 1, 2, 3, 2016.0)) == EX.T2016             # DR3 tables: 2016.0
    assert EX.t0_mjd(_row(10, 20, 1, 2, 3).iloc[:0]) == EX.T2016
    assert EX.t0_mjd(_row(10, 20, 1, 2, 3, 2017.5)) == pytest.approx(57936.375, abs=1e-9)


def test_same_star_2016_vs_2017p5_same_position_at_euclid_epoch(EX):
    ra16, de16, pmra, pmdec, plx = 269.73, 66.02, 12.5, -7.25, 0.8           # NEP-like
    dt = 1.5
    de17 = de16 + pmdec * dt / MAS
    ra17 = ra16 + pmra * dt / MAS / np.cos(np.radians(de16))                  # the linear model propagate uses (dec of the ref epoch)
    t3 = _row(ra16, de16, plx, pmra, pmdec, 2016.0)
    t4 = _row(ra17, de17, plx, pmra, pmdec, 2017.5)
    mjd = 60500.0                                                            # 2024 (Euclid)
    xyz = (0.3, -0.8, -0.4)
    a3, d3, C3 = EX.propagate(t3, mjd, xyz)
    a4, d4, C4 = EX.propagate(t4, mjd, xyz)
    dra = (a4 - a3) * np.cos(np.radians(de16)) * MAS
    ddec = (d4 - d3) * MAS
    # residual = second-order cos(dec) change between the two reference epochs (pmra * dt * d(1/cos)); << 1 uas here
    assert abs(ddec[0]) < 1e-6 and abs(dra[0]) < 1e-3
    # the old constant epoch on the DR4 table would be wrong by pm * 1.5 yr (~19 mas in RA): the test has teeth
    t4_wrong = t4.drop(columns='ref_epoch')
    aw, dw, _ = EX.propagate(t4_wrong, mjd, xyz)
    assert abs((aw - a3)[0] * np.cos(np.radians(de16)) * MAS) > 10
    # covariance: the PM block enters with dt from the table epoch (shorter baseline for DR4)
    assert C4[0, 0, 0] < C3[0, 0, 0]


def test_mixed_epochs_refused(EX):
    t = pd.concat([_row(1, 1, 0, 0, 0, 2016.0), _row(1, 1, 0, 0, 0, 2017.5)], ignore_index=True)
    with pytest.raises(SystemExit):
        EX.t0_mjd(t)


def test_check_dr4_refuses_reepoched_and_unannotated(EX):
    if str(GXY) not in sys.path:
        sys.path.insert(0, str(GXY))
    CM = importlib.import_module('gxy.common')
    ok = _row(1, 1, 0, 0, 0, 2017.5).assign(gaia_release='dr4', q0_sol='full', q0_ref_ok=True, q0_clean=True)
    CM.check_dr4(ok)
    with pytest.raises(SystemExit):                                          # re-epoched DR4 (12-02 dr4interim)
        CM.check_dr4(ok.assign(ref_epoch=2016.0))
    with pytest.raises(SystemExit):                                          # DR4 without q0 columns
        CM.check_dr4(ok.drop(columns=['q0_ref_ok']))
    dr3 = _row(1, 1, 0, 0, 0, 2016.0)
    assert CM.check_dr4(dr3) is dr3                                         # DR3 untouched
