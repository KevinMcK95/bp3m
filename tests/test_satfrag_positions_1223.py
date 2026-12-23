"""Audit YE-04 (12-23): the Euclid saturated-star mask places Gaia stars with positions_at_epoch, which needs no error model."""
import numpy as np
import pandas as pd
from bp3m.pipeline import euclid_anchor as EA

XYZ = np.array([0.31, -0.84, -0.36])


def _table(n=50, seed=1, **extra):
    r = np.random.default_rng(seed)
    d = dict(ra=150 + r.uniform(-0.3, 0.3, n), dec=2 + r.uniform(-0.3, 0.3, n), pmra=r.normal(0, 20, n), pmdec=r.normal(0, 20, n),
             parallax=r.uniform(0, 5, n), ra_error=0.1, dec_error=0.1, pmra_error=0.1, pmdec_error=0.1, parallax_error=0.1)
    d.update(extra)
    return pd.DataFrame(d)


def test_same_positions_as_gaia_at_epoch_dr3():
    g = _table(gaia_release='dr3', ref_epoch=2016.0)
    r0, d0, _ = EA.gaia_at_epoch(g, 2024.3, XYZ)
    r1, d1 = EA.positions_at_epoch(g, 2024.3, XYZ)
    assert np.array_equal(r0, r1) and np.array_equal(d0, d1)
    assert np.abs((r1 - g.ra) * 3.6e6).max() > 10            # the stars did move


def test_runs_on_a_dr4_table_without_d4k_status():
    g = _table(gaia_release='dr4', ref_epoch=2017.5)
    # The stop the audit found (gaia_at_epoch: "not a d4k copy") needs the d4k model active in the process; this unit test does
    # not set that up and does not reproduce the stop.  It checks that the position path has no dependence on the error model.
    ra, de = EA.positions_at_epoch(g, 2024.3, XYZ)
    assert np.isfinite(ra).all() and np.isfinite(de).all()
    dt = 2024.3 - 2017.5                                        # own epoch: the shift is pm * dt plus at most the parallax
    assert np.all(np.abs((de - g.dec) * 3.6e6 - g.pmdec * dt) <= g.parallax + 1e-6)


def test_no_error_columns_needed():
    g = _table(gaia_release='dr4', ref_epoch=2017.5)[['ra', 'dec', 'pmra', 'pmdec', 'parallax', 'ref_epoch', 'gaia_release']]
    assert len(EA.positions_at_epoch(g, 2020.0, XYZ)[0]) == len(g)
