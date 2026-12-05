"""12-05 audit fixes (user-approved; DR4 only): whole-field 2p fill from q0_ref_ok rows, seed mask before the 1000-row cap,
counted-residual sigma, visit-group rms rule (> 5x the siblings' median -> suspect), and the release gate."""
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd


def _release(name):
    os.environ['BP3M_GAIA_RELEASE'] = name   # read on every call by bp3m.gaia_release.current()


def test_release_gate():
    from gaia_cross_match import cross_match as cm
    _release('dr3'); assert cm.audit_fixes_on() is False
    _release('dr4'); assert cm.audit_fixes_on() is True


def test_field_fill_uses_ref_ok_rows_only():
    from gaia_cross_match.cross_match import field_fill_from_table
    r = np.random.default_rng(1)
    n_ok, n_bad = 400, 3000
    df = pd.DataFrame({
        'pmra': np.r_[r.normal(2.0, 0.5, n_ok), r.normal(0, 40, n_bad)],
        'pmdec': np.r_[r.normal(-1.0, 0.5, n_ok), r.normal(0, 40, n_bad)],
        'parallax': np.r_[r.normal(0.1, 0.05, n_ok), r.normal(0, 20, n_bad)],
        'q0_ref_ok': np.r_[np.ones(n_ok, bool), np.zeros(n_bad, bool)]})
    f = field_fill_from_table(df)
    assert f['n'] == n_ok and abs(f['pmra'] - 2.0) < 0.3 and abs(f['pmdec'] + 1.0) < 0.3
    assert f['pm_sig'] < 2.0, f['pm_sig']            # the junk rows (sigma 40) do not widen it
    assert 'whole field' in f['source']
    assert field_fill_from_table(df.drop(columns='q0_ref_ok')) is None   # DR3: per-image rule kept


def test_counted_resid_sigma():
    from gaia_cross_match.cross_match import counted_resid_sigma
    r = np.random.default_rng(2)
    dx = r.normal(0, 0.1, 200); dy = r.normal(0, 0.1, 200); hp = np.ones(200, bool)
    assert 0.07 < counted_resid_sigma(dx, dy, hp) < 0.13
    dx2 = np.r_[dx, r.normal(0, 5, 50)]; dy2 = np.r_[dy, r.normal(0, 5, 50)]; hp2 = np.r_[hp, np.zeros(50, bool)]
    assert counted_resid_sigma(dx2, dy2, hp2) < 0.13          # 2p rows ignored when >= 3 rows have PMs
    assert np.isnan(counted_resid_sigma([0.1], [0.1], [True]))
    # ref_ok rows win when >= 3: poor full rows (sigma 3 px) do not set the width
    dx3 = np.r_[dx[:50], r.normal(0, 3, 150)]; dy3 = np.r_[dy[:50], r.normal(0, 3, 150)]; ro = np.r_[np.ones(50, bool), np.zeros(150, bool)]
    assert counted_resid_sigma(dx3, dy3, np.ones(200, bool)) > 1.0
    assert counted_resid_sigma(dx3, dy3, np.ones(200, bool), ref_ok=ro) < 0.15


def _disc_setup(seed=3):
    r = np.random.default_rng(seed)
    n_good, n_junk = 300, 1200
    xh = r.uniform(100, 4000, n_good); yh = r.uniform(100, 2000, n_good); mh = r.uniform(18, 21, n_good)
    hst_d = dict(x=xh, y=yh, mag=mh, C=np.tile(np.eye(2) * 1e-3, (n_good, 1, 1)),
                 qfit=np.full(n_good, 0.05), chi2=np.ones(n_good))
    off = np.array([7.0, -4.0])
    xg = np.r_[xh + off[0], r.uniform(100, 4000, n_junk)]; yg = np.r_[yh + off[1], r.uniform(100, 2000, n_junk)]
    n = n_good + n_junk
    err = np.r_[np.full(n_good, 0.05), np.full(n_junk, 0.01)]      # the junk rows have the SMALLEST errors -> fill the cap
    gaia_f = dict(x=xg, y=yg, C=np.tile(np.eye(2) * 1e-3, (n, 1, 1)), mag=np.r_[mh + 0.5, r.uniform(18, 21, n_junk)],
                  err=err, has_pms=np.ones(n, bool), xguess=xg, yguess=yg)
    mask = np.r_[np.ones(n_good, bool), np.zeros(n_junk, bool)]
    params = dict(x_cen=2048.0, y_cen=1024.0, initial_scale=1.0, pixel_scale=0.05, orientat=0.0)
    return hst_d, gaia_f, mask, params


def test_seed_mask_before_cap():
    from gaia_cross_match.cross_match import _run_4p_discovery
    hst_d, gaia_f, mask, params = _disc_setup()
    old = _run_4p_discovery(hst_d, gaia_f, params, 3.0, seed_quality_mask=mask)
    new = _run_4p_discovery(hst_d, gaia_f, params, 3.0, seed_quality_mask=mask, mask_before_cap=True)
    assert old is None                     # the 1000 slots all went to masked rows
    assert new is not None and new['n_match'] >= 50, new and new['n_match']


def test_group_rms_rule():
    _release('dr4')
    from bp3m.pipeline import xmatch_groups as xg
    def mem(name, rms, n=50):
        return SimpleNamespace(name=name, ok=True, zp=25.0, n=n, E=None, affine=None, filt=('ACS', 'WFC', 'F606W'), rms=rms)
    g = [mem('a', 0.10), mem('b', 0.12), mem('c', 0.11), mem('bad', 3.0)]
    info = xg.classify(g, {('ACS', 'WFC', 'F606W'): 25.0})
    assert info['bad']['cls'] == 'suspect' and info['bad']['rms_bad'] and not info['bad']['zp_bad']
    assert all(info[k]['cls'] != 'suspect' and not info[k]['rms_bad'] for k in 'abc')
    # only one sibling: no group median -> no rms rule
    info2 = xg.classify([mem('a', 0.1), mem('bad', 3.0)], {('ACS', 'WFC', 'F606W'): 25.0})
    assert not info2['bad']['rms_bad']
    _release('dr3')
    info3 = xg.classify(g, {('ACS', 'WFC', 'F606W'): 25.0})
    assert not info3['bad']['rms_bad'] and info3['bad']['cls'] != 'suspect'


def test_discovery_kde_deterministic():
    """12-05: the Monte Carlo offset KDE is seeded -- identical inputs give identical peaks (Bliss_1 noise-level peaks moved)."""
    from gaia_cross_match.catalog_matcher import find_scale_and_offset
    r = np.random.default_rng(5)
    n = 40
    x1, y1 = r.uniform(0, 2000, n), r.uniform(0, 2000, n); m1 = r.uniform(18, 21, n)
    x2, y2 = r.uniform(0, 2000, n), r.uniform(0, 2000, n); m2 = r.uniform(18, 21, n)   # pure noise: no real offset
    C = np.tile(np.eye(2) * 4.0, (n, 1, 1))
    a = find_scale_and_offset(x1, y1, m1, x2, y2, m2, cov1=C, cov2=C, x_cen=1000, y_cen=1000, max_offset=50, top_n=3)
    b = find_scale_and_offset(x1, y1, m1, x2, y2, m2, cov1=C, cov2=C, x_cen=1000, y_cen=1000, max_offset=50, top_n=3)
    assert a[0] == b[0] and a[1] == b[1], (a, b)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
