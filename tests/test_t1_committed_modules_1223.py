"""Audit T1 / AUD-02 / XM-01 (12-23): the modules production ran from private copies are now in the repository.
1. gaia_cross_match.catcache imports from a checkout and gives the same columns as fits.getdata, cached or not.
2. validator.compute_pairwise_zps (fast) returns exactly what the O(N^2) reference returns: same keys in the same
   order, bit-identical zero points and counts -- on inputs with duplicate ids, non-finite magnitudes, pairs with
   fewer than 3 shared stars, images with nothing in common, and (fallback path) a non-int64 id column."""
import numpy as np
import pandas as pd
import pytest


def test_catcache_same_columns_as_getdata(tmp_path):
    from astropy.io import fits
    from gaia_cross_match import catcache as cc
    rng = np.random.default_rng(3)
    cols = [fits.Column(name=n, format='D', array=rng.normal(size=50)) for n in ('ra', 'dec', 'x_gdc', 'y_gdc', 'flux')]
    p = tmp_path / 'a_flc_catalog.fits'
    fits.BinTableHDU.from_columns(cols).writeto(p)
    ref = fits.getdata(p)
    assert cc.active() is None
    direct = cc.table(str(p))                                   # no cache active: plain fits.getdata, all columns
    assert np.array_equal(np.asarray(direct['flux']), np.asarray(ref['flux']))
    c = cc.CatCache(threads=2, ahead=2, max_mb=1)
    try:
        cc.activate(c); c.plan([p])
        got = cc.table(str(p))
        assert set(got) == set(cc.COLS)
        for n in cc.COLS:
            assert got[n].dtype == ref[n].dtype and np.array_equal(got[n], np.asarray(ref[n]))
        assert cc.table(str(p)) is got and c.n_hits == 1
        with pytest.raises(Exception):
            cc.table(str(tmp_path / 'missing.fits'))            # a read error is raised, never an empty table
    finally:
        cc.activate(None); c.close()
    assert cc.active() is None


def _group(rng, n_img, n_src, dup=True, nan=True, int_ids=True):
    ids = (rng.integers(1, 2 ** 62, size=n_src) // 128) * 128
    g = {}
    for k in range(n_img):
        take = rng.random(n_src) < rng.uniform(0.3, 0.7)
        i = ids[take]
        if dup and len(i) > 3:
            i = np.concatenate([i, i[:2]])                      # the same Gaia id twice in one image
        m = 20 + rng.normal(size=len(i)) + 0.3 * k
        if nan and len(i) > 2:
            m[rng.integers(0, len(i), size=max(1, len(i) // 10))] = np.nan
        if k == n_img - 1:
            i, m = i[:2], m[:2]                                 # an image with < 3 shared stars with anything
        g[f'img{k:02d}'] = {'matched': pd.DataFrame({'gaia_source_id': i.astype(np.int64 if int_ids else float),
                                                     'hst_mag_st_gdc': m.astype(np.float64)})}
    g['alone'] = {'matched': pd.DataFrame({'gaia_source_id': np.array([1, 2, 3, 4], np.int64) * 128,
                                           'hst_mag_st_gdc': np.array([1.0, 2.0, 3.0, 4.0])})}
    return g


@pytest.mark.parametrize('seed', range(12))
def test_fast_pairwise_zps_identical_to_reference(seed, monkeypatch):
    from gaia_cross_match import validator as V
    monkeypatch.delenv('BP3M_XMV_FAST_PAIRS', raising=False)
    rng = np.random.default_rng(seed)
    g = _group(rng, n_img=int(rng.integers(3, 9)), n_src=int(rng.integers(40, 400)), dup=seed % 2 == 0, nan=seed % 3 != 0)
    slow, fast = V._compute_pairwise_zps_slow(g), V.compute_pairwise_zps(g)
    assert list(fast.keys()) == list(slow.keys())               # same pairs, same insertion order (the BFS depends on it)
    for k in slow:
        assert fast[k][1] == slow[k][1] and type(fast[k][1]) is type(slow[k][1])
        assert np.float64(fast[k][0]).tobytes() == np.float64(slow[k][0]).tobytes(), (k, fast[k], slow[k])
    assert len(slow) >= 2                                          # the comparison is not vacuous


@pytest.mark.parametrize('block', [1, 50, 700, 10 ** 9])
@pytest.mark.parametrize('seed', range(6))
def test_pairwise_zps_do_not_depend_on_the_block_size(seed, block, monkeypatch):
    """12-29: the pairs are made in blocks of images; one image per block, some, or all at once give the same dict, bit for bit."""
    from gaia_cross_match import validator as V
    monkeypatch.delenv('BP3M_XMV_FAST_PAIRS', raising=False); monkeypatch.setattr(V, 'PAIRS_PER_BLOCK', block)
    g = _group(np.random.default_rng(100 + seed), n_img=9, n_src=300, dup=seed % 2 == 0, nan=seed % 3 != 0)
    slow, fast = V._compute_pairwise_zps_slow(g), V.compute_pairwise_zps(g)
    assert len(slow) >= 20 and list(fast.items()) == list(slow.items())
    assert all(np.float64(fast[k][0]).tobytes() == np.float64(slow[k][0]).tobytes() for k in slow)


def test_fast_pairwise_zps_fallback_and_switch(monkeypatch, capsys):
    from gaia_cross_match import validator as V
    g = _group(np.random.default_rng(0), 4, 100, int_ids=False)
    assert V.compute_pairwise_zps(g) == V._compute_pairwise_zps_slow(g)
    assert 'slow pairwise loop' in capsys.readouterr().out      # the fallback is announced
    monkeypatch.setenv('BP3M_XMV_FAST_PAIRS', '0')
    g = _group(np.random.default_rng(1), 4, 100)
    assert V.compute_pairwise_zps(g) == V._compute_pairwise_zps_slow(g)


def test_group_pass_imports_from_a_checkout():
    import importlib
    for m in ('gaia_cross_match.catcache', 'bp3m.pipeline.xmatch_groups', 'gaia_cross_match.cross_match'):
        importlib.import_module(m)


def test_fast_pairwise_zps_nothing_shared():
    """Two images with fewer than 3 stars in common: both routines return an empty dict (seed 11 of the first version of
    the test above was this case; it is tested here on purpose instead of by accident)."""
    from gaia_cross_match import validator as V
    g = _group(np.random.default_rng(11), n_img=2, n_src=120)
    assert V._compute_pairwise_zps_slow(g) == {} and V.compute_pairwise_zps(g) == {}
