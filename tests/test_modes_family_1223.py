"""Mode files of one family as one model (audit, sixth review item 3; 2026-12-23)."""
import numpy as np
import pytest

from bp3m import gaia_d4k as g


def _write(path, ids, M, W, R, K=None, centre=(10.0, 20.0), compressed=False):
    kw = dict(source_id=np.asarray(ids, np.int64), M=M, W=W, R=R, qso_excluded=np.zeros(0, np.int64), model=np.array('d4k'),
              calibration=np.array('cal'), sha256_calibration=np.array('0' * 64), created=np.array('t'), conditioning=np.array('none'),
              centre=np.array(centre, float), spacing_deg=np.array(0.01), n_inducing=np.array(5), check_rel_err=np.array(0.0),
              K=np.array(W.shape[2] if K is None else K), modes_version=np.array(1))
    (np.savez_compressed if compressed else np.savez)(path, **kw)


@pytest.fixture
def family(tmp_path):
    rng = np.random.default_rng(3)
    n, K = 40, 6
    ids = (np.arange(1, n + 1) * 128).astype(np.int64)
    M, W, R = rng.normal(size=(n, 3)), rng.normal(size=(n, 3, K)), rng.normal(size=(n, 3, 3))
    base = tmp_path / 'd4kmodes_x_fpaaaa_bbbb.npz'
    _write(base, ids, M, W, R)
    add = np.array([9000 * 128, 9001 * 128], np.int64)
    Ma, Wa, Ra = rng.normal(size=(2, 3)), rng.normal(size=(2, 3, K)), rng.normal(size=(2, 3, 3))
    e1 = tmp_path / 'd4kmodes_x_fpaaaa_bbbb_ext1.npz'
    # the extension stores its rows in another order: the check must go by id, not by row number
    o = np.r_[np.arange(n)[::-1], n, n + 1]
    _write(e1, np.r_[ids, add][o], np.r_[M, Ma][o], np.r_[W, Wa][o], np.r_[R, Ra][o])
    e2 = tmp_path / 'd4kmodes_x_fpaaaa_bbbb_ext2.npz'
    Wb = Wa.copy(); Wb[0, 0, 0] = np.nextafter(Wb[0, 0, 0], np.inf)            # one last-bit difference in an added source
    _write(e2, np.r_[ids, add], np.r_[M, Ma], np.r_[W, Wb], np.r_[R, Ra], compressed=True)
    return dict(base=base, e1=e1, e2=e2, ids=ids, add=add, tmp=tmp_path, M=M, W=W, R=R)


def test_original_rows_make_the_files_one_model(family):
    ok, why, n = g.modes_family_equivalent(family['base'], family['e1'], family['ids'][:17])
    assert ok and n == 17, why
    ok, why, n = g.modes_family_equivalent(family['e1'], family['e2'], family['ids'])      # memory-mapped against compressed
    assert ok and n == 40, why


def test_star_in_only_one_file_is_not_equivalent(family):
    ok, why, _ = g.modes_family_equivalent(family['base'], family['e1'], np.r_[family['ids'][:5], family['add'][:1]])
    assert not ok and 'only one' in why


def test_added_source_with_a_last_bit_difference_is_not_equivalent(family):
    ok, why, _ = g.modes_family_equivalent(family['e1'], family['e2'], family['add'])
    assert not ok and 'rows of W differ' in why
    ok, why, _ = g.modes_family_equivalent(family['e1'], family['e2'], family['add'][1:])  # the untouched added source alone
    assert ok, why


def test_stars_absent_from_both_files_do_not_block(family):
    ok, why, n = g.modes_family_equivalent(family['base'], family['e1'], np.r_[family['ids'][:3], 77 * 128, 0, -1])
    assert ok and n == 3, why


def test_other_family_or_other_definition_is_not_equivalent(family):
    other = family['tmp'] / 'd4kmodes_x_fpcccc_dddd.npz'
    _write(other, family['ids'], family['M'], family['W'], family['R'])
    ok, why, _ = g.modes_family_equivalent(family['base'], other, family['ids'])
    assert not ok and 'families' in why
    e3 = family['tmp'] / 'd4kmodes_x_fpaaaa_bbbb_ext3.npz'
    _write(e3, family['ids'], family['M'], family['W'], family['R'], centre=(10.0, 20.000001))
    ok, why, _ = g.modes_family_equivalent(family['base'], e3, family['ids'])
    assert not ok and 'centre' in why
