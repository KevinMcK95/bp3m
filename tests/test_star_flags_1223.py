"""12-23 (audit SH-1): the HST misfit flag.  Rule and numbers fixed by the audit session (sixth review, item 2)."""
import numpy as np, pandas as pd, pytest
from scipy.stats import chi2
from bp3m import star_flags as F


def test_rule_is_the_audit_rule():
    assert (F.MIN_DET, F.RED_CHI2, F.P_VALUE, F.N_PAR, F.COLUMN) == (3, 3.0, 1e-6, 5, 'hst_misfit')
    rng = np.random.default_rng(3); n = rng.integers(0, 40, 4000); c = rng.uniform(0, 12, 4000) * 2 * np.maximum(n, 1)
    ref = (n >= 3) & (c / (2 * np.maximum(n, 1)) > 3) & (chi2.sf(c, np.maximum(2 * n - 5, 1)) < 1e-6)      # as audit_tests/splithalf/flagrule.py
    got = F.hst_misfit(c, n)
    assert got.dtype == bool and np.array_equal(got, ref) and 0 < got.sum() < len(got)


def test_all_three_conditions_are_needed():
    assert F.hst_misfit([7772.3 * 64], [32])[0]                       # the Leo I example: reduced chi2 7,772 on 32 detections
    assert not F.hst_misfit([1e6], [2])[0]                            # fewer than 3 detections: never flagged
    assert not F.hst_misfit([2.9 * 2 * 30], [30])[0]                  # reduced chi2 2.9: not flagged whatever p is
    c = 3.2 * 2 * 3; assert chi2.sf(c, 1) < 1e-4 and chi2.sf(c, 1) > 1e-6 and not F.hst_misfit([c], [3])[0]     # red > 3 but p not < 1e-6
    assert not F.hst_misfit([np.nan, 0.0], [10, 0]).any()             # no test possible -> not flagged


def test_table_readers(tmp_path):
    t = pd.DataFrame({'Gaia_id': [128, 256, 0, 384], 'chi2_hst': [10.0, 5e4, 5e4, 20.0], 'n_det_chi2': [10, 10, 10, 10]})
    assert F.of_table(t).tolist() == [False, True, True, False]       # old table: same rule from its chi2 columns
    t2 = t.assign(hst_misfit=[True, False, False, False]); assert F.of_table(t2).tolist() == [True, False, False, False]   # the column wins
    with pytest.raises(KeyError):
        F.of_table(t[['Gaia_id']])                                    # no column, no chi2: an error, not "all fine"
    p = tmp_path / 'stellar_astrometry.csv'; t.to_csv(p, index=False)
    assert F.ids_of_file(p).tolist() == [256]                         # Gaia id 0 (no Gaia source) is not an id


def test_written_by_every_star_table_writer_and_read_by_the_population_fits():
    from pathlib import Path
    import bp3m.pipeline as P
    d = Path(P.__file__).parent; src = {n: (d / n).read_text() for n in ('run_alignment.py', 'run_pop_fit.py', 'run_pop_fit_rotation.py', 'run_pop_fit_v2.py', 'run_alignment_v2.py', 'run_alignment_cte.py')}
    for n in ('run_alignment.py', 'run_pop_fit.py', 'run_pop_fit_rotation.py'):
        assert src[n].count("g['chi2_hst_red'] =") == src[n].count('g[_MISFIT_COL] = _hst_misfit(chi2_hst, n_chi2)') >= 1, n
    for n in ('run_alignment_v2.py', 'run_alignment_cte.py'):           # v2 and the CTE fit write through run_alignment._save_results
        assert '_save_results' in src[n] and "g['chi2_hst_red']" not in src[n], n
    for n in ('run_pop_fit.py', 'run_pop_fit_rotation.py'):
        assert '_misfit_ids(Path(bp3m_dir)' in src[n] and '~_misfit_of(src)' in src[n], n
    assert '~_misfit_of(sa)' in src['run_pop_fit_v2.py']


def test_member_list_sha256_is_order_free_and_sensitive():
    """Audit SH-3 item 3: the member-list hash depends on the set only."""
    import hashlib
    import numpy as np
    from bp3m.pipeline.run_pop_fit import member_list_sha256
    ids = {4611686018427388032: 0, 128: 1, 256: 2, 9223372036854775680: 3}
    h = member_list_sha256(ids, np.array([3, 0, 1]))
    assert h == member_list_sha256(ids, [1, 3, 0])
    assert h != member_list_sha256(ids, [1, 3, 2])
    want = '\n'.join(str(g) for g in sorted([9223372036854775680, 4611686018427388032, 128]))
    assert h == hashlib.sha256(want.encode()).hexdigest()


def test_fit_support_classes():
    """Audit OR-1 / user 12-23: fewer than 3 alignment stars = prior-dominated, fewer than 6 = thin."""
    import pandas as pd
    from bp3m import star_flags as sf
    assert [sf.fit_support(n) for n in (0, 1, 2, 3, 5, 6, 400)] == ['no_stars'] + ['prior_dominated'] * 2 + ['thin'] * 2 + ['ok'] * 2
    old = pd.DataFrame({'n_stars_alignment': [2, 4, 9]})
    assert list(sf.support_of_table(old)) == ['prior_dominated', 'thin', 'ok']
    new = old.assign(fit_support=['ok', 'ok', 'thin'])                      # a stored column wins over a recount
    assert list(sf.support_of_table(new)) == ['ok', 'ok', 'thin']


def test_fit_support_is_written_by_every_image_table_writer():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    for f in ('bp3m/pipeline/run_alignment.py', 'bp3m/pipeline/run_pop_fit.py', 'bp3m/pipeline/run_pop_fit_rotation.py'):
        assert 'fit_support=' in (root / f).read_text(), f


def test_v2_member_hash_is_order_free_and_follows_the_text_rule():
    """Audit SH-3 item 3 (12-23): run_pop_fit_v2 names its members by source_index (it has HST-only members)."""
    import hashlib
    from bp3m.pipeline.run_pop_fit_v2 import member_rows_sha256
    assert member_rows_sha256([5, 1, 30]) == member_rows_sha256(np.array([30, 5, 1])) == hashlib.sha256(b'1\n5\n30').hexdigest()
    assert member_rows_sha256([5, 1, 30]) != member_rows_sha256([5, 1])
    assert member_rows_sha256([]) == hashlib.sha256(b'').hexdigest()


def test_hst_chi2_fail_is_misfit_or_red_chi2_above_10():
    """Test T3 (opt-in): the star-level HST failure used for ok_star."""
    import numpy as np
    from bp3m import star_flags as sf
    chi2 = np.array([0.0, 30.0, 41.0, 200.0, 8.0, np.nan]); n = np.array([0, 2, 2, 3, 3, 4])
    out = sf.hst_chi2_fail(chi2, n)
    assert out.tolist() == [False, False, True, True, False, False]       # red = -, 7.5, 10.25, 33.3, 1.33, nan
    assert (sf.hst_chi2_fail(chi2, n) | ~sf.hst_misfit(chi2, n)).all()   # every misfit star fails


def test_astrom_test3_is_off_by_default_and_named_in_the_solver():
    import os, importlib
    assert os.environ.get('BP3M_ASTROM_TEST3') is None
    import bp3m.solver as s
    assert s._ASTROM_TEST3 is False
