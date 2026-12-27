"""12-27 (audit reviews 206, 207; trace job 1385zm): a seed pair with a non-finite position, covariance or magnitude.

Found by the no-true-shift test 1385zl: legacy_bulge_01 jfhl85vmq has ONE catalogue row (raw x = -0.92, off the chip edge) whose
corrected-frame covariance and Jacobian are nan.  At the loosest tier it became one of 971 seed pairs; fit_4p_weighted sums over all
pairs, so every parameter came out nan, no kept pair had a finite distance, np.nanpercentile of the empty set returned ONE nan and the
unpacking raised TypeError: the image, and since 12-04 the field's run, stopped.

Marks, fixed before the change (they fail on 702541b):
  1. a TRUE field in which one seed row is non-finite (HST covariance; HST position; Gaia covariance; magnitude) still finds its
     match, the bad row is in no candidate, and a line naming the non-finite pairs is printed;
  2. a fit that returns nan although its inputs are finite drops ITS tier under its own name, prints a line, and the search goes on
     to the next tier (no exception, a later tier still gives the candidate);
  3. without a non-finite row the candidates are those of the code before: the digests recorded in test_xmatch_peak_seed_1226.py
     (code 62fedf7) are asked again here, and the new counters do not appear in the failure summary.
Real fields (byte-identical match files with and without the change) are a job, not this file."""
import contextlib
import io

import numpy as np
import pytest

from gaia_cross_match import cross_match as cm
import test_xmatch_peak_seed_1226 as P


def _run(h, g, p, true):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        d = cm._run_4p_discovery(h, g, p, 5.0, discovery_max_offset=1000, selection='evaluate', seed_quality_mask=np.ones(len(g['x']), bool),
                                 debug_verbose=True)
    c = [] if d is None else [d] + [q for q in (d.get('_alternatives') or []) if isinstance(q, dict) and 'h_v' in q]
    out = []
    for q in c:
        pairs = set(zip(np.asarray(q['g_v']).tolist(), np.asarray(q['h_v']).tolist()))
        out.append(dict(n=len(pairs), n_true=len(pairs & true), pairs=pairs, q=q))
    return out, buf.getvalue()


def _true_pair(true, j=0):
    """(gaia index, hst index) of the j-th true pair by HST index"""
    return sorted(true, key=lambda t: t[1])[j]


def _spoil(kind, h, g, true):
    gi, hi = _true_pair(true)
    if kind == 'hst_cov': h['C'][hi] = np.nan
    elif kind == 'hst_x': h['x'][hi] = np.nan
    elif kind == 'gaia_cov': g['C'][gi] = np.nan
    elif kind == 'hst_mag': h['mag'][hi] = np.nan
    elif kind == 'hst_cov_inf': h['C'][hi] = np.inf
    return gi, hi


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_0_the_case_is_found_when_nothing_is_spoiled(seed):
    h, g, p, true = P._case(seed, 50)
    c, _ = _run(h, g, p, true)
    assert P._kept(c)


@pytest.mark.parametrize('kind', ['hst_cov', 'hst_cov_inf', 'hst_x', 'gaia_cov', 'hst_mag'])
@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_1_a_true_field_with_one_nonfinite_seed_row_still_finds_its_match(seed, kind):
    h, g, p, true = P._case(seed, 50)
    gi, hi = _spoil(kind, h, g, true)
    c, out = _run(h, g, p, true)                                  # 702541b: TypeError (covariance) or the match is lost
    assert P._kept(c), f'match lost with one non-finite row ({kind})'
    for q in c:
        assert (gi, hi) not in q['pairs'], 'the non-finite row is in a candidate'
        assert np.isfinite([q['q'][k] for k in ('A', 'B', 'C', 'D', 'xt_o', 'yt_o')]).all()


@pytest.mark.parametrize('kind', ['hst_cov', 'gaia_cov'])
def test_1_the_removed_pairs_are_said(kind):
    h, g, p, true = P._case(0, 50)
    _spoil(kind, h, g, true)
    c, out = _run(h, g, p, true)
    assert 'non-finite' in out and 'seed pair' in out, out[-600:]


def test_2_a_nan_fit_with_finite_inputs_drops_its_tier_and_the_search_goes_on(monkeypatch):
    h, g, p, true = P._case(0, 50)
    real = cm.fit_4p_weighted; calls = {'n': 0}

    def fit(*a, **k):
        calls['n'] += 1
        r = real(*a, **k)
        if calls['n'] <= 2:                                       # the first tier's fit (and its repeat) comes back nan
            return (np.nan,) * 4 + tuple(r[0][4:6]) + (np.nan, np.nan), r[1], np.full((4, 4), np.nan), np.nan
        return r
    monkeypatch.setattr(cm, 'fit_4p_weighted', fit)
    c, out = _run(h, g, p, true)                                  # 702541b: TypeError: cannot unpack non-iterable numpy.float64 object
    assert calls['n'] > 2, 'the search did not go on after the nan fit'
    assert P._kept(c), 'no candidate from the later tiers'
    assert 'fit_nonfinite' in out and 'non-finite' in out, out[-600:]


@pytest.mark.parametrize('key', sorted(P.BEFORE))
def test_3_without_a_nonfinite_row_the_candidates_are_those_of_the_code_before(key):
    assert P._digest(P._run(key[1], key[0])) == P.BEFORE[key]


def test_3_the_new_counters_are_not_in_an_ordinary_failure_summary():
    h, g, p, true = P._case(0, 50)
    _, out = _run(h, g, p, true)
    assert 'fit_nonfinite' not in out and 'nonfinite_pairs' not in out and 'non-finite' not in out
