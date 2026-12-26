"""Audit test TW-2 (12-25, job 1386q, GD1_stream visit ie2r06): the class a visit-group member gets must not depend on the
order of the group.  Before the fix classify() took a member out of the 'sane' set as soon as its residual sigma failed
the group rule, inside the loop, so the members judged AFTER it were compared with a different median than the members
judged before it."""
import itertools
from types import SimpleNamespace
import pytest

F = ('ACS', 'WFC', 'F606W')


@pytest.fixture(autouse=True)
def _dr4(monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    try:
        from gaia_cross_match import cross_match as cm
        if not cm.audit_fixes_on():
            pytest.skip('the group residual rule is off in this set-up')
    except ImportError:
        pytest.skip('gaia_cross_match missing')


def _mem(name, rms, n=50):
    return SimpleNamespace(name=name, ok=True, zp=25.0, n=n, E=None, affine=None, filt=F, rms=rms)


def _classes(order):
    from bp3m.pipeline import xmatch_groups as xg
    vals = dict(a=0.10, b=0.13, x=0.58, y=0.70)
    info = xg.classify([_mem(k, vals[k]) for k in order], {F: 25.0})
    return {k: (info[k]['cls'], info[k]['rms_bad']) for k in sorted(info)}


def test_classify_same_in_every_order():
    seen = {tuple(sorted(_classes(p).items())) for p in itertools.permutations('abxy')}
    assert len(seen) == 1, f'{len(seen)} different results over the 24 orders: {sorted(seen)}'


def test_classify_rule_uses_all_zero_point_sane_others():
    # every member is compared with the median of ALL its zero-point-sane siblings (limit 5 x median):
    # x: others 0.10, 0.13, 0.70 -> median 0.13 -> limit 0.65 -> 0.58 passes;  y: others 0.10, 0.13, 0.58 -> 0.70 fails
    for p in (('y', 'x', 'a', 'b'), ('x', 'y', 'a', 'b'), ('a', 'b', 'x', 'y')):
        c = _classes(p)
        assert c['x'] == ('weak', False) and c['y'] == ('suspect', True) and c['a'][1] is False and c['b'][1] is False, (p, c)


def test_failed_rms_member_is_still_no_seed():
    # the member that fails the rule stays out of the consensus of its siblings (as before)
    from bp3m.pipeline import xmatch_groups as xg
    g = [_mem('a', 0.10), _mem('b', 0.12), _mem('c', 0.11), _mem('bad', 3.0)]
    info = xg.classify(g, {F: 25.0})
    assert info['bad']['cls'] == 'suspect' and info['bad']['rms_bad'] and not info['bad']['zp_bad']
