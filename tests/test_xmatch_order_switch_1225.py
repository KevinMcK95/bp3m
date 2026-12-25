"""TW-2 tool (audit reviews 86, 87): BP3M_TEST_XMATCH_ORDER reorders the image list of the matching step and the groups and
images of the group pass, to test that no product depends on the order.  Unset: nothing changes (the same object).  Values:
'reverse', 'shuffle:<integer seed>'; anything else is refused.  When set, a WARNING line and the order used are printed."""
import inspect

import pytest

from bp3m.pipeline import cross_match as CM


def _names(n=12):
    return [{'root': f'/x/img{k:02d}q'} for k in (5, 3, 9, 0, 11, 1, 7, 2, 10, 4, 8, 6)][:n]


def test_unset_changes_nothing(monkeypatch, capsys):
    monkeypatch.delenv('BP3M_TEST_XMATCH_ORDER', raising=False)
    L = _names(); assert CM._test_order(L, 'images', lambda f: f['root']) is L and capsys.readouterr().out == ''
    monkeypatch.setenv('BP3M_TEST_XMATCH_ORDER', ''); assert CM._test_order(L, 'images', lambda f: f['root']) is L


def test_reverse_and_shuffle_reorder_and_say_so(monkeypatch, capsys):
    key = lambda f: f['root']; L = _names(); outs = {}
    for v in ('reverse', 'shuffle:1', 'shuffle:2'):
        monkeypatch.setenv('BP3M_TEST_XMATCH_ORDER', v); r = CM._test_order(L, 'images', key); txt = capsys.readouterr().out
        assert sorted(r, key=key) == sorted(L, key=key) and r is not L and L == _names()          # same items, input untouched
        assert 'WARNING' in txt and 'test switch' in txt and 'BP3M_TEST_XMATCH_ORDER' in txt and v in txt and 'images' in txt and '12' in txt
        outs[v] = ([f['root'] for f in r], txt.split('order digest ')[1].split()[0])
    assert outs['reverse'][0] == [f['root'] for f in reversed(L)]
    assert len({tuple(o[0]) for o in outs.values()}) == 3 and len({o[1] for o in outs.values()}) == 3 and all(len(o[1]) == 12 for o in outs.values())
    assert outs['shuffle:1'][0] != [f['root'] for f in L]


def test_shuffle_does_not_depend_on_the_order_it_was_given(monkeypatch):
    monkeypatch.setenv('BP3M_TEST_XMATCH_ORDER', 'shuffle:7'); key = lambda f: f['root']; L = _names()
    a = CM._test_order(L, 'images', key, quiet=True); b = CM._test_order(list(reversed(L)), 'images', key, quiet=True)
    assert a == b
    c = CM._test_order(L, 'group 3', key, salt=3, quiet=True)                                     # another group: another order
    assert c != a and sorted(c, key=key) == sorted(a, key=key)


def test_other_values_are_refused(monkeypatch):
    for v in ('on', 'shuffle', 'shuffle:x', 'random', '1'):
        monkeypatch.setenv('BP3M_TEST_XMATCH_ORDER', v)
        with pytest.raises(ValueError, match='BP3M_TEST_XMATCH_ORDER'):
            CM._test_order(_names(), 'images', lambda f: f['root'])


def test_the_three_places_call_it():
    from bp3m.pipeline import xmatch_groups as XG
    s = inspect.getsource(CM.run_cross_match); i = s.index("folders = [f for f in folders if Path(f['root']).name in keep]"); j = s.index('_test_order(folders')
    assert j > i and j < s.index('def _group_pass')                                               # after the selections, before any use
    g = inspect.getsource(XG.run_group_pass); k = g.index('groups = light_groups(folders, cache_path)')
    assert g.count('_test_order(') == 2 and k < g.index('_test_order(groups') < g.index('todo = []') and 'salt=' in g
    assert 'BP3M_TEST_XMATCH_ORDER' not in inspect.getsource(__import__('bp3m.run_provenance', fromlist=['x']))   # a test tool, not a setting stages compare
