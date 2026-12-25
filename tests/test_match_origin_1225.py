"""12-25 (trust wiring step 1, audit review 58): every accepted match records its ORIGIN -- found by its own search, or
placed from a guess (group pass, seeded retry, drift search, way back) and by which image(s).  No result changes."""
import inspect, json, re
import pytest
from bp3m import match_trust as MT


def test_make_origin_and_placed():
    o = MT.make_origin('own_search', search_px=50)
    assert o == {'how': 'own_search', 'search_px': 50} and MT.origin_placed(o) is False
    g = MT.make_origin('group_pass', guess_from=['b', 'a'])
    assert g == {'how': 'group_pass', 'guess_from': ['a', 'b']} and MT.origin_placed(g) is True
    for how in ('seeded_retry', 'drift_search', 'way_back', 'unknown'):
        assert MT.origin_placed(MT.make_origin(how)) is True
    r = MT.make_origin('own_search', search_px=1000, refined_by='group_pass')
    assert r['refined_by'] == 'group_pass' and MT.origin_placed(r) is False
    for bad in (None, {}, {'how': 'x'}, 'own_search', float('nan')):        # anything not understood counts as placed
        assert MT.origin_placed(bad) is True
    with pytest.raises(ValueError):
        MT.make_origin('somehow')
    with pytest.raises(ValueError):
        MT.make_origin('own_search')                                        # an own search must say how wide it was
    with pytest.raises(ValueError):
        MT.check_origin(None, 'x')
    with pytest.raises(ValueError):
        MT.check_origin({'how': 'own_search'}, 'x')


def test_refined_origin_carries_the_previous_one():
    assert MT.refined_origin({'origin': {'how': 'own_search', 'search_px': 200}}, 'group_pass') == \
        {'how': 'own_search', 'search_px': 200, 'refined_by': 'group_pass'}
    assert MT.refined_origin({'origin': {'how': 'drift_search', 'guess_from': ['a']}}, 'group_pass')['how'] == 'drift_search'
    assert MT.refined_origin({}, 'group_pass') == {'how': 'unknown', 'refined_by': 'group_pass'}     # old file: not known = placed
    assert MT.refined_origin(None, 'group_pass')['how'] == 'unknown'


def test_status_writer_refuses_a_success_without_origin(tmp_path, monkeypatch):
    from bp3m.pipeline import cross_match as CM
    pm = {'gdc_id': 'g'}
    ok = {'verdict': 'pass', 'reason': '', 'diff': 0.1, 'n_gaia_pm': 9}
    with pytest.raises(ValueError):
        CM._write_xmatch_status(tmp_path, 'success', pm, n_matched=9, abs_brightness=ok)
    CM._write_xmatch_status(tmp_path, 'success', pm, n_matched=9, abs_brightness=ok, origin=MT.make_origin('own_search', search_px=50))
    st = json.loads(next(tmp_path.glob('xmatch_status_*.json')).read_text())
    assert st['origin'] == {'how': 'own_search', 'search_px': 50} and st['status'] == 'success'
    CM._write_xmatch_status(tmp_path, 'failed', pm, reason='r')                # a failure needs none and writes none
    assert 'origin' not in json.loads(next(tmp_path.glob('xmatch_status_*.json')).read_text())


def test_every_success_site_gives_an_origin():
    """Source scan, as for the brightness verdict: add the origin at a new site, do not add the site to a list here."""
    from bp3m.pipeline import cross_match as CM, xmatch_groups as XG, xmatch_drift as XD, xmatch_seed_retry as SR
    n = 0
    for mod in (CM, XG, XD, SR):
        src = inspect.getsource(mod)
        for mm in re.finditer(r"_write_xmatch_status\([^\n]*'success'[^\n]*", src):
            n += 1; assert 'origin=' in mm.group(0), (mod.__name__, mm.group(0))
        for mm in re.finditer(r"'status': 'success'[^\n]*\n[^\n]*", src):
            n += 1; assert "'origin': origin" in mm.group(0), (mod.__name__, mm.group(0))
        for mm in re.finditer(r"(?<!def )_accept\([^\n]*", src):
            if mm.group(0).startswith('_accept(i['):
                continue
            n += 1; assert 'origin=' in mm.group(0), (mod.__name__, mm.group(0))
    assert n == 5, n
    src = inspect.getsource(CM)
    assert src.count('_origin_px = WIDE_DISCOVERY_OFFSET') == 1 and src.count('_origin_px = VERY_WIDE_DISCOVERY_OFFSET') == 1
