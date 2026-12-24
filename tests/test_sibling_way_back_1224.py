"""12-24: sibling way back, the pure decision (marks W2 and W4 as unit tests; W1, W3, W5 are archive / scratch marks)."""
import pytest

from bp3m import sibling_way_back as WB

O = 'IDC_2731450pi-GSC240'


def _m(image, sx, sy, n=8, br='pass', off=0.2, placed=False, accepted=True, wcs=O):
    return dict(image=image, visit=image[:6], camera=image[0], wcs=wcs, sx=sx, sy=sy, n=n, brightness=br, br_offset=off,
                placed=placed, accepted=accepted)


def _c(image='jggg01zzq', sx=300.0, sy=-200.0, n=3, br='pass', off=0.3, by='chance', wcs=O):
    return dict(image=image, visit=image[:6], camera=image[0], wcs=wcs, sx=sx, sy=sy, n=n, brightness=br, br_offset=off, rejected_by=by)


MATES = [_m(f'jggg01a{c}q', 300.0 + d, -200.0 - d) for c, d in zip('abc', (0.2, -0.4, 0.7))]


def test_three_own_search_mates_of_normal_brightness_bring_it_back():
    r = WB.decide(_c(), MATES)
    assert r['accept'] and r['n_agree'] == 3 and [i for i, _ in r['vouchers']] == ['jggg01aaq', 'jggg01abq', 'jggg01acq']


def test_two_are_not_enough_and_distance_counts():
    assert not WB.decide(_c(), MATES[:2])['accept']
    assert not WB.decide(_c(), MATES[:2] + [_m('jggg01adq', 302.0, -200.0)])['accept']          # 2 px away


def test_w2_a_candidate_of_wrong_brightness_never_returns():
    assert not WB.decide(_c(br='reject', off=8.3), MATES)['accept']                              # jeea14o3q
    assert not WB.decide(_c(off=1.4), MATES)['accept']                                           # passes the gate, not within 1 mag
    assert not WB.decide(_c(off=None), MATES)['accept'] and not WB.decide(_c(br='not_judged'), MATES)['accept']
    assert not WB.decide(_c(by='absolute brightness'), MATES)['accept']                          # only the chance test's rejects


def test_w4_it_cannot_vouch_for_itself_and_placed_mates_do_not_count():
    c = _c()
    assert not WB.decide(c, [dict(_m(c['image'], 300.0, -200.0))] * 3)['accept']                 # itself, three times
    assert not WB.decide(c, [_m(m['image'], m['sx'], m['sy'], placed=True) for m in MATES])['accept']
    assert not WB.decide(c, [_m(m['image'], m['sx'], m['sy'], placed=None) for m in MATES])['accept']       # unknown = placed
    assert not WB.decide(c, [])['accept']
    bad = dict(MATES[0]); del bad['placed']
    with pytest.raises(KeyError, match='placed'):
        WB.decide(c, [bad])


def test_voucher_conditions():
    c = _c()
    for kw in (dict(n=4), dict(br='reject'), dict(off=1.2), dict(off=float('nan')), dict(accepted=False), dict(wcs='IDC_2731450pi')):
        assert not WB.decide(c, MATES[:2] + [_m('jggg01adq', 300.1, -200.1, **kw)])['accept'], kw
    other_visit = _m('jggg02aaq', 300.1, -200.1); other_cam = dict(_m('jggg01aeq', 300.1, -200.1), camera='i')
    assert not WB.decide(c, MATES[:2] + [other_visit])['accept'] and not WB.decide(c, MATES[:2] + [other_cam])['accept']


def test_order_independent():
    c = _c(); m = MATES + [_m('jggg01adq', 310.0, -190.0)]
    assert WB.decide(c, m) == WB.decide(c, m[::-1])
