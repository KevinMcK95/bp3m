"""12-24 (Kevin's decision 7; audit reviews 39, 43): the three-veto trust rule for an accepted match (labels only)."""
import random
import numpy as np
from bp3m import match_trust as MT

G = 'IDC_2731450pi-FIT_IMG_GAIAeDR3'; O = 'IDC_4bb1536mj-GSC240'


def _r(image, sx, sy, n=6, npm=5, br='pass', wcs=O, t=None, placed=False):
    return dict(image=image, visit=image[:6], camera=image[0], wcs=wcs, sx=sx, sy=sy, n=n, n_gaia_pm=npm, brightness=br,
                t=float('nan') if t is None else t, placed=placed)


def test_brightness_reject_is_never_trusted_even_on_a_perfect_position():
    r = MT.judge_image(_r('jaaa01aaq', 0.1, 0.1, br='reject', wcs=G), [])
    assert r['state'] == 'not_trusted' and r['basis'] == 'brightness' and not any(MT.usable(r).values())


def test_gaia_header_rule():
    assert MT.judge_image(_r('jaaa01aaq', 2.0, 2.0, wcs=G), [])['state'] == 'trusted'                  # 2.8 px
    r = MT.judge_image(_r('jaaa01aaq', 17.0, 3.0, n=4, npm=3, wcs=G), [])                               # few stars, far
    assert r['state'] == 'not_trusted' and r['basis'] == 'header'
    r = MT.judge_image(_r('jaaa01aaq', 17.0, 3.0, n=300, npm=135, wcs=G), [])                           # many stars, far: kept
    assert r['state'] == 'trusted' and r['label'] == 'position differs' and not MT.usable(r)['gdc_labels'] and MT.usable(r)['joint_fit']


def test_older_header_needs_references_of_the_same_visit_camera_and_header():
    me = _r('jaaa01aaq', 40.0, -230.0, n=4, npm=3)
    assert MT.judge_image(me, [])['state'] == 'unchecked'
    assert MT.judge_image(me, [_r('jaaa01abq', 40.3, -230.2, npm=4)])['state'] == 'unchecked'           # 4 stars: not a reference
    assert MT.judge_image(me, [_r('jaaa01abq', 40.3, -230.2, br='not_judged')])['state'] == 'unchecked'
    assert MT.judge_image(me, [_r('jaaa02abq', 40.3, -230.2)])['state'] == 'unchecked'                  # another visit
    assert MT.judge_image(me, [_r('iaaa01abq', 40.3, -230.2)])['state'] == 'unchecked'                  # another camera
    assert MT.judge_image(me, [_r('jaaa01abq', 40.3, -230.2, wcs=G)])['state'] == 'unchecked'           # another header type
    r = MT.judge_image(me, [_r('jaaa01abq', 40.3, -230.2)])
    assert r['state'] == 'trusted' and r['basis'] == 'siblings' and MT.usable(r)['reference_or_guess']
    u = MT.judge_image(me, [])
    assert MT.usable(u) == {'joint_fit': True, 'gdc_labels': False, 'reference_or_guess': False}


def test_disagreement_is_check_not_a_veto_and_many_matches_are_kept():
    m = [_r('jaaa01abq', 0.0, 0.0), _r('jaaa01acq', 0.2, 0.1)]
    r = MT.judge_image(_r('jaaa01aaq', 9.0, 4.0, n=4, npm=3), m)
    assert r['state'] == 'check' and MT.usable(r)['joint_fit'] and not MT.usable(r)['reference_or_guess']
    r = MT.judge_image(_r('jaaa01aaq', 9.0, 4.0, n=25, npm=12), m)
    assert r['state'] == 'trusted' and r['label'] == 'differs from siblings'


def _moving(n=6, step=9.0, ang=20.0):
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    return [_r(f'idi517a{k}q', 500 + k * step * c, 100 + k * step * s, t=k) for k in range(n)]


def test_moving_pointing_passes_on_the_line_and_fails_off_it():
    m = _moving()
    c, s = np.cos(np.radians(20.0)), np.sin(np.radians(20.0))
    on = _r('idi517zzq', 500 + 2.5 * 9 * c, 100 + 2.5 * 9 * s, n=6, npm=3)              # between two steps, on the line
    r = MT.judge_image(on, m)
    assert r['state'] == 'trusted' and r['label'] == 'moving pointing' and not MT.usable(r)['gdc_labels']
    off = _r('idi517zzq', 500 + 2.5 * 9 * c - 8 * s, 100 + 2.5 * 9 * s + 8 * c, n=6, npm=3)   # 8 px off the line
    assert MT.judge_image(off, m)['state'] == 'check'
    far = _r('idi517zzq', 500 + 30 * 9 * c, 100 + 30 * 9 * s, n=6, npm=3)               # on the line, far beyond the range
    assert MT.judge_image(far, m)['state'] == 'check'


def test_line_test_does_not_apply_to_a_still_visit_or_scattered_references():
    still = [_r(f'jaaa01a{k}q', 0.1 * k, 0.0, t=k) for k in range(5)]
    assert not MT.line_test(9.0, 0.0, [(q['sx'], q['sy'], q['t']) for q in still])['applies']
    rng = np.random.default_rng(1); sc = [(float(a), float(b), k) for k, (a, b) in enumerate(rng.normal(0, 20, (6, 2)))]
    assert not MT.line_test(0.0, 0.0, sc)['applies']


def test_spike_visit_cannot_vouch_for_itself():
    """A visit in which every image is a spike match: they agree with each other, but none passes brightness, so none is
    a reference; and a normal-brightness image is never trusted through them."""
    bad = [_r(f'jbbb01a{k}q', 30.0, 12.0, n=4, npm=3, br='reject') for k in range(5)]
    res = MT.judge_field(bad)
    assert all(v['state'] == 'not_trusted' for v in res.values())
    assert MT.judge_image(_r('jbbb01zzq', 30.1, 12.1, n=4, npm=3), bad)['state'] == 'unchecked'


def test_result_does_not_depend_on_the_order_of_images():
    rows = _moving() + [_r('idi517zzq', 520.0, 108.0, n=5, npm=3), _r('jaaa01aaq', 1.0, 1.0, wcs=G), _r('jaaa01abq', 30.0, 2.0, n=3, npm=3, wcs=G),
                        _r('jccc01aaq', 5.0, 5.0), _r('jccc01abq', 5.4, 5.2), _r('jccc01acq', 50.0, 5.0, n=4, npm=2)]
    a = MT.judge_field(rows)
    for seed in range(5):
        q = rows[:]; random.Random(seed).shuffle(q)
        assert MT.judge_field(q) == a


# ---- agreement by construction (audit review 50, mark D-6) ----
def test_two_wrong_matches_one_seeded_from_the_other_are_not_trusted():
    """A wrong match of normal brightness found by its own search, and a visit-mate placed at its position by the group
    pass: they agree to 2 px by construction.  Neither may come out as plain 'trusted'."""
    a = _r('jddd01aaq', 120.0, -40.0, n=6, npm=5)                       # own search (wrong, but nothing here can know)
    b = _r('jddd01abq', 120.6, -40.3, n=6, npm=5, placed=True)          # placed from a
    res = MT.judge_field([a, b])
    assert res['jddd01aaq']['state'] == 'unchecked'                     # its only mate was placed: no reference
    assert res['jddd01abq']['state'] == 'trusted' and res['jddd01abq']['label'] == 'placed from sibling'
    assert not MT.usable(res['jddd01abq'])['gdc_labels'] and not MT.usable(res['jddd01abq'])['reference_or_guess']
    assert not MT.usable(res['jddd01aaq'])['gdc_labels']                # so neither feeds labels or guides another image


def test_placed_images_cannot_vouch_for_each_other():
    c = _r('jddd02aaq', 5.0, 5.0, placed=True); d = _r('jddd02abq', 5.2, 5.1, placed=True)
    res = MT.judge_field([c, d])
    assert res['jddd02aaq']['state'] == 'unchecked' and res['jddd02abq']['state'] == 'unchecked'


def test_placed_image_with_a_gaia_header_is_judged_by_the_header():
    r = MT.judge_image(_r('jddd03aaq', 0.5, 0.2, wcs=G, placed=True), [])
    assert r['state'] == 'trusted' and r['basis'] == 'header' and r['label'] == ''       # the header is independent evidence


def test_own_search_image_with_own_search_reference_is_unchanged():
    r = MT.judge_image(_r('jddd04aaq', 5.0, 5.0), [_r('jddd04abq', 5.3, 5.2), _r('jddd04acq', 5.1, 5.0, placed=True)])
    assert r['state'] == 'trusted' and r['label'] == '' and r['n_ref'] == 1                # the placed mate is not counted


# ---- the 'placed' key is required (audit review 51) ----
def test_a_row_without_the_placed_key_is_an_error():
    import pytest
    a = _r('jeee01aaq', 5.0, 5.0); b = _r('jeee01abq', 5.2, 5.1); del b['placed']
    with pytest.raises(KeyError, match='placed'):
        MT.judge_image(a, [b])                                   # the mate lacks it
    with pytest.raises(KeyError, match='placed'):
        MT.judge_image(b, [a])                                   # the image itself lacks it


def test_unknown_origin_counts_as_placed():
    for unknown in (None, float('nan'), 'unknown', '', 0, 1):    # only real booleans are taken as given
        a = _r('jeee02aaq', 5.0, 5.0); m = _r('jeee02abq', 5.2, 5.1, placed=unknown)
        assert MT.judge_image(a, [m])['state'] == 'unchecked', unknown          # an unknown mate is no reference
        own = _r('jeee02acq', 5.1, 5.0); u = _r('jeee02adq', 5.0, 5.0, placed=unknown)
        r = MT.judge_image(u, [own]); assert r['label'] == 'placed from sibling', unknown


# ---- visit-relative brightness in the 'check' branch (audit review 52, mark D-8) ----
def _rb(image, sx, sy, off, **k):
    r = _r(image, sx, sy, **k); r['br_offset'] = off; return r


def test_check_image_far_from_its_visits_brightness_is_not_trusted():
    refs = [_rb(f'jfff01a{c}q', 1.4, 11.0, o, n=15, npm=8) for c, o in zip('abcd', (-1.0, -1.5, -1.5, -1.0))]
    r = MT.judge_image(_rb('jfff01ayq', -236.8, 242.2, 3.8, n=4, npm=3), refs)             # the ddo_190 case: +5 mag relative
    assert r['state'] == 'not_trusted' and r['basis'] == 'relative brightness'
    assert MT.judge_image(_rb('jfff01ayq', -236.8, 242.2, 2.5, n=4, npm=3), refs)['state'] == 'check'      # +3.75: inside 4 mag
    assert MT.judge_image(_rb('jfff01ayq', -236.8, 242.2, 3.8, n=4, npm=3), refs[:1])['state'] == 'check'  # one reference: not judged
    assert MT.judge_image(_r('jfff01ayq', -236.8, 242.2, n=4, npm=3), refs)['state'] == 'check'            # no offset: not judged
    assert MT.judge_image(_rb('jfff01ayq', -236.8, 242.2, 3.8, n=4, npm=3), [_r(m['image'], m['sx'], m['sy'], n=15, npm=8) for m in refs])['state'] == 'check'


def test_relative_brightness_never_touches_other_branches():
    refs = [_rb(f'jfff02a{c}q', 5.0, 5.0, 0.0, n=15, npm=8) for c in 'abc']
    assert MT.judge_image(_rb('jfff02ayq', 5.3, 5.1, 6.0), refs)['state'] == 'trusted'                     # agrees with siblings
    assert MT.judge_image(_rb('jfff02ayq', 300.0, 5.0, 6.0, n=30, npm=25), refs)['state'] == 'trusted'     # many matches
    assert MT.judge_image(_rb('jfff02ayq', 300.0, 5.0, 6.0, n=4, npm=3, wcs=G), refs)['basis'] == 'header' # Gaia header: by the header
