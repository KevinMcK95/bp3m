"""12-24 (Kevin's decision 7; audit reviews 39, 43): the three-veto trust rule for an accepted match (labels only)."""
import random
import numpy as np
from bp3m import match_trust as MT

G = 'IDC_2731450pi-FIT_IMG_GAIAeDR3'; O = 'IDC_4bb1536mj-GSC240'


def _r(image, sx, sy, n=6, npm=5, br='pass', wcs=O, t=None):
    return dict(image=image, visit=image[:6], camera=image[0], wcs=wcs, sx=sx, sy=sy, n=n, n_gaia_pm=npm, brightness=br,
                t=float('nan') if t is None else t)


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
