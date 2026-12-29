"""bp3m-pop-fit --exclude_images on the v1 data path (12-29, port of 3c0ca12): the exposures are left out, both chips; a name that
is not in the fit and an empty rest are errors; the option is no longer refused with the v1 data source."""
import argparse
import inspect

import pytest

from bp3m.pipeline import run_pop_fit as P

NAMES = ['j8aa01abq_hi', 'j8aa01abq_lo', 'j8aa01acq', 'idbb02xyq_hi', 'idbb02xyq_lo']
IMGS = {n: dict(filter='F814W' if n.startswith('j') else 'F606W', instrument='ACS' if n.startswith('j') else 'WFC3',
                detector='WFC' if n.startswith('j') else 'UVIS') for n in NAMES}


def test_both_chips_left_out():
    assert P._restrict_images(NAMES, IMGS, None, None, None, {'j8aa01abq'}) == ['j8aa01acq', 'idbb02xyq_hi', 'idbb02xyq_lo']


def test_without_the_option_nothing_changes():
    assert P._restrict_images(NAMES, IMGS, None, None) == NAMES
    assert P._restrict_images(NAMES, IMGS, None, None, None, None) == NAMES


def test_unknown_name_is_an_error():
    with pytest.raises(RuntimeError, match='j8zz99zzq'):
        P._restrict_images(NAMES, IMGS, None, None, None, {'j8aa01acq', 'j8zz99zzq'})


def test_together_with_a_filter():
    # an exposure of another filter is in the field: named, already left out by the filter, no error
    assert P._restrict_images(NAMES, IMGS, ['F814W'], None, None, {'idbb02xyq', 'j8aa01abq'}) == ['j8aa01acq']


def test_nothing_left_is_an_error():
    with pytest.raises(RuntimeError, match='no images left'):
        P._restrict_images(NAMES, IMGS, None, None, None, {'j8aa01abq', 'j8aa01acq', 'idbb02xyq'})


def test_v1_source_takes_the_option_and_still_refuses_the_v2_only_ones():
    p = argparse.ArgumentParser()
    p.add_argument('--use_master_v2', action='store_true')
    p.add_argument('--exclude_images', default=None)
    p.add_argument('--galaxy_anchors', default=None)
    P.check_v1_branch_noops(p, p.parse_args(['--exclude_images', 'x.txt']))
    with pytest.raises(SystemExit, match='galaxy_anchors'):
        P.check_v1_branch_noops(p, p.parse_args(['--galaxy_anchors', 'x.csv']))


def test_the_v1_loader_branch_passes_the_names():
    src = inspect.getsource(P)
    calls = [c.split('\n\n')[0] for c in src.split('image_names = _restrict_images(')[1:]]
    assert len(calls) == 1 and '_EXCLUDE_IMAGES)' in calls[0][:200]


def test_a_run_without_hst_refuses_the_option():
    with pytest.raises(SystemExit, match='without HST'):
        P.check_exclude_images_data_path(['euclid'], {'j8aa01abq'})
    P.check_exclude_images_data_path(['euclid'], None)
    P.check_exclude_images_data_path(None, {'j8aa01abq'})          # older runs and HST runs record no list, or one with hst
    P.check_exclude_images_data_path(['hst', 'euclid'], {'j8aa01abq'})
