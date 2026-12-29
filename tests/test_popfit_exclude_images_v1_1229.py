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


# ── through run_pop_fit's own loading (audit review 429 item 4) ─────────────────────────────────────────────────────────────
class _Stop(Exception):
    pass


def _load(tmp_path, monkeypatch, exclude, not_loaded=(), split=False, **kw):
    """run_pop_fit on a small v1 result up to the solver; returns the image names the solver is given.  Only the reader of the
    image files and the solver are replaced."""
    import json
    import numpy as np
    import pandas as pd
    v1 = ['j8aa01abq', 'j8aa01acq', 'idbb02xyq', 'idbb02xzq']
    names = [n + c for n in v1 for c in ('_hi', '_lo')] if split else v1
    d = tmp_path / 'F' / 'BP3M_results'
    d.mkdir(parents=True)
    (d / 'run_config.json').write_text(json.dumps(dict(image_names=names, split_ccd=split, min_stars_split_ccd=2, pos_err_floor=0.01,
                                                       poly_order=1, prior_hyperparams_cli={}, gaia_release='dr3')))
    ids = np.arange(1, 41, dtype=np.int64) * 128
    y = np.where(np.arange(40) % 2, 3000.0, 1000.0)
    spi = pd.DataFrame(dict(Gaia_id=ids, X=np.linspace(100, 4000, 40), Y=y, X_orig=np.linspace(100, 4000, 40), Y_orig=y))
    cat = pd.DataFrame(dict(Gaia_id=ids, ra=10 + ids * 1e-7, dec=5 + ids * 1e-7))
    have = [n for n in v1 if n not in not_loaded]

    def reader(*a, **k):
        im = {n: dict(filter='F814W' if n[0] == 'j' else 'F606W', instrument='ACS' if n[0] == 'j' else 'WFC3',
                      detector='WFC' if n[0] == 'j' else 'UVIS', naxis1=4096, naxis2=4096) for n in have}
        return im, {n: spi.copy() for n in have}, cat.copy()

    def solver(imgs, filtered_spi, gaia_catalog, star_id_to_idx, image_names, star_in_image, *a, **k):
        assert set(imgs) == set(filtered_spi) == set(image_names)
        raise _Stop(sorted(image_names))

    for mod in (P, __import__('bp3m.data_loader_flc', fromlist=['x'])):
        monkeypatch.setattr(mod, 'load_image_data_flc', reader, raising=False)
    monkeypatch.setattr(P, 'BP3MSolver', solver, raising=False)
    monkeypatch.setattr(__import__('bp3m.solver', fromlist=['x']), 'BP3MSolver', solver)
    monkeypatch.setattr(P, '_EXCLUDE_IMAGES', exclude)
    with pytest.raises(_Stop) as e:
        P.run_pop_fit(tmp_path, 'F', use_qso_anchors=False, no_plots=True, **kw)
    return e.value.args[0]


def test_loading_without_the_option_gives_all_images(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, None) == ['idbb02xyq', 'idbb02xzq', 'j8aa01abq', 'j8aa01acq']


def test_loading_leaves_only_the_named_exposure_out(tmp_path, monkeypatch, capsys):
    assert _load(tmp_path, monkeypatch, {'j8aa01abq'}) == ['idbb02xyq', 'idbb02xzq', 'j8aa01acq']
    out = capsys.readouterr().out
    assert 'not independent of them' in out and 'left out on purpose' in out and 'are not loaded now' not in out


def test_loading_leaves_both_chips_out(tmp_path, monkeypatch):
    got = _load(tmp_path, monkeypatch, {'j8aa01abq'}, split=True)
    assert got == [n + c for n in ('idbb02xyq', 'idbb02xzq', 'j8aa01acq') for c in ('_hi', '_lo')]


def test_another_missing_image_stays_an_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match='1 v1 images missing.*idbb02xzq'):
        _load(tmp_path, monkeypatch, {'j8aa01abq'}, not_loaded=('idbb02xzq',))


def test_another_missing_image_stays_an_error_with_both_options(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match='1 v1 images missing.*idbb02xzq'):
        _load(tmp_path, monkeypatch, {'j8aa01abq'}, not_loaded=('idbb02xzq',), restrict_filters=['F606W', 'F814W'])


def test_both_options_together(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, {'j8aa01abq'}, restrict_filters=['F814W']) == ['j8aa01acq']
