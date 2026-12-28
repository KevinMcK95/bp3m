"""12-28: ids of the field catalogue are read exactly, also when some rows have none.  Read without a type, one empty cell makes
the column decimal and rounds the ids (Phoenix: 41 of 328 stars were still found by id in the ground step, without a word)."""
import numpy as np
import pandas as pd
import pytest

from bp3m import match_files as mf

IDS = [4611686018427387905, 2306034008347312896 + 128, 512]


@pytest.mark.parametrize('empty', [False, True])
@pytest.mark.parametrize('kw', [{}, {'usecols': ['gaia_source_id', 'filter_camera', 'mag_norm_wmean']},
                                {'dtype': {'filter_camera': str}}])
def test_ids_exact(tmp_path, monkeypatch, empty, kw):
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    rows = [f'{g},F606W/ACS,{20 + i}' for i, g in enumerate(IDS)] + ([',F606W/ACS,25'] if empty else [])
    (tmp_path / 'cross_match_catalog.csv').write_text('gaia_source_id,filter_camera,mag_norm_wmean\n' + '\n'.join(rows) + '\n')
    d, paths = mf.read_field_csv(tmp_path, 'cross_match_catalog', **kw)
    assert len(paths) == 1 and len(d) == 3 + empty
    k = d[d.gaia_source_id.notna()]
    assert [int(g) for g in k.gaia_source_id] == IDS
    # as the ground step uses it: magnitudes looked up by the star's own id
    m = k.set_index(k.gaia_source_id.astype(np.int64)).mag_norm_wmean
    assert pd.Series(np.array(IDS, np.int64)).map(m).tolist() == [20, 21, 22]


def test_callers_dict_is_not_changed(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    (tmp_path / 'cross_match_catalog.csv').write_text('gaia_source_id,a\n5,1\n')
    t = {'a': float}
    mf.read_field_csv(tmp_path, 'cross_match_catalog', dtype=t)
    assert t == {'a': float}


# 12-28 (audit review 334 item 3): two ids that round to the SAME number; read as decimals each star can get the other's magnitude
A, B = 2306034008347312896, 2306034008347312896 + 128


def _two_stars(tmp_path, monkeypatch):
    assert A != B and float(A) == float(B)
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    rows = ['gaia_source_id,filter_camera,mag_norm_wmean,n_trustworthy,gaia_gmag,gaia_bpmag,gaia_rpmag']
    for g, m in ((B, 24.0), (A, 20.0), ('', 26.0)):
        rows += [f'{g},F606W/ACS,{m},3,{m},{m + 1},{m - 1}', f'{g},F814W/ACS,{m - 0.5},3,{m},{m + 1},{m - 1}']
    (tmp_path / 'cross_match_catalog.csv').write_text('\n'.join(rows) + '\n')


def test_two_ids_that_round_alike_keep_their_magnitudes(tmp_path, monkeypatch):
    _two_stars(tmp_path, monkeypatch)
    d = mf.read_field_csv(tmp_path, 'cross_match_catalog')[0]
    d = d[(d.filter_camera == 'F606W/ACS') & d.gaia_source_id.notna()].drop_duplicates('gaia_source_id')
    m = d.set_index(d.gaia_source_id.astype(np.int64)).mag_norm_wmean
    assert pd.Series(np.array([A, B], np.int64)).map(m).tolist() == [20.0, 24.0]


def test_validator_figure_keeps_them_apart(tmp_path, monkeypatch, capsys):
    from bp3m.pipeline import hst_catalog_crossmatch as hc
    from gaia_cross_match import validator as va
    fd = tmp_path / 'F'
    fd.mkdir()
    _two_stars(fd, monkeypatch)
    got = {}
    monkeypatch.setattr(hc, '_plot_cmds', lambda wide, gaia, out, **k: got.update(wide=wide.copy(), gaia=gaia.copy()))
    monkeypatch.setattr(hc, '_plot_color_color', lambda wide, gaia, out, **k: got.update(cc=gaia.copy()))
    va.plot_photometry_catalog(str(tmp_path), 'F')
    w = got['wide'].sort_values('gaia_source_id')
    assert [int(g) for g in w.gaia_source_id] == [A, B] and w.gaia_source_id.dtype == np.int64
    assert w.mag_wmean_F606W.tolist() == [20.0, 24.0] and w.mag_wmean_F814W.tolist() == [19.5, 23.5]
    assert sorted(zip(got['gaia'].source_id, got['gaia'].gmag)) == [(A, 20.0), (B, 24.0)]
    assert sorted(zip(got['cc'].source_id, got['cc'].gmag)) == [(A, 20.0), (B, 24.0)]
    assert 'failed' not in capsys.readouterr().out
