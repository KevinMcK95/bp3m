"""12-27 (joint HST + JWST run 1386zw): --use_indv_outputs looked for every image's match files under HST/mastDownload/HST, so all
JWST images started cold ('no matched_gaia.csv').  The match file and status file are read from the image's own telescope folder."""
import contextlib
import hashlib
import io
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bp3m.pipeline import run_alignment as RA                        # noqa: E402
from bp3m.pipeline.cross_match import XMATCH_ALGO_VERSION            # noqa: E402

IDS = np.array([1280, 2560, 3840, 5120], np.int64)
IND = 'BP3M_indv_results_t'


def _image(root, base, tel, a, version=XMATCH_ALGO_VERSION, md5=None):
    from bp3m.gaia_release import current
    d = root / 'F' / tel / 'mastDownload' / tel / base
    d.mkdir(parents=True)
    (d / 'matched_gaia.csv').write_text(f'gaia_source_id\n{base}\n')
    (d / 'xmatch_status.json').write_text(json.dumps({'status': 'success', 'params': {'xmatch_algo_version': version}}))
    o = root / 'F' / IND / base
    o.mkdir(parents=True)
    m = hashlib.md5((d / 'matched_gaia.csv').read_bytes()).hexdigest()
    (o / 'run_config.json').write_text(json.dumps({'gaia_release': current().name, 'matched_gaia_md5': md5 or m}))
    pd.DataFrame([dict(image_name=base, a=a, b=0.0, c=0.0, d=a, delta_ra0_mas=1.0, delta_dec0_mas=2.0)]).to_csv(
        o / 'image_transformations.csv', index=False)
    pd.DataFrame({'Gaia_id': IDS}).to_csv(o / 'stellar_astrometry.csv', index=False)
    np.savez(o / 'use_for_fit.npz', **{base: np.array([True, True, True, False])})
    np.savez(o / 'star_indices.npz', **{base: np.arange(4)})


def _solver(names):
    return types.SimpleNamespace(
        n_stars=4, star_id_to_idx={int(g): i for i, g in enumerate(IDS)}, images={n: {} for n in names}, N_R=6,
        _img_data={n: dict(sidx=np.arange(4), r_init=np.zeros(6), use_for_fit=np.ones(4, bool)) for n in names})


@pytest.fixture(autouse=True)
def _plain_files(monkeypatch):
    """un-keyed file names; the Gaia package and HST-settings checks have their own tests"""
    from bp3m import gaia_model, hst_prior, match_files
    monkeypatch.setattr(match_files, 'path', lambda d, kind: d / {'matched': 'matched_gaia.csv', 'status': 'xmatch_status.json'}[kind])
    monkeypatch.setattr(gaia_model, 'package_key', lambda: None)
    monkeypatch.setattr(hst_prior, 'check_recorded', lambda *a, **k: False)


def _go(root, names):
    s, buf = _solver(names), io.StringIO()
    s.gaia_model = types.SimpleNamespace(spec=__import__('bp3m.gaia_model', fromlist=['x']).parse_recorded(None).spec)
    with contextlib.redirect_stdout(buf):
        st = RA._apply_indv_init(s, names, root, 'F', indv_results_name=IND)
    return s, st


def test_both_telescopes_start_from_their_own_fits(tmp_path):
    _image(tmp_path, 'jh1', 'HST', 1.01); _image(tmp_path, 'jw1_nrca1', 'JWST', 1.02)
    s, st = _go(tmp_path, ['jh1', 'jw1_nrca1'])
    assert (st['n_warm'], st['n_fallback']) == (2, 0), st['fallback_reasons']
    assert s._img_data['jh1']['r_init'][0] == 1.01 and s._img_data['jw1_nrca1']['r_init'][0] == 1.02
    assert s._img_data['jw1_nrca1']['use_for_fit'].tolist() == [True, True, True, False]     # the rejected star stays out


def test_jwst_only(tmp_path):
    _image(tmp_path, 'jw1_nrca1', 'JWST', 1.02)
    _, st = _go(tmp_path, ['jw1_nrca1'])
    assert (st['n_warm'], st['n_fallback']) == (1, 0)


def test_jwst_provenance_is_still_checked(tmp_path):
    _image(tmp_path, 'jh1', 'HST', 1.01); _image(tmp_path, 'jw1_nrca1', 'JWST', 1.02, md5='0' * 32)
    _image(tmp_path, 'jw1_nrca2', 'JWST', 1.02, version=XMATCH_ALGO_VERSION - 1)
    s, st = _go(tmp_path, ['jh1', 'jw1_nrca1', 'jw1_nrca2'])
    assert (st['n_warm'], st['n_fallback']) == (1, 2)
    assert any('md5' in r for r in st['fallback_reasons']) and any('match algo' in r for r in st['fallback_reasons'])
    assert not s._img_data['jw1_nrca1']['r_init'].any()


def test_hst_only_and_missing_match_file(tmp_path):
    _image(tmp_path, 'jh1', 'HST', 1.01); _image(tmp_path, 'jh2', 'HST', 1.03)
    (tmp_path / 'F/HST/mastDownload/HST/jh2/matched_gaia.csv').unlink()
    _, st = _go(tmp_path, ['jh1', 'jh2'])
    assert st['n_warm'] == 1 and st['fallback_reasons'] == {'no matched_gaia.csv': 1}
