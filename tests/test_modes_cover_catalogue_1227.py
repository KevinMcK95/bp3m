"""12-27 (audit review 232 item 1; T2-HE stop of 1386zn): the field modes hold every Gaia star with a PM of the JOINT catalogue,
also the ones that enter through another telescope's store.  Unit tests of bp3m.gaia_d4k.cover_catalogue / defer_cover with the
fixtures of test_modes_cover_1223 (a fake extension that copies the original rows), and source tests of the two call sites."""
import ast, hashlib, json
from dataclasses import dataclass
import numpy as np, pandas as pd, pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mk(p, ids):
    np.savez(p, source_id=np.asarray(ids, np.int64)); Path(str(p) + '.json').write_text(json.dumps({'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}))


@dataclass(frozen=True)
class _Model:
    modes: object = None
    is_d4k: bool = True


@pytest.fixture
def fam(tmp_path, monkeypatch):
    from bp3m import gaia_d4k as D, gaia_modes_extend as E, gaia_model as GM
    monkeypatch.setattr(D, '_sha', lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    monkeypatch.setattr(D, '_PENDING_COVER_IDS', None)
    copy = tmp_path / 'copy.csv'
    pd.DataFrame({'source_id': [10, 20, 30, 40, 50, 60], 'ra': [10.0, 10.001, 10.2, 10.3, 10.002, 10.4], 'dec': [-50.0] * 6,
                  'd4k_status': [D.STATUS_D4K] * 5 + ['2p']}).to_csv(copy, index=False)
    base = tmp_path / 'd4kmodes_x_fpabc_key.npz'; _mk(base, [10, 20])
    calls = []

    def fake_extend(npz, copies, extra, out):
        assert not Path(out).exists()
        with np.load(npz) as z:
            b = z['source_id']
        extra = np.unique(np.asarray(extra, np.int64)); assert not np.isin(extra, b).any()
        _mk(Path(out), np.r_[b, extra]); calls.append((Path(npz).name, extra.tolist(), Path(out).name))
        return {'n_added': len(extra), 'new_check_rel_err': 0.001}
    monkeypatch.setattr(E, 'extend_field_modes', fake_extend)
    state = {'m': _Model(modes=str(base))}
    monkeypatch.setattr(GM, 'current', lambda: state['m'])
    monkeypatch.setattr(GM, 'set_current', lambda m: state.__setitem__('m', m))
    return D, base, [str(copy)], calls, state


def _cat(ids, pm):
    return pd.DataFrame({'Gaia_id': np.asarray(ids, np.int64), 'pmra': np.asarray(pm, float)})


def test_a_gaia_star_from_the_other_telescope_gets_its_row_and_the_model_points_at_the_new_file(fam, capsys):
    """The case of 1386zn: star 30 is in the joint catalogue with a PM (seen by a Euclid unit outside the HST footprints) and not in
    the mode file built from the HST footprints.  Before the change nothing added it and FieldModes.align refused the fit."""
    D, base, copies, calls, state = fam; b0 = base.read_bytes()
    out = D.cover_catalogue(_cat([10, 20, 30], [1.0, 2.0, 3.0]), copies, what='joint catalogue with EuclidStore')
    assert out.name == base.stem + '_ext1.npz' and calls == [(base.name, [30], out.name)]
    assert sorted(np.load(out)['source_id'].tolist()) == [10, 20, 30]
    assert Path(state['m'].modes) == out.resolve()                         # the process's model is the new file
    assert base.read_bytes() == b0                                         # the original file is untouched
    txt = capsys.readouterr().out
    assert '1 d4k source(s) with a PM were not in' in txt and 'largest distance of an added star from the nearest original source' in txt

def test_the_printed_distance_is_the_sky_distance_to_the_nearest_original_source(fam, capsys):
    D, base, copies, calls, state = fam
    D.cover_catalogue(_cat([30], [1.0]), copies)
    txt = capsys.readouterr().out
    want = (10.2 - 10.001) * np.cos(np.radians(-50.0)) * 3600.0          # nearest original source is id 20 at ra 10.001
    assert f'{want:.1f} arcsec' in txt, txt


def test_the_original_rows_stay_first_and_unchanged(fam):
    D, base, copies, calls, state = fam
    out = D.cover_catalogue(_cat([30, 40], [1.0, 1.0]), copies)
    assert np.load(out)['source_id'][:2].tolist() == np.load(base)['source_id'].tolist() == [10, 20]


def test_a_star_without_a_pm_or_without_a_d4k_row_writes_nothing(fam):
    D, base, copies, calls, state = fam
    assert D.cover_catalogue(_cat([10, 30, 60, -5, 0, 999], [1.0, np.nan, 1.0, 1.0, 1.0, 1.0]), copies) == base
    assert calls == [] and state['m'].modes == str(base)                    # 30 has no PM; 60 is a 2p row; 999 is in no table


def test_two_runs_in_a_row_reuse_the_file(fam):
    D, base, copies, calls, state = fam
    o1 = D.cover_catalogue(_cat([10, 30], [1.0, 1.0]), copies)
    o2 = D.cover_catalogue(_cat([10, 30], [1.0, 1.0]), copies)             # same process, model already points at _ext1
    state['m'] = _Model(modes=str(base))                                   # a NEW run starts from the base file again
    o3 = D.cover_catalogue(_cat([10, 30], [1.0, 1.0]), copies)
    assert o1 == o2 == o3 and len(calls) == 1 and Path(state['m'].modes) == o1.resolve()


def test_ids_handed_on_by_step_4g_go_into_the_same_single_call(fam):
    D, base, copies, calls, state = fam
    D.defer_cover([40, 40, 10])                                            # matched HST ids, one of them missing
    out = D.cover_catalogue(_cat([30], [1.0]), copies)                     # + one star from the other telescope
    assert calls == [(base.name, [30, 40], out.name)] and out.name.endswith('_ext1.npz')
    assert D._PENDING_COVER_IDS is None                                    # used once


def test_a_model_without_field_modes_is_left_alone(fam):
    D, base, copies, calls, state = fam
    state['m'] = _Model(modes=None)
    assert D.cover_catalogue(_cat([30], [1.0]), copies) is None and calls == []
    state['m'] = _Model(modes=str(base), is_d4k=False)
    assert D.cover_catalogue(_cat([30], [1.0]), copies) is None and calls == []


def test_a_refused_extension_is_an_error_and_the_model_is_not_changed(fam, monkeypatch):
    """Review 232 item 1b: if the 1 % check refuses, nothing is written and the run stops; no looser tolerance, no dropped star."""
    D, base, copies, calls, state = fam
    from bp3m import gaia_modes_extend as E

    def refuse(npz, copies_, extra, out):
        raise D.D4KError('covariance check 3.2 % > 1 %: nothing written')
    monkeypatch.setattr(E, 'extend_field_modes', refuse)
    with pytest.raises(D.D4KError):
        D.cover_catalogue(_cat([30], [1.0]), copies)
    assert state['m'].modes == str(base) and not list(base.parent.glob('*_ext*.npz'))


# ── the two call sites, from the source ──────────────────────────────────────────────────────────────────────────────────────
def test_run_alignment_covers_the_catalogue_after_the_joins_and_before_the_solver():
    src = (ROOT / 'bp3m' / 'pipeline' / 'run_alignment.py').read_text()
    i_join, i_go, i_cov, i_solver = (src.index(k) for k in ('imgs, filtered_spi, gaia_catalog, _maps = join_ground(', 'gaia_catalog, _go_info = _go_add(',
                                                             '_d4k_cov.cover_catalogue(gaia_catalog,', '# ── Initialise solver'))
    assert i_join < i_go < i_cov < i_solver                                # the catalogue is final (stores joined, Gaia-only stars added)
    blk = src[src.index('# ── 12-27 (audit review 232 item 1)'):i_solver]
    assert 'if _ground or _d4k_cov._PENDING_COVER_IDS is not None:' in blk  # an HST-only run (no store, nothing handed on) does not come here
    assert '_tel_tabs_cov(data_root, field_name, gaia_csv)' in blk          # the run's tables INCLUDING the other telescope's list


def test_step_4g_of_an_hst_only_run_is_the_call_it_was():
    """An HST-only run (and every single-image run) keeps Step 4g's own call with the ids of the HST match tables: same file, same
    name as before this change.  Only a JOINT run with a store hands the ids on."""
    src = (ROOT / 'bp3m_run.py').read_text(); blk = src[src.index('# ── Step 4g (12-23)'):src.index('# ── Step 5: Bayesian alignment')]
    assert "and not getattr(args, 'fit_indv_images_only', False))" in blk
    assert "getattr(args, 'use_euclid', False) or getattr(args, 'use_cfht', False) or getattr(args, 'use_lsst', False)" in blk
    i_def, i_el = blk.index('if _need_g and _joint_store_g:'), blk.index('elif _need_g:')
    assert i_def < i_el and '_d4k_g.defer_cover(np.concatenate(_need_g))' in blk[i_def:i_el]
    old = blk[i_el:]
    assert '_new_g = _d4k_g.ensure_modes_cover(_cur_g, [str(p) for p in _tel_tables_g(output_dir, field, [Path(p) for p in _gaia_override()])],' in old
    assert 'np.concatenate(_need_g))' in old and '_gm_setc_g(_dc_replace_g(_gm_cur_g(), modes=str(Path(_new_g).resolve())))' in old
    ast.parse(src)
