"""12-28 BP3M_XMATCH_LOCAL_FILL (rule L2, audit R640-R664): stars without a motion are matched at the motion of their own patch
of sky where the well-measured stars prove one; off (default) and unproven = unchanged to the last digit."""
import numpy as np, pandas as pd, pytest
from gaia_cross_match import cross_match as CM, local_fill as LF

R0, D0 = 6.02, -72.08                       # 47Tuc-like: a cluster 5 mas/yr away from the stars that fill the box


def _table(seed=1, cluster=True):
    r = np.random.default_rng(seed); n, m, b = 4000, 600, 60
    ra = np.r_[R0 + r.uniform(-1, 1, n) / np.cos(np.radians(D0)), R0 + r.normal(0, .02, m + b) / np.cos(np.radians(D0))]
    dec = np.r_[D0 + r.uniform(-1, 1, n), D0 + r.normal(0, .02, m + b)]
    c = (5.2, -2.5) if cluster else (.5, -1.2)
    pa = np.r_[r.normal(.5, .3, n), r.normal(c[0], .3, m + b)]; pd_ = np.r_[r.normal(-1.2, .3, n), r.normal(c[1], .3, m + b)]
    t = pd.DataFrame({'ra': ra, 'dec': dec, 'pmra': pa, 'pmdec': pd_, 'parallax': 0.2, 'pmra_error': .1, 'pmdec_error': .1, 'parallax_error': .1,
                      'ra_error': .1, 'dec_error': .1, 'ref_epoch': 2016.0, 'q0_ref_ok': True, 'pseudocolour': np.nan, 'nu_eff_used_in_astrometry': 1.5, 'gmag': 17.0, 'bp_rp': 1.0,
                      'ecl_lat': -60.0, 'astrometric_params_solved': 31, 'phot_g_mean_mag': 17.0, 'source_id': np.arange(len(ra)) + 1})
    t.loc[n + m:, ['pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error', 'parallax_error']] = np.nan       # the last b rows: cluster stars without a motion
    for x in ('ra_dec', 'ra_parallax', 'ra_pmra', 'ra_pmdec', 'dec_parallax', 'dec_pmra', 'dec_pmdec', 'parallax_pmra', 'parallax_pmdec', 'pmra_pmdec'):
        t[x + '_corr'] = 0.0
    return t


def _filled(t, disc=(R0, D0, .05)):
    f = CM.field_fill_from_table(t); c = LF.cells_of_discs([disc])
    return f, dict(f, cells=LF.cell_values(t, f, c), n_cells=len(c))


def test_the_fault_and_the_cure():
    t = _table(); f, g = _filled(t); no = t.pmra.isna().to_numpy(); mjd = 52500.0       # 2002: 13.5 yr before the Gaia epoch
    truth = t.copy(); truth.loc[no, ['pmra', 'pmdec']] = (5.2, -2.5)
    r1, d1, _ = CM.propagate_gaia_with_cov(truth, mjd, fill_pm_plx=f)
    def off(fill):
        r, d, C = CM.propagate_gaia_with_cov(t, mjd, fill_pm_plx=fill)
        assert np.array_equal(r[~no], r1[~no]) and np.array_equal(d[~no], d1[~no])                          # a star with a motion is not touched
        return np.median(np.hypot((r - r1)[no] * np.cos(np.radians(D0)), (d - d1)[no]) * 3.6e6), C
    old, _ = off(f); new, C = off(LF.for_rows(t, g))
    assert old > 50 and new < 5, (old, new)                                                                 # mas: more than an ACS pixel, then a tenth
    assert np.isfinite(C).all()


def test_unproven_is_the_same_to_the_last_digit():
    t = _table(cluster=False); f, g = _filled(t)
    assert g['cells'] == {} and LF.for_rows(t, g) is g
    a, b = CM.propagate_gaia_with_cov(t, 52500.0, fill_pm_plx=f), CM.propagate_gaia_with_cov(t, 52500.0, fill_pm_plx=g)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def _rich(n_cluster, r_cluster, where=(R0, D0), n_field=3000, r_field=.3):
    """Rich field inside r_field deg about R0, D0 (field motion) and a cluster of radius r_cluster deg at <where>."""
    r = np.random.default_rng(3); q = np.sqrt(r.uniform(0, 1, n_field)) * r_field; w = r.uniform(0, 2 * np.pi, n_field); c = np.cos(np.radians(D0))
    ra = np.r_[R0 + q * np.cos(w) / c, where[0] + r.uniform(-1, 1, n_cluster) * r_cluster * .7 / c]; dec = np.r_[D0 + q * np.sin(w), where[1] + r.uniform(-1, 1, n_cluster) * r_cluster * .7]
    return pd.DataFrame({'ra': ra, 'dec': dec, 'pmra': np.r_[r.normal(.5, .4, n_field), r.normal(5.2, .1, n_cluster)], 'pmdec': np.r_[r.normal(-1.2, .4, n_field), r.normal(-2.5, .1, n_cluster)], 'pmra_error': .1, 'pmdec_error': .1})


def test_a_small_cluster_on_a_rich_field_is_found_by_the_small_disc(monkeypatch):
    f = {'pmra': .5, 'pmdec': -1.2, 'pm_sig': 1.}; j, k = (int(v) for v in LF.cell_of(R0, D0)); d0 = (j + .5) * LF.CELL_DEG; r0 = (k + .5) * LF.CELL_DEG / np.cos(np.radians(d0))
    t = _rich(300, 1.4 / 60, (r0, d0), n_field=12000)
    v = LF.cell_values(t, f, [(j, k)]); assert np.hypot(v[j, k][0] - 5.2, v[j, k][1] + 2.5) < .3
    monkeypatch.setattr(LF, 'SMALL_ARCMIN', ()); assert LF.cell_values(t, f, [(j, k)]) == {}                 # before


def test_no_larger_disc_after_a_failure():
    """A cluster 7 arcmin away must not give its motion to this cell, although a disc of 9 arcmin would prove it."""
    f = {'pmra': .5, 'pmdec': -1.2, 'pm_sig': 1.}; j, k = (int(v) for v in LF.cell_of(R0, D0)); d0 = (j + .5) * LF.CELL_DEG; r0 = (k + .5) * LF.CELL_DEG / np.cos(np.radians(d0))
    t = _rich(6000, 1.2 / 60, (r0, d0 + 7 / 60.), n_field=12000); s = np.hypot((t.ra - r0) * np.cos(np.radians(d0)), t.dec - d0) * 60
    near = (t.pmra - 5.2).abs() < 1; assert (near & (s < 9)).sum() - (~near & (s < 9)).sum() > 5 * np.sqrt((s < 9).sum())      # the 9 arcmin disc would
    assert (s < 4.5).sum() >= LF.MIN_ROWS and LF.cell_values(t, f, [(j, k)]) == {}


def test_too_few_rows_in_the_small_discs_keeps_the_field_value():
    """80 cluster rows inside 1.5 and 3 arcmin prove nothing by themselves (audit review 362 item 3 d)."""
    f = {'pmra': .5, 'pmdec': -1.2, 'pm_sig': 1.}; j, k = (int(v) for v in LF.cell_of(R0, D0)); d0 = (j + .5) * LF.CELL_DEG; r0 = (k + .5) * LF.CELL_DEG / np.cos(np.radians(d0))
    t = _rich(80, 1.2 / 60, (r0, d0), n_field=12000); s = np.hypot((t.ra - r0) * np.cos(np.radians(d0)), t.dec - d0) * 60
    t = t[(s > 3) | ((t.pmra - 5.2).abs() < 1)]; s = s[t.index]
    assert (s < 3).sum() < LF.MIN_ROWS <= (s < 4.5).sum() and LF.cell_values(t, f, [(j, k)]) == {}


def test_the_disc_that_proved_the_value_is_kept_and_printed():
    t = _table(); f, g = _filled(t); assert {v[3] for v in g['cells'].values()} <= set(LF.RADII_ARCMIN + LF.SMALL_ARCMIN)
    assert 'arcmin: ' in LF.for_rows(t, g)['discs'] and LF.discs_used({(0, 0): (1, 1, 1, 1.5), (0, 1): (1, 1, 1, 4.5), (0, 2): (1, 1, 1, 4.5)}) == '4.5 arcmin: 2, 1.5 arcmin: 1'


def test_a_value_proven_by_the_first_disc_is_not_replaced(monkeypatch):
    t = _table(); f, g = _filled(t); assert g['cells']
    monkeypatch.setattr(LF, 'SMALL_ARCMIN', ()); old = _filled(t)[1]['cells']
    assert {c: g['cells'][c] for c in old} == old


def test_one_value_for_all_rows_equals_the_field_value_path():
    t = _table(); f = CM.field_fill_from_table(t); n = len(t)
    g = dict(f, row_pmra=np.full(n, f['pmra']), row_pmdec=np.full(n, f['pmdec']), row_pm_sig=np.full(n, f['pm_sig']))
    a, b = CM.propagate_gaia_with_cov(t, 52500.0, fill_pm_plx=f), CM.propagate_gaia_with_cov(t, 52500.0, fill_pm_plx=g)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_the_value_belongs_to_the_place_not_to_the_images():
    t = _table(); _, a = _filled(t, (R0, D0, .05)); _, b = _filled(t, (R0 + .05, D0 - .02, .06)); s = set(a['cells']) & set(b['cells'])
    assert s and all(a['cells'][c] == b['cells'][c] for c in s)
    p = np.random.default_rng(0).permutation(len(t)); _, c = _filled(t.iloc[p].reset_index(drop=True))      # nor to the order of the rows
    assert set(c['cells']) == set(a['cells']) and all(np.allclose(c['cells'][x], a['cells'][x], atol=1e-9) for x in a['cells'])


@pytest.mark.parametrize('ra,dec', [(0.01, 1.0), (359.99, -45.0), (180., 72.3), (R0, D0)])
def test_cells_cover_every_star_of_the_disc(ra, dec):
    r = np.random.default_rng(3); q = np.sqrt(r.uniform(0, 1, 3000)) * .05; p = r.uniform(0, 2 * np.pi, 3000)
    d = dec + q * np.sin(p); a = (ra + q * np.cos(p) / np.cos(np.radians(dec))) % 360
    assert set(zip(*map(np.ndarray.tolist, LF.cell_of(a, d)))) <= set(LF.cells_of_discs([(ra, dec, .05)]))


def test_switch_and_its_record():
    from bp3m import run_provenance as PV
    assert LF.mode({}) == 'off' and LF.mode({LF.ENV: 'on'}) == 'on'
    with pytest.raises(ValueError):
        LF.mode({LF.ENV: '1'})
    assert PV.OTHER_EFFECTIVE[LF.ENV]({}) == 'off' and PV.OTHER_LEGACY[LF.ENV] == 'off' and LF.ENV in PV.MATCHING_ONLY


def test_no_place_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match='no place on the sky'):
        LF.add_cells({'pmra': 0., 'pmdec': 0.}, _table(), [tmp_path / 'absent_flc.fits'])


# ---- audit review 354 item 2: a field never holds both kinds of match in silence -------------------------------------
FILL = {'pmra': 0., 'pmdec': 0., 'pm_sig': 1.}


def _at(monkeypatch, disc=(R0, D0, .05)):
    import bp3m.gaia_store as GS
    monkeypatch.setattr(GS, 'image_disc', lambda p, m: disc)
    return dict(FILL, cells={LF.cells_of_discs([(R0, D0, .01)])[0]: (5., -2., .3)})


def test_an_old_match_with_a_proven_cell_is_not_done(monkeypatch):
    f = _at(monkeypatch)
    for st in ({'status': 'success'}, {'status': 'failed'}, {'status': 'success', 'bp3m_effective_other': {LF.ENV: 'on'}}):      # the last writer's switches prove nothing
        assert LF.redo_reason(st, 'x', f)[0] == 'redo'
    assert LF.redo_reason({'status': 'success', 'match_motion': 'local'}, 'x', f)[0] == 'keep'
    assert LF.redo_reason({'status': 'success'}, 'x', FILL)[0] == 'keep' and LF.redo_reason({'status': 'skipped'}, 'x', f)[0] == 'keep'
    assert LF.redo_reason({'status': 'failed'}, 'x', f, marked=True)[0] == 'keep'
    for st in ({'status': 'success', 'origin': {'how': 'drift_search'}}, {'status': 'success', 'seed_retry': {'result': 'ok'}}):
        assert LF.redo_reason(st, 'x', f)[0] == 'special'
    f = _at(monkeypatch, (R0, D0 + 5, .05)); assert LF.redo_reason({'status': 'success'}, 'x', f)[0] == 'keep'       # far from the proven cell


def test_the_record_belongs_to_the_match_not_to_the_last_writer(monkeypatch, tmp_path):
    from bp3m.pipeline import xmatch_groups as xg
    import json
    monkeypatch.setenv(LF.ENV, 'on'); assert LF.record() == {'match_motion': 'local'}
    p = tmp_path / 'xmatch_status_k.json'; xg._write_status(tmp_path, {'status': 'success', 'n_matched': 9}, path=p)     # a note added to an old match
    s = json.loads(p.read_text()); assert s['bp3m_effective_other'][LF.ENV] == 'on' and 'match_motion' not in s
    monkeypatch.delenv(LF.ENV); assert LF.record() == {}


def test_group_with_a_failed_member_is_looked_at_again(monkeypatch, tmp_path):
    """Two members, one found, one failed before: their match files do not change, only the motion does."""
    from bp3m.pipeline import xmatch_groups as xg
    fs = [{'root': str(tmp_path / n), 'flc': 'x', 'catalog': 'x'} for n in ('iabc01a1q', 'iabc01a2q')]; key = {'a': 1}
    st = {'iabc01a1q': {'status': 'success', 'n_matched': 50}, 'iabc01a2q': {'status': 'failed', 'n_matched': 0}}
    monkeypatch.setattr(xg, '_status', lambda r: st[r.name]); monkeypatch.setattr(xg, 'light_groups', lambda f, c: [fs])
    sig = xg.light_signature(fs, key)
    for s in st.values():
        s['group_pass'] = {'sig': sig}
    class Reached(Exception):
        pass
    def stop(f):
        raise Reached
    monkeypatch.setattr(xg, 'field_zp_reference', stop)
    old = dict(FILL); new = dict(FILL, cells={(1, 2): (5., -2., .3)})
    assert LF.group_key(key, old) is key and LF.group_key(key, None) is key
    assert xg.run_group_pass(fs, None, {}, lambda m: {}, LF.group_key(key, old), log=lambda *a: None) == 0
    with pytest.raises(Reached):
        xg.run_group_pass(fs, None, {}, lambda m: {}, LF.group_key(key, new), log=lambda *a: None)


def test_the_discs_go_from_the_matcher_to_the_status_record(monkeypatch, tmp_path):
    """Audit review 363 item 2: the note the matcher leaves in the scratch folder is in the record; without a note, or with the switch off, it is not."""
    from gaia_cross_match import match_rules as MR
    LF.leave_note(tmp_path, '4.5 arcmin: 3, 1.5 arcmin: 1')
    monkeypatch.delenv(LF.ENV, raising=False); assert MR.record({'min_matches': 3}, tmp_path) == {}
    monkeypatch.setenv(LF.ENV, 'on'); want = {'match_motion': 'local', 'match_motion_discs': '4.5 arcmin: 3, 1.5 arcmin: 1'}
    assert MR.record({'min_matches': 3}, tmp_path) == want == MR.record({'jwst_xmatch_version': 1}, tmp_path)
    LF.clear_note(tmp_path); LF.clear_note(tmp_path); assert MR.record({'min_matches': 3}, tmp_path) == {'match_motion': 'local'} == MR.record({'min_matches': 3})
    import inspect, re
    from bp3m.pipeline import cross_match as PC
    s = inspect.getsource(PC); calls = re.findall(r"_write_xmatch_status\(root_final, '(\w+)', params_meta,( work=work)?", s)
    assert len(calls) >= 7 and all(w or st == 'error' for st, w in calls)                      # every verdict of the worker hands its scratch folder over
