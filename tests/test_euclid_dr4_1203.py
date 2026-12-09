"""12-03: the Gaia + Euclid path on Gaia DR4 (bp3m/pipeline/euclid_store.py, telescopes.py, gaia_only.py, ground_join.py;
bp3m/gaia_release.py helpers).

Covers: every propagation uses the table's own ref_epoch (DR4 2017.5, never a hard-coded 2016.0); the Euclid Gaia list maps to the
release's corrected copies (DR4: Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv) and refuses tables of the other release; the DR4
calibrator rule (6p & ruwe <= 1.4, no v3_domain); a DR4 run refuses DR3-built stores and uses a PROVISIONAL Euclid calibration only
with the explicit, recorded opt-in; DR3 behaviour unchanged.

pytest style; pytest is not installed in bp3m-test, so `python tests/test_euclid_dr4_1203.py` runs every test with a minimal
monkeypatch / tmp_path shim (see the bottom of the file)."""
import json
import os

import numpy as np
import pandas as pd

try:
    import pytest
    raises = pytest.raises
except ImportError:                        # plain-python runner (bottom of the file)
    pytest = None

    class raises:                          # noqa: N801  minimal pytest.raises
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f'{self.exc.__name__} not raised')
            return issubclass(et, self.exc)


def _rel(monkeypatch, name):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', name)
    for k in ('BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES', 'BP3M_EUCLID_PROVISIONAL_CAL', 'BP3M_EUCLID_GAIA_LIST', 'BP3M_GAIA_PACKAGE'):
        monkeypatch.delenv(k, raising=False)
    if name == 'dr4':                           # 12-09: the DR4 default is d4k (tests/test_gaia_d4k_1209.py); these tests cover the
        from bp3m.gaia_model import DR4_INTERIM  # interim tpb / x1.165 path, now reachable only by its explicit spec
        monkeypatch.setenv('BP3M_GAIA_MODEL', DR4_INTERIM)


def _dr4_table(d, stem='F_ra10.0000_dec+20.0000_w1.0000_h1.0000', n6=6, n2=2, ruwe=None, extra=None):
    """A DR4 raw table (stamped column + query sidecar) in d = <field>/Gaia_dr4."""
    d.mkdir(parents=True, exist_ok=True)
    n = n6 + n2
    six = np.r_[np.ones(n6, bool), np.zeros(n2, bool)]
    df = pd.DataFrame(dict(
        source_id=(np.arange(n, dtype=np.int64) + 1) << 7, ref_epoch=2017.5,
        ra=10.0 + 0.01 * np.arange(n), dec=20.0 + 0.01 * np.arange(n), ra_error=0.1, dec_error=0.1,
        parallax=np.where(six, 0.5, np.nan), parallax_error=np.where(six, 0.1, np.nan),
        pmra=np.where(six, 3.0, np.nan), pmdec=np.where(six, -2.0, np.nan),
        pmra_error=np.where(six, 0.05, np.nan), pmdec_error=np.where(six, 0.05, np.nan),
        astrometric_params=np.where(six, 95, 3), astrometric_params_solved=np.where(six, 95, 3),
        tentative_parallax_bias=np.where(six, 0.02, np.nan), ruwe=1.0 if ruwe is None else ruwe,
        gmag=19.0, pseudocolour=np.where(six, 1.5, np.nan), gaia_release='dr4'))
    for k, v in (extra or {}).items():
        df[k] = v
    p = d / f'{stem}_G0.0_gaia.csv'
    df.to_csv(p, index=False)
    from bp3m import gaia_release as GR
    p.with_suffix('.query.json').write_text(json.dumps(GR.stamp({'ra': 10.0, 'dec': 20.0, 'search_width': 1.0,
                                                                 'search_height': 1.0}, 'dr4')))
    return p, df


# ── epochs ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ref_epochs_from_table(monkeypatch):
    from bp3m import gaia_release as GR
    _rel(monkeypatch, 'dr4')
    assert np.all(GR.ref_epochs(pd.DataFrame({'ref_epoch': [2017.5, 2016.0]})) == [2017.5, 2016.0])
    assert np.all(GR.ref_epochs(pd.DataFrame({'Gaia_time': [2017.5]})) == [2017.5])
    # no column: the table's release (stamp column), else the run's release -- never 2016.0 on DR4
    assert np.all(GR.ref_epochs(pd.DataFrame({'ra': [1.0, 2.0]})) == 2017.5)
    assert np.all(GR.ref_epochs(pd.DataFrame({'ra': [1.0], 'gaia_release': ['dr3']})) == 2016.0)
    with raises(ValueError):
        GR.ref_epochs(pd.DataFrame({'ref_epoch': [2017.5, np.nan]}))
    assert GR.astrometric_codes('dr4') == (95,) and GR.astrometric_codes('dr3') == (31, 95)


def test_euclid_propagate_uses_dr4_epoch(monkeypatch):
    """euclid_store._propagate: a DR4 row at 2017.5 propagated to t moves by pm * (t - 2017.5) (the old code fell back to
    2016.0 for tables without the column, and the store chain hard-coded 2016.0 = a 1.5 yr x PM error)."""
    from bp3m.pipeline import euclid_store as ES
    from astropy.time import Time
    _rel(monkeypatch, 'dr4')
    G = pd.DataFrame(dict(ra=[30.0], dec=[-40.0], pmra=[10.0], pmdec=[-5.0], parallax=[0.0], ra_error=[0.1], pmra_error=[0.1],
                          parallax_error=[0.1], ref_epoch=[2017.5], gaia_release=['dr4']))
    mjd = 60500.0
    t = Time(mjd, format='mjd', scale='utc').tcb.jyear
    gra, gde, _ = ES._propagate(G, mjd, (0.0, 0.0, 0.0))
    assert abs((gde[0] - (-40.0)) * 3.6e6 - (-5.0) * (t - 2017.5)) < 1e-6
    assert abs((gra[0] - 30.0) * 3.6e6 * np.cos(np.radians(-40.0)) - 10.0 * (t - 2017.5)) < 1e-6
    # the same table WITHOUT the column (stamped DR4): identical (release epoch), not 2016.0
    gra2, gde2, _ = ES._propagate(G.drop(columns=['ref_epoch']), mjd, (0.0, 0.0, 0.0))
    assert gra2[0] == gra[0] and gde2[0] == gde[0]


# ── Gaia list -> release copies ──────────────────────────────────────────────────────────────────────────────────────────────
def test_model_copy_path_release_aware(monkeypatch, tmp_path):
    from bp3m import gaia_release as GR
    _rel(monkeypatch, 'dr4')
    raw = tmp_path / 'F' / 'Gaia_dr4' / 'F_box_G0.0_gaia.csv'
    assert GR.model_copy_path(raw, 'tpb') == tmp_path / 'F' / 'Gaia_dr4' / 'corrected' / 'F_box_G0.0_gaiacorr_tpb.csv'
    with raises(SystemExit):                    # a DR3-folder table on a DR4 run
        GR.model_copy_path(tmp_path / 'F' / 'Gaia' / 'F_box_G0.0_gaia.csv', 'tpb')
    with raises(SystemExit):                    # a DR3 model tag on a DR4 run
        GR.model_copy_path(raw, 'v3j2cand_1.1.0_kposf5edb8fa')
    _rel(monkeypatch, 'dr3')                    # DR3 mapping unchanged
    r3 = tmp_path / 'F' / 'Gaia' / 'F_box_G0.0_gaia.csv'
    assert GR.model_copy_path(r3, 'v3x') == tmp_path / 'F' / 'Gaia' / 'corrected_bp3m' / 'F_box_G0.0_gaia_gaiacorr_v3x.csv'
    with raises(SystemExit):
        GR.model_copy_path(r3, 'tpb')


def test_field_gaia_dr4_rule_and_copies(monkeypatch, tmp_path):
    """_field_gaia on DR4: the list's raw Gaia_dr4 tables -> tpb copies (built), q0 calibrators only (12-03; no RUWE); a v3_domain column
    (DR3 kernel) is refused; a list entry in Gaia/ is refused."""
    from bp3m.pipeline import euclid_store as ES
    _rel(monkeypatch, 'dr4')
    fd = tmp_path / 'F'
    ruwe = np.r_[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]
    p, df = _dr4_table(fd / 'Gaia_dr4', ruwe=ruwe)
    from tests.dr4_q0_testutil import q0_ready
    q0_ready(p)                                           # 12-03: DR4 reads need the q0 inputs + sidecar
    (fd / 'Gaia_dr4' / 'F_gaia_files.json').write_text(json.dumps([f'F/Gaia_dr4/{p.name}']))
    G = ES._field_gaia(fd, 'tpb')
    # 12-03 q0: calibrators = q0 clean full solutions; RUWE is not a cut (the ruwe = 2.0 row stays)
    assert len(G) == 6 and set(G.astrometric_params_solved) == {95} and (G.ruwe > 1.4).sum() == 1
    assert (fd / 'Gaia_dr4' / 'corrected' / p.name.replace('_gaia.csv', '_gaiacorr_tpb.csv')).exists()
    assert np.allclose(G.parallax, 0.5 - 0.02)            # tpb applied, nothing else
    assert np.all(G.ref_epoch == 2017.5)
    gl = tmp_path / 'list3.json'; gl.write_text(json.dumps(['F/Gaia/F_box_G0.0_gaia.csv']))
    with raises(SystemExit):
        ES._field_gaia(fd, 'tpb', gl)
    fd2 = tmp_path / 'F2'
    p2, _ = _dr4_table(fd2 / 'Gaia_dr4', stem='F2_ra10.0000_dec+20.0000_w1.0000_h1.0000', extra={'v3_domain': True})
    q0_ready(p2)
    (fd2 / 'Gaia_dr4' / 'F2_gaia_files.json').write_text(json.dumps([f'F2/Gaia_dr4/{p2.name}']))
    with raises(SystemExit):
        ES._field_gaia(fd2, 'tpb')


def test_telescope_gaia_tables_dr4_list(monkeypatch, tmp_path):
    """telescopes.gaia_tables: the Euclid focal-plane list maps to the DR4 tpb copies (was: corrected_bp3m/<name>_gaiacorr_tpb.csv,
    which never exists on DR4); a list entry in the DR3 folder is a hard error."""
    from bp3m.pipeline import telescopes as T
    from bp3m.gaia_zp import build_copy_tpb
    _rel(monkeypatch, 'dr4')
    fd = tmp_path / 'F'
    p1, _ = _dr4_table(fd / 'Gaia_dr4')
    p2, _ = _dr4_table(fd / 'Gaia_dr4', stem='F_ra11.0000_dec+20.0000_w2.0000_h2.0000')
    c1 = build_copy_tpb(p1)
    lst = fd / 'Gaia_dr4' / 'F_gaia_files_euclid3rh.json'
    lst.write_text(json.dumps([f'F/Gaia_dr4/{p1.name}', f'F/Gaia_dr4/{p2.name}']))
    monkeypatch.setenv('BP3M_EUCLID_GAIA_LIST', str(lst))
    files = T.gaia_tables(tmp_path, 'F', [c1])
    assert [f.name for f in files] == [c1.name, p2.name.replace('_gaia.csv', '_gaiacorr_tpb.csv')]
    lst.write_text(json.dumps(['F/Gaia/F_box_G0.0_gaia.csv']))
    with raises(SystemExit):
        T.gaia_tables(tmp_path, 'F', [c1])


# ── stores: release + provisional opt-in ─────────────────────────────────────────────────────────────────────────────────────
def _store(root, cal):
    root.mkdir(parents=True)
    (root / 't13.json').write_text(json.dumps({'version': 'v9', 'floor_env': 'BP3M_EUCLID_FLOOR_MAS=0'}))
    (root / 'calibration_v9.json').write_text(json.dumps(cal))
    return root


def test_dr4_store_provenance_and_provisional_optin(monkeypatch, tmp_path):
    from bp3m.pipeline import euclid_store as ES
    from bp3m import gaia_release as GR
    from bp3m.gaia_model import current as gm_cur
    _rel(monkeypatch, 'dr4')
    monkeypatch.setenv('BP3M_GAIA_FILES', str(tmp_path / 'F' / 'Gaia_dr4' / 'corrected' / 'F_box_G0.0_gaiacorr_tpb.csv'))
    assert ES.run_gaia_tag() == 'tpb'
    spec = gm_cur().spec
    base = dict(nep_only=True, gaia_model='dr4interim', gaia_model_store='tpb', gaia_release='dr4', gaia_model_spec=spec, fp_registration={'kind': 'pixel'})
    # a DR3-built store (no gaia_release) on a DR4 run: refused
    r3 = _store(tmp_path / 's3', dict(nep_only=True, gaia_model='v3j2cand_1.1.0_kposf5edb8fa'))
    with raises(SystemExit):
        ES.check_store_provenance(r3)
    # DR4 store, calibration not provisional, trained with the run's model: accepted
    ok = ES.check_store_provenance(_store(tmp_path / 's4', base))
    assert ok['gaia_release'] == 'dr4' and ok['gaia_model_store'] == 'tpb'
    # trained with another Gaia model and NOT declared provisional: refused
    with raises(SystemExit):
        ES.check_store_provenance(_store(tmp_path / 's5', {**base, 'gaia_model_spec': 'cov=as_given;floor=none;zp=l21'}))
    # provisional: refused without the opt-in, refused with another id, accepted (and recorded) with its id
    prov = {**base, 'provisional': {'id': 'dr4nep_t14ps8_1203', 'reason': 'interim DR4 Gaia model'}}
    r6 = _store(tmp_path / 's6', prov)
    with raises(SystemExit):
        ES.check_store_provenance(r6)
    monkeypatch.setenv(ES.PROVISIONAL_ENV, 'other')
    with raises(SystemExit):
        ES.check_store_provenance(r6)
    monkeypatch.setenv(ES.PROVISIONAL_ENV, 'dr4nep_t14ps8_1203')
    d = ES.check_store_provenance(r6)
    assert d['provisional']['id'] == 'dr4nep_t14ps8_1203'
    rec = GR.run_config_record()
    assert 'dr4nep_t14ps8_1203' in rec['gaia_provisional_euclid'] and rec['gaia_provisional'][-1] == rec['gaia_provisional_euclid']
    from bp3m.run_provenance import ALIGN_ENV
    assert ES.PROVISIONAL_ENV in ALIGN_ENV          # result-affecting: downstream stages must run with the same opt-in


def test_dr3_store_provenance_unchanged(monkeypatch, tmp_path):
    from bp3m.pipeline import euclid_store as ES
    _rel(monkeypatch, 'dr3')
    tag = 'v3j2cand_1.1.0_kposf5edb8fa'
    monkeypatch.setenv('BP3M_GAIA_FILES', str(tmp_path / 'F' / 'Gaia' / 'corrected_bp3m' / f'F_box_G0.0_gaia_gaiacorr_{tag}.csv'))
    d = ES.check_store_provenance(_store(tmp_path / 's', dict(nep_only=True, gaia_model=tag, fp_registration={'kind': 'pixel'})))
    assert d['gaia_model'] == tag and 'gaia_release' not in d and 'provisional' not in d
    monkeypatch.delenv(ES.LEGACY_FP_ENV, raising=False)
    with raises(SystemExit):                       # 12-07: legacy header-referenced fp refused on DR3 runs too
        ES.check_store_provenance(_store(tmp_path / 's0', dict(nep_only=True, gaia_model=tag)))
    with raises(SystemExit):                       # a DR4-built store on a DR3 run
        ES.check_store_provenance(_store(tmp_path / 's2', dict(nep_only=True, gaia_model=tag, gaia_release='dr4')))


def test_prep_release_must_match(monkeypatch, tmp_path):
    from bp3m.pipeline import euclid_store as ES
    _rel(monkeypatch, 'dr4')
    monkeypatch.setenv('BP3M_GAIA_FILES', str(tmp_path / 'F' / 'Gaia_dr4' / 'corrected' / 'F_box_G0.0_gaiacorr_tpb.csv'))
    r = tmp_path / 'prep'; r.mkdir()
    (r / 'prep.json').write_text(json.dumps({'gaia_model': 'tpb', 'gaia_release': 'dr3'}))
    with raises(SystemExit):
        ES.resolve_euclid_gaia_model(None, r)
    (r / 'prep.json').write_text(json.dumps({'gaia_model': 'tpb', 'gaia_release': 'dr4'}))
    assert ES.resolve_euclid_gaia_model(None, r) == 'tpb'
    (r / 'prep.json').write_text(json.dumps({'gaia_model': 'tpb'}))           # a dr4-1202 prep (tpb tables, unstamped): DR4
    assert ES.resolve_euclid_gaia_model(None, r) == 'tpb'
    _rel(monkeypatch, 'dr3')                                                  # ... and never adopted by a DR3 run
    monkeypatch.setenv('BP3M_GAIA_FILES', str(tmp_path / 'F' / 'Gaia' / 'corrected_bp3m' / 'F_box_G0.0_gaia_gaiacorr_v3x.csv'))
    with raises(SystemExit):
        ES.resolve_euclid_gaia_model(None, r)


# ── plain-python runner (pytest is not installed in bp3m-test) ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import inspect
    import shutil
    import sys
    import tempfile
    import traceback
    from pathlib import Path

    class _MP:
        def __init__(self):
            self._env = {}

        def setenv(self, k, v):
            self._env.setdefault(k, os.environ.get(k)); os.environ[k] = str(v)

        def delenv(self, k, raising=True):
            self._env.setdefault(k, os.environ.get(k)); os.environ.pop(k, None)

        def undo(self):
            for k, v in self._env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    bad = 0
    for n, f in tests:
        mp, td = _MP(), Path(tempfile.mkdtemp(prefix='bp3m_test_'))
        kw = {k: v for k, v in (('monkeypatch', mp), ('tmp_path', td)) if k in inspect.signature(f).parameters}
        try:
            f(**kw); print(f'PASS {n}')
        except Exception:                          # noqa: BLE001
            bad += 1; print(f'FAIL {n}'); traceback.print_exc()
        finally:
            mp.undo(); shutil.rmtree(td, ignore_errors=True)
    print(f'{len(tests) - bad}/{len(tests)} passed')
    sys.exit(1 if bad else 0)
