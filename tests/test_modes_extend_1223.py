"""12-23 (audit, fourth review of the author response, condition 2): bp3m.gaia_modes_extend.extend_field_modes against a FULL build.

A small synthetic field: the mode file of all sources (full), the mode file without some of them (part), and part extended with the
missing ones.  The added sources' covariances from the extended file must agree with the exact field covariance of the d4k package and
with the full build; the original rows must be byte-identical; a source's rows must not depend on what else is added (to rounding); an existing
file is never replaced.  Uses the real d4k package (no numerical stub)."""
import json, os
import numpy as np, pandas as pd, pytest
from pathlib import Path

PKG = Path(os.environ.get('BP3M_TEST_D4K_PACKAGE', '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional'))
pytestmark = pytest.mark.skipif(not (PKG / 'manifest.json').is_file(), reason='d4k package not available')
C_RA, C_DEC, N, N_OUT = 150.0, -30.0, 260, 40


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    from bp3m import gaia_d4k as D, gaia_modes_extend as E
    mp = pytest.MonkeyPatch(); mp.setenv(D.ENV_PACKAGE, str(PKG)); mp.setattr(D, 'check_copy', lambda p, pkg=None: {})   # synthetic copies carry no sidecar
    try:
        tmp = tmp_path_factory.mktemp('ext'); rng = np.random.default_rng(11)
        ra = C_RA + rng.uniform(-0.06, 0.06, N) / np.cos(np.radians(C_DEC)); dec = C_DEC + rng.uniform(-0.06, 0.06, N)
        T = pd.DataFrame({'source_id': (np.arange(N, dtype=np.int64) + 1) * 128, 'ra': ra, 'dec': dec, 'gmag': rng.uniform(14.0, 20.5, N), 'd4k_status': D.STATUS_D4K})
        r = np.hypot((ra - C_RA) * np.cos(np.radians(C_DEC)), dec - C_DEC)
        out_ids = T.source_id.to_numpy()[np.argsort(r)[::-1][:N_OUT:2]].tolist() + T.source_id.to_numpy()[np.argsort(r)[:N_OUT // 2]].tolist()   # edge and centre
        c_all = tmp / 'all.csv'; T.to_csv(c_all, index=False); c_part = tmp / 'part.csv'; T[~T.source_id.isin(out_ids)].to_csv(c_part, index=False)
        full = D.build_field_modes([str(c_all)], (C_RA, C_DEC), tmp / 'full.npz', verbose=False)
        part = D.build_field_modes([str(c_part)], (C_RA, C_DEC), tmp / 'part.npz', verbose=False)
        ext = tmp / 'part_ext1.npz'; rec = E.extend_field_modes(part, [str(c_all)], out_ids, ext)
        half = tmp / 'part_half.npz'; E.extend_field_modes(part, [str(c_all)], out_ids[::2], half)
        yield dict(D=D, E=E, T=T.set_index('source_id'), out=np.asarray(out_ids, np.int64), full=full, part=part, ext=ext, half=half, rec=rec, c_all=str(c_all), tmp=tmp)
    finally:
        mp.undo()


def _cov(npz, ids):
    """(m,3,m,3) covariance the file gives the sources `ids` (W W^T, own block = W W^T + R)."""
    z = np.load(npz); pos = {int(s): i for i, s in enumerate(z['source_id'])}; i = np.array([pos[int(s)] for s in ids])
    W, R = z['W'][i], z['R'][i]; K = np.einsum('ick,jdk->icjd', W, W); a = np.arange(len(i)); K[a, :, a, :] += R
    return K


def test_original_rows_byte_identical_and_all_added(built):
    p, e = np.load(built['part']), np.load(built['ext']); n = len(p['source_id'])
    assert built['rec']['n_added'] == len(built['out']) == len(e['source_id']) - n
    for k in ('source_id', 'W', 'R', 'M'):
        assert e[k][:n].tobytes() == p[k].tobytes(), k
    assert sorted(e['source_id'][n:].tolist()) == sorted(built['out'].tolist())
    for k in ('centre', 'spacing_deg', 'n_inducing', 'K', 'sha256_calibration'):
        assert e[k].tobytes() == p[k].tobytes(), k


def test_added_sources_match_the_exact_covariance_and_the_full_build(built):
    D, T = built['D'], built['T']; pkg = D.load(); ids = np.r_[built['out'], np.load(built['part'])['source_id'][:60]]; m = len(built['out'])
    Kex = pkg.V.field_cov(pkg.m, T.loc[ids, 'ra'].to_numpy(), T.loc[ids, 'dec'].to_numpy(), T.loc[ids, 'gmag'].to_numpy(), C_RA, C_DEC)
    Ke, Kf = _cov(built['ext'], ids), _cov(built['full'], ids); s = np.abs(Kex).max()
    e_ext, e_full, e_pair = (float(np.abs(a[:m] - b[:m]).max() / s) for a, b in ((Ke, Kex), (Kf, Kex), (Ke, Kf)))
    print(f'added sources: extended vs exact {e_ext:.2e} | full build vs exact {e_full:.2e} | extended vs full build {e_pair:.2e}')
    assert e_ext <= built['E'].EXTEND_TOL                      # the module's own limit (user 12-22: < 1 %), recomputed here independently
    assert e_full <= D.MODE_TOL * 1.0001                       # the full build's own limit, on these sources
    assert e_pair <= built['E'].EXTEND_TOL + D.MODE_TOL
    a = np.arange(m); own = np.abs(Ke[a, :, a, :] - Kex[a, :, a, :]).max() / s
    assert own < 1e-9                                           # R restores a source's own 3x3 block exactly


def test_rows_of_a_source_do_not_depend_on_what_else_is_added(built):
    e, h = np.load(built['ext']), np.load(built['half']); pe = {int(s): i for i, s in enumerate(e['source_id'])}
    n = len(np.load(built['part'])['source_id']); hid = h['source_id'][n:]; i = np.array([pe[int(s)] for s in hid])
    assert len(hid) == len(built['out'][::2])
    # 12-23: NOT byte-identical in general.  The rows are computed in chunks, and the BLAS result of a row depends in its last bit on
    # which other rows share its chunk and on the thread count (job 1360: one byte differed with 4 threads; equal with 2).  So a
    # source added by two different extensions agrees to rounding, and only the ORIGINAL rows are byte-identical.
    for k in ('W', 'R'):
        assert np.abs(e[k][i] - h[k][n:]).max() <= 1e-12 * np.abs(e[k]).max(), k


def test_existing_file_is_never_replaced_and_sidecar_matches(built):
    D, E = built['D'], built['E']; b = Path(built['ext']).read_bytes()
    with pytest.raises(D.D4KError):
        E.extend_field_modes(built['part'], [built['c_all']], built['out'], built['ext'])
    assert Path(built['ext']).read_bytes() == b and not list(built['tmp'].glob('*.tmp*'))
    meta = json.loads(Path(str(built['ext']) + '.json').read_text())
    assert meta['sha256'] == D._sha(built['ext']) and meta['extension']['n_added'] == len(built['out'])


def test_publish_refuses_a_name_that_appeared_meanwhile(built, monkeypatch):
    """Another process writes the same name between the first check and the publish: this one must fail and leave that file alone."""
    D, E = built['D'], built['E']; monkeypatch.setenv(D.ENV_PACKAGE, str(PKG)); monkeypatch.setattr(D, 'check_copy', lambda p, pkg=None: {})
    out = built['tmp'] / 'part_race.npz'; real = np.savez

    def savez_then_rival(f, **kw):
        real(f, **kw); out.write_bytes(b'rival'); Path(str(out) + '.json').write_text('{}')
    monkeypatch.setattr(E.np, 'savez', savez_then_rival)
    with pytest.raises(D.D4KError):
        E.extend_field_modes(built['part'], [built['c_all']], built['out'], out)
    assert out.read_bytes() == b'rival' and not list(built['tmp'].glob('*.tmp*'))
