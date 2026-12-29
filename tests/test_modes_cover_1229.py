"""12-29 (audit review 447 item 4): ensure_field_modes takes a stored d4k mode file that covers the run instead of building a new one for
fewer images.  Every case goes through ensure_field_modes itself; only the build and the header read of the footprints are replaced."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(os.environ.get('BP3M_TEST_D4K_PACKAGE', '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional'))
pytestmark = pytest.mark.skipif(not (PKG / 'manifest.json').is_file(), reason='d4k package not available')
CEN = (10.0, 0.0)


def _box(k):                                                   # image k: a 0.02 deg box, 0.05 deg from the next
    x = 10.0 + 0.05 * k
    return np.array([[x - .01, -.01], [x + .01, -.01], [x + .01, .01], [x - .01, .01]])


class Field:
    def __init__(self, tmp, D, monkeypatch):
        self.D, self.d, self.built = D, tmp, []
        rng = np.random.default_rng(3); n = 600
        self.T = pd.DataFrame({'source_id': (np.arange(n, dtype=np.int64) + 1) * 128, 'ra': rng.uniform(9.95, 10.3, n), 'dec': rng.uniform(-.015, .015, n),
                               'gmag': 18.0, 'd4k_status': np.where(np.arange(n) % 9 == 0, '2p', 'd4k')})
        self.csv = tmp / 'F_exclude.csv'; self.T.to_csv(self.csv, index=False)
        from bp3m import gaia_modes as M
        monkeypatch.setattr(M, 'image_footprints', self._foot); monkeypatch.setattr(D, 'build_field_modes', self._build)

    def _foot(self, files, cache_path=None):
        p = Path(cache_path); c = json.loads(p.read_text()) if p.exists() else {}
        for f in files:
            c.setdefault(f, {'tag': [1, 1], 'polys': [_box(int(f[1:])).tolist()]})
        p.write_text(json.dumps(c)); return [np.asarray(q, float) for f in files for q in c[f]['polys']]

    def _build(self, copies, centre, out, verbose=True, footprints=None, pad_arcsec=None):
        self.built.append(Path(out).name); self.write(Path(out), centre, footprints, pad_arcsec); return Path(out)

    def write(self, out, centre, polys, pad, drop=0, listed=True):
        from bp3m.gaia_modes import in_footprints
        D, t = self.D, self.T[self.T.d4k_status == 'd4k']; i = t.source_id.to_numpy()[in_footprints(t.ra.to_numpy(), t.dec.to_numpy(), polys, pad)]
        i = i[drop:]; np.savez(out, source_id=i, W=np.zeros((len(i), 3, 2)))
        m = dict(d4k_package={'manifest_sha256': D.load().manifest_sha256}, copies_md5=[D._md5(self.csv)], centre=list(map(float, centre)), tol=D.MODE_TOL,
                 modes_version=D.MODES_VERSION, footprint_key=D._fp_key(polys), footprint_pad_arcsec=pad, n_footprints=len(polys), n_sources=len(i),
                 sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        if listed:
            m['footprints'] = [np.asarray(q).tolist() for q in polys]
        Path(str(out) + '.json').write_text(json.dumps(m))

    def run(self, images, centre=CEN, **k):
        self.built.clear(); return self.D.ensure_field_modes([self.csv], centre, image_files=[f'i{k_}' for k_ in images], half_diag_deg=1.0, **k)

    def edit(self, f, **k):
        j = Path(str(f) + '.json'); m = json.loads(j.read_text()); [m.pop(q) if v is None else m.__setitem__(q, v) for q, v in k.items()]; j.write_text(json.dumps(m))


@pytest.fixture
def F(tmp_path, monkeypatch):
    from bp3m import gaia_d4k as D
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4'); monkeypatch.setenv(D.ENV_PACKAGE, str(PKG)); monkeypatch.delenv('BP3M_MODES_EXT', raising=False)
    monkeypatch.delenv('BP3M_GAIA_MODEL', raising=False)
    return Field(tmp_path, D, monkeypatch)


def test_fewer_images_take_the_stored_file_and_say_so(F, capsys):
    a = F.run(range(5)); assert F.built == [a.name]
    b = F.run([0, 1, 3]); assert b == a and F.built == []
    t = capsys.readouterr().out; assert a.name in t and 'taken, not built again' in t and 'all 3 of this run' in t
    assert F.run(range(5)) == a and F.built == []


def test_more_images_still_build(F):
    a = F.run(range(3)); b = F.run(range(4)); assert b != a and F.built == [b.name]


def test_old_file_without_footprint_list(F):
    """The json of a file from before 12-29 holds the hash only: taken when the image cache beside it gives that hash, else built."""
    a = F.run(range(5)); F.edit(a, footprints=None); assert F.run([0, 1]) == a and F.built == []
    c = F.d / 'd4k_image_footprints.json'; q = json.loads(c.read_text()); q['i4']['polys'][0][0][0] += 1e-5; c.write_text(json.dumps(q))
    assert F.run([0, 1]) != a and len(F.built) == 1


@pytest.mark.parametrize('what', ['centre', 'table', 'pad', 'tol', 'version', 'package'])
def test_another_definition_builds(F, what):
    a = F.run(range(5)); k = {}
    if what == 'centre': k['centre'] = (10.001, 0.0)
    if what == 'pad': k['pad_arcsec'] = 21.0
    if what == 'table': F.T.loc[1, 'gmag'] = 17.0; F.T.to_csv(F.csv, index=False)
    if what == 'tol': F.edit(a, tol=2e-3)
    if what == 'version': F.edit(a, modes_version=0)
    if what == 'package': F.edit(a, d4k_package={'manifest_sha256': 'x'})
    assert F.run([0, 1], **k) != a and len(F.built) == 1


def test_a_source_that_is_not_in_the_file(F, capsys):
    a = F.run(range(5)); F.write(a, CEN, [_box(k) for k in range(5)], 20.0, drop=1)
    miss = sorted(set(F.T.source_id[F.T.d4k_status == 'd4k']) - set(np.load(a)['source_id'].tolist()))
    r = [k for k in range(5) if F.T.source_id[(abs(F.T.ra - 10 - .05 * k) < .01) & (abs(F.T.dec) < .01)].isin(miss).any()]
    assert len(r) == 1
    assert F.run([r[0]]) != a and len(F.built) == 1 and '1 source(s) of this run are not in it' in capsys.readouterr().out


@pytest.mark.parametrize('how', ['cut', 'no json', 'broken json', 'changed'])
def test_a_damaged_file_is_not_taken(F, how):
    a = F.run(range(5)); j = Path(str(a) + '.json')
    if how == 'cut': a.write_bytes(a.read_bytes()[:200])
    if how == 'changed': b = bytearray(a.read_bytes()); b[-30] ^= 1; a.write_bytes(bytes(b))
    if how == 'no json': j.unlink()
    if how == 'broken json': j.write_text(j.read_text()[:50])
    assert F.run([0, 1]) != a and len(F.built) == 1


def test_the_pick_does_not_depend_on_the_folder(F, monkeypatch):
    """Exact name first; then the fewest sources; a tie by name."""
    D = F.D; big = F.run(range(6)); v = D.load().version
    mid = F.d / f'd4kmodes_{v}_fpzz_1.npz'; F.write(mid, CEN, [_box(k) for k in range(3)], 20.0); twin = F.d / f'd4kmodes_{v}_fpzz_0.npz'; F.write(twin, CEN, [_box(k) for k in range(3)], 20.0)
    real = Path.glob
    for flip in (False, True):
        monkeypatch.setattr(Path, 'glob', lambda s, p: iter(sorted(real(s, p), reverse=flip))); assert F.run([0, 1]) == twin and F.built == []
    monkeypatch.setattr(Path, 'glob', real); assert F.run(range(6)) == big


def test_an_extended_copy_is_never_taken_as_an_original(F):
    a = F.run(range(5)); e = a.with_name(a.stem + '_ext1.npz'); F.write(e, CEN, [_box(k) for k in range(5)], 20.0); F.edit(a, tol=1.0)
    assert F.run([0, 1]) not in (a, e) and len(F.built) == 1
