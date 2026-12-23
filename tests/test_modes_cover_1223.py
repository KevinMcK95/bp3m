"""12-23: the mode-file family covers every matched d4k source (lmc missing-star failures; audit R17/R18)."""
import hashlib, json
import numpy as np, pandas as pd, pytest
from pathlib import Path


def _mk(p, ids):
    np.savez(p, source_id=np.asarray(ids, np.int64)); Path(str(p) + '.json').write_text(json.dumps({'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}))


@pytest.fixture
def fam(tmp_path, monkeypatch):
    from bp3m import gaia_d4k as D, gaia_modes_extend as E
    monkeypatch.setattr(D, '_sha', lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    copy = tmp_path / 'copy.csv'
    pd.DataFrame({'source_id': [10, 20, 30, 40, 50, 60], 'd4k_status': [D.STATUS_D4K] * 5 + ['2p']}).to_csv(copy, index=False)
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
    return D, base, [str(copy)], calls


def test_nothing_missing_returns_the_file_and_writes_nothing(fam):
    D, base, copies, calls = fam
    assert D.ensure_modes_cover(base, copies, [10, 20, 20]) == base and calls == []
    assert D.ensure_modes_cover(base, copies, [10, 60, 999, 0, -1]) == base and calls == []      # 2p / unknown / fill ids: no field term


def test_missing_d4k_sources_go_into_ext1_from_the_original(fam):
    D, base, copies, calls = fam
    out = D.ensure_modes_cover(base, copies, [10, 30, 60])
    assert out.name == base.stem + '_ext1.npz' and calls == [(base.name, [30], out.name)]
    assert D.ensure_modes_cover(base, copies, [30]) == out and len(calls) == 1                     # now covered: reused, by either name
    assert D.ensure_modes_cover(out, copies, [10, 30]) == out and len(calls) == 1


def test_next_extension_keeps_earlier_added_sources_and_never_overwrites(fam):
    D, base, copies, calls = fam
    e1 = D.ensure_modes_cover(base, copies, [30]); b1 = e1.read_bytes()
    e2 = D.ensure_modes_cover(base, copies, [40, 50])
    assert e2.name == base.stem + '_ext2.npz' and calls[-1] == (base.name, [30, 40, 50], e2.name)   # built from the ORIGINAL rows
    assert e1.read_bytes() == b1 and sorted(np.load(e2)['source_id'].tolist()) == [10, 20, 30, 40, 50]
    assert [n for n, _ in D._ext_files(e1)] == [1, 2] and D._ext_base(e2) == base


def test_a_damaged_file_is_refused(fam):
    D, base, copies, calls = fam
    Path(str(base) + '.json').write_text(json.dumps({'sha256': 'x'}))
    with pytest.raises(D.D4KError):
        D.ensure_modes_cover(base, copies, [30])


def test_two_runs_at_once_never_choose_the_same_name(fam, monkeypatch):
    """12-23 (audit, fourth review item 3): two processes of one field extend at the same time.  The lock makes the second wait and
    then read the first one's file, so the names differ (or the file is reused) and every needed source is covered."""
    import threading, time
    D, base, copies, calls = fam
    from bp3m import gaia_modes_extend as E
    inner = E.extend_field_modes

    def slow(npz, copies_, extra, out):
        time.sleep(0.3); return inner(npz, copies_, extra, out)
    monkeypatch.setattr(E, 'extend_field_modes', slow)
    res, err = {}, []

    def run(k, ids):
        try:
            res[k] = D.ensure_modes_cover(base, copies, ids, verbose=False)
        except Exception as e:      # noqa: BLE001
            err.append(e)
    ts = [threading.Thread(target=run, args=('a', [30])), threading.Thread(target=run, args=('b', [40])), threading.Thread(target=run, args=('c', [30]))]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not err, err
    assert len({c[2] for c in calls}) == len(calls) == 2                       # two files written, two different names; the third run reused one
    for k, ids in (('a', [30]), ('b', [40]), ('c', [30])):
        assert np.isin(ids, np.load(res[k])['source_id']).all()
    assert sorted(np.load(D._ext_files(base)[-1][1])['source_id'].tolist()) == [10, 20, 30, 40]
