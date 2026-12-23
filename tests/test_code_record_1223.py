"""12-23 (audit T1 / AUD-02): results record which code made them."""
import json, os, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_tree_digest_follows_bytes_not_location(tmp_path):
    from bp3m import run_provenance as P
    a, b = tmp_path / 'a', tmp_path / 'somewhere' / 'else'
    for r in (a, b):
        (r / 'bp3m' / 'pipeline').mkdir(parents=True); (r / 'gaia_cross_match' / '__pycache__').mkdir(parents=True)
        (r / 'bp3m' / '__init__.py').write_text('x = 1\n'); (r / 'bp3m' / 'pipeline' / 'm.py').write_text('y = 2\n')
        (r / 'gaia_cross_match' / 'c.py').write_text('z = 3\n'); (r / 'bp3m_run.py').write_text('main = 0\n')
        (r / 'gaia_cross_match' / '__pycache__' / 'c.cpython-311.py').write_text('ignored')
        (r / 'bp3m' / 'notes.txt').write_text('not code')
    da, na = P.code_tree_sha256(a); db, nb = P.code_tree_sha256(b)
    assert da == db and na == nb == 4
    (b / 'bp3m' / 'pipeline' / 'm.py').write_text('y = 3\n')
    assert P.code_tree_sha256(b)[0] != da                      # one changed byte
    (b / 'bp3m' / 'pipeline' / 'm.py').write_text('y = 2\n'); (b / 'gaia_cross_match' / 'extra.py').write_text('')
    assert P.code_tree_sha256(b)[0] != da                      # one extra (even empty) module, e.g. an uncommitted catcache.py


def test_record_of_a_private_copy(tmp_path):
    from bp3m import run_provenance as P
    (tmp_path / 'bp3m').mkdir(); (tmp_path / 'bp3m' / '__init__.py').write_text('')
    (tmp_path / 'SNAPSHOT_COMMIT').write_text('0527fbe plus local edits\n')
    r = P.code_record(tmp_path)
    assert r['git_commit'] is None and r['git_dirty'] is None and r['declared_commit'] == '0527fbe'
    assert r['n_code_files'] == 1 and len(r['code_sha256']) == 64 and r['source_root'] == str(tmp_path.resolve())


def test_record_of_a_git_checkout_and_dirty_flag(tmp_path):
    from bp3m import run_provenance as P
    r = tmp_path / 'repo'; (r / 'bp3m').mkdir(parents=True); (r / 'bp3m' / '__init__.py').write_text('a = 1\n')
    g = lambda *a: subprocess.run(['git', '-C', str(r), '-c', 'user.name=t', '-c', 'user.email=t@t', *a], check=True, capture_output=True, text=True).stdout
    g('init', '-q'); g('add', '.'); g('commit', '-q', '-m', 'one')
    head = g('rev-parse', 'HEAD').strip()
    P._CODE_CACHE.clear(); c = P.code_record(r)
    assert c['git_commit'] == head and c['git_dirty'] is False
    (r / 'bp3m' / 'new_module.py').write_text('')              # an untracked module in a code package = dirty
    P._CODE_CACHE.clear(); assert P.code_record(r)['git_dirty'] is True
    (r / 'bp3m' / 'new_module.py').unlink(); (r / 'bp3m' / '__init__.py').write_text('a = 2\n')
    P._CODE_CACHE.clear(); d = P.code_record(r)
    assert d['git_dirty'] is True and d['git_commit'] == head and d['code_sha256'] != c['code_sha256']
    (r / 'README.md').write_text('docs only'); (r / 'bp3m' / '__init__.py').write_text('a = 1\n')
    P._CODE_CACHE.clear(); assert P.code_record(r)['git_dirty'] is False     # non-code files do not count


def test_this_process_records_this_checkout():
    from bp3m import run_provenance as P
    P._CODE_CACHE.clear(); r = P.code_record()
    assert Path(r['source_root']) == ROOT and r['n_code_files'] > 100 and 'errors' not in r
    assert r['code_sha256'] == P.code_tree_sha256(ROOT)[0]


def test_match_status_file_carries_code_and_switches(tmp_path, monkeypatch):
    from bp3m.pipeline import cross_match as CM
    from bp3m import match_files as mf
    monkeypatch.setenv('BP3M_XMATCH_DRIFT', '1')
    params = {'gaia_d4k': 'x', 'gdc_id': 'g'}
    d = tmp_path / 'img'; d.mkdir()
    monkeypatch.setattr(mf, 'guard_write', lambda *a, **k: None)
    CM._write_xmatch_status(d, 'failed', params, reason='test', n_matched=0)
    st = json.loads(next(d.glob('xmatch_status_*.json')).read_text())
    assert st['status'] == 'failed' and st['params'] == params
    assert st['bp3m_env_all']['BP3M_XMATCH_DRIFT'] == '1'
    assert len(st['code']['code_sha256']) == 64 and 'git_commit' in st['code'] and 'git_dirty' in st['code']
