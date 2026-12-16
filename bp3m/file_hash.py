"""12-16 ramfix: chunked, memoised file digests (md5 / sha256).

The same hexdigest as hashlib.<alg>(Path(p).read_bytes()) but read in 4 MiB chunks (no whole-file copy in RAM) and computed
once per process per (path, size, mtime_ns, inode).  With BP3M_RAMFIX=1 the parent seeds its workers through the env var
BP3M_FILE_HASH_CACHE (JSON), so the indv workers do not re-hash the field Gaia tables for every image.
Without BP3M_RAMFIX=1 the cache is not used (every call hashes, chunked)."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path

ENV = 'BP3M_FILE_HASH_CACHE'
_CACHE: dict = {}
_SEEDED = False


def enabled() -> bool:
    return os.environ.get('BP3M_RAMFIX') == '1'


def _key(p, alg):
    st = os.stat(p)
    return f'{alg}|{os.path.realpath(p)}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}'


def _seed():
    global _SEEDED
    if _SEEDED:
        return
    _SEEDED = True
    raw = os.environ.get(ENV)
    if raw:
        try:
            _CACHE.update(json.loads(raw))
        except Exception:
            pass


def digest(p, alg: str = 'md5') -> str:
    use = enabled()
    if use:
        _seed()
        k = _key(p, alg)
        if k in _CACHE:
            return _CACHE[k]
    h = hashlib.new(alg)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    out = h.hexdigest()
    if use:
        _CACHE[_key(p, alg)] = out
    return out


def md5(p) -> str:
    return digest(p, 'md5')


def sha256(p) -> str:
    return digest(p, 'sha256')


def export_env() -> str:
    """JSON of this process's cache (set as ENV before a worker pool starts)."""
    return json.dumps(_CACHE)
