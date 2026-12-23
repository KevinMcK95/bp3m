"""12-18 ps3z: catalogue-column cache for Step 4c (bp3m.pipeline.xmatch_groups.run_group_pass).

The visit-group check read every *_flc_catalog.fits two or three times in full (memmapped fits.getdata, page by page):
once in get_hst_params (_orientat_in_gdc_frame: ra, dec, x_gdc, y_gdc), once in Member (x_gdc, y_gdc) and once more in
_recoverable (x_gdc, y_gdc) -- serially, ~35 MB/s on GOODSN.  While run_group_pass has a cache active, those three
readers take the columns from here instead: each catalogue is read ONCE (fits.getdata(memmap=False), one sequential read),
only COLS are kept (np.array copies, dtype unchanged), the reads run ahead of the serial consumer in a thread pool in the
order the check consumes them, and consumed entries stay in a byte-bounded LRU (a group's _recoverable reuses them).
Values are those of fits.getdata column access exactly; consumers convert with np.asarray(..., float) as before.

No cache active (the default everywhere else, incl. the rematch worker processes): readers call fits.getdata as before.
BP3M_XMG_CATCACHE=0 disables it in run_group_pass (old behaviour).  BP3M_XMG_CATCACHE_THREADS (8), _AHEAD (32 files),
_MB (768 MB of consumed entries kept).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np

COLS = ('ra', 'dec', 'x_gdc', 'y_gdc')
_ACTIVE = None


def env_enabled() -> bool:
    return os.environ.get('BP3M_XMG_CATCACHE', '1') != '0'


def _load(path: str) -> dict:
    from astropy.io import fits
    t = fits.getdata(path, memmap=False)
    out = {}
    for c in COLS:
        try:
            out[c] = np.array(t[c])          # FITS_rec column lookup is case-insensitive, as for the direct readers
        except Exception:
            pass                             # a missing column raises KeyError at the consumer, as fits.getdata would
    return out


class CatCache:
    def __init__(self, threads: int | None = None, ahead: int | None = None, max_mb: float | None = None):
        from concurrent.futures import ThreadPoolExecutor
        self.threads = int(threads or os.environ.get('BP3M_XMG_CATCACHE_THREADS', 8))
        self.ahead = int(ahead or os.environ.get('BP3M_XMG_CATCACHE_AHEAD', 32))
        self.max_bytes = float(max_mb or os.environ.get('BP3M_XMG_CATCACHE_MB', 768)) * 2 ** 20
        self._ex = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix='xmg_cat')
        self._fut, self._done, self._bytes = {}, OrderedDict(), 0
        self._order, self._pos = [], 0
        import threading; self._lock = threading.Lock()          # 12-18 ps3z2
        self.n_loads = self.n_hits = self.n_sync = 0

    def plan(self, paths) -> None:
        """The order in which the check will ask for catalogues (prefetched ahead of it)."""
        self._order = list(dict.fromkeys(str(p) for p in paths)); self._pos = 0
        self._pump()

    def _pump(self) -> None:
        while self._pos < len(self._order) and len(self._fut) < self.ahead:
            p = self._order[self._pos]; self._pos += 1
            if p in self._done or p in self._fut:
                continue
            self._fut[p] = self._ex.submit(_load, p)

    def get(self, path) -> dict:
        # 12-18 ps3z2: callable from several threads (Members are built by a thread pool); the bookkeeping is locked, the wait
        # for a read is not.  Two threads asking for the same not-yet-planned path may both read it (same values).
        p = str(path)
        with self._lock:
            if p in self._done:
                self._done.move_to_end(p); self.n_hits += 1
                return self._done[p]
            fu = self._fut.pop(p, None)
            if fu is None:
                self.n_sync += 1
        val = _load(p) if fu is None else fu.result()     # re-raises the reader's exception, as a direct read would
        with self._lock:
            self.n_loads += 1
            if p not in self._done:
                self._done[p] = val; self._bytes += sum(a.nbytes for a in val.values())
            while self._bytes > self.max_bytes and len(self._done) > 1:
                _, old = self._done.popitem(last=False); self._bytes -= sum(a.nbytes for a in old.values())
            self._pump()
        return val

    def clear(self) -> None:
        for fu in self._fut.values():
            fu.cancel()
        self._fut.clear(); self._done.clear(); self._bytes = 0; self._order, self._pos = [], 0

    def close(self) -> None:
        self.clear()
        self._ex.shutdown(wait=True, cancel_futures=True)


def activate(cache: "CatCache | None") -> None:
    global _ACTIVE
    _ACTIVE = cache


def active() -> "CatCache | None":
    return _ACTIVE


def table(path):
    """The catalogue's COLS from the active cache, else fits.getdata(path) (all columns, as before)."""
    c = _ACTIVE
    if c is not None:
        return c.get(path)
    from astropy.io import fits
    return fits.getdata(path)
