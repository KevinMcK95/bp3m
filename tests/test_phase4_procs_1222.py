"""12-22: process mode of the per-source fits (BP3M_PHASE4_PROCS)."""
import os
import numpy as np
import pytest
from bp3m.pipeline import hst_catalog_crossmatch as h


def test_procs_setting(monkeypatch):
    monkeypatch.delenv('BP3M_PHASE4_PROCS', raising=False); assert h._phase4_procs() == 1
    monkeypatch.setenv('BP3M_PHASE4_PROCS', '4'); assert h._phase4_procs() == 4
    monkeypatch.setenv('BP3M_PHASE4_PROCS', '0'); assert h._phase4_procs() == 1
    monkeypatch.setenv('BP3M_PHASE4_PROCS', '-2')
    with pytest.raises(ValueError):
        h._phase4_procs()


def test_fork_map_same_as_serial():
    A = np.random.default_rng(0).normal(size=(40, 5, 5)); pid = os.getpid()
    fit = lambda i: dict(x=np.linalg.inv(A[i] @ A[i].T + np.eye(5)), other=os.getpid() != pid)
    out = [r for c in h._fork_map(fit, [list(range(i, 40, 6)) for i in range(6)], 3) for r in c]
    assert sorted(i for i, _ in out) == list(range(40)) and all(r['other'] for _, r in out)
    assert all(np.array_equal(r['x'], fit(i)['x']) for i, r in out) and h._P4_FN is None


def test_fork_map_error_is_raised():
    def bad(i):
        raise RuntimeError('fit failed')
    with pytest.raises(RuntimeError):
        list(h._fork_map(bad, [[1], [2]], 2))
