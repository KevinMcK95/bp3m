# tests/manual: scripts that are NOT part of the test suite

Nothing here is collected by pytest (no `test_*.py` names).

- `run_dr4_epoch_synthetic.py` (was `tests/test_dr4_epoch_synthetic.py` until 12-23): a script with no test functions. Merely
  importing it runs real Leo I alignments under the production data root and deletes and re-creates folders there, so plain
  `pytest` executed it at collection. Quarantined on 12-23 (audit N2). Do not run it without reading it first; it predates the
  DR4 d4k pipeline and has not been checked against it.
