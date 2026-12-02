"""Vendored local Gaia DR4 Parquet access (12-02; DR4_BP3M_DESIGN.md "Local DR4 queries").

Source: pop-fit repo, branch dr4-online, dr4_local/ at commit 44499a5 (HANDOFF_BP3M_DR4_LOCAL_QUERIES.md).
  dr4_layout.py      md5 390e154f18174a9b45571463f706013e  (unchanged)
  gaia_dr4_local.py  md5 7c04e2898408aa940796fd8065488b61  (only change: package-relative import of dr4_layout)
BP3M uses the pyarrow-only parts (table_dir, regions, schema, require_columns, files_in_regions, region_of_ids, and
dr4_layout.files_for_cone); the DuckDB cone helpers are not used (duckdb is not in the bp3m env)."""
SOURCE_COMMIT = '44499a5'
SOURCE_MD5 = {'dr4_layout.py': '390e154f18174a9b45571463f706013e', 'gaia_dr4_local.py': '7c04e2898408aa940796fd8065488b61'}
