"""12-01: Gaia field modes of a run without HST (Gaia + Euclid) must be built on the SAME Gaia tables as the telescope-mode catalogue
(run copies + Euclid focal-plane list).  The Horologium I smoke test built them on the pointing table only: 884 of 2,224 observed
Gaia stars were missing (FieldModes.align hard error)."""
import json
from pathlib import Path

import pytest

from bp3m.gaia_model import _sha256
from bp3m.pipeline import telescopes as T

ROOT = Path(__file__).resolve().parents[1]
TAG = 'v3j2cand_1.1.0_kposdeadbeef'


def _layout(tmp_path, names):
    g = tmp_path / 'F' / 'Gaia'; c = g / 'corrected_bp3m'; c.mkdir(parents=True)
    raws, copies = [], []
    for n in names:
        r = g / f'{n}_G0.0_gaia.csv'; r.write_text('source_id,ra,dec\n1,0,0\n')
        cp = c / f'{n}_G0.0_gaia_gaiacorr_{TAG}.csv'; cp.write_text('source_id,ra,dec\n1,0,0\n')
        Path(str(cp) + '.json').write_text(json.dumps({'source_csv': r.name, 'sha256_source_csv': _sha256(r)}))
        raws.append(r); copies.append(cp)
    return g, raws, copies


def test_mode_tables_follow_the_euclid_list(tmp_path, monkeypatch):
    g, raws, copies = _layout(tmp_path, ['F_a', 'F_b', 'F_c'])
    lst = g / 'F_gaia_files_euclid3rh.json'; lst.write_text(json.dumps([f'F/Gaia/{r.name}' for r in raws]))
    monkeypatch.setenv('BP3M_EUCLID_GAIA_LIST', str(lst))
    raw, cps = T.gaia_mode_tables(tmp_path, 'F', [copies[0]])
    assert [p.name for p in raw] == [r.name for r in raws] and [p.name for p in cps] == [c.name for c in copies]
    assert [p.name for p in cps] == [p.name for p in T.gaia_tables(tmp_path, 'F', [copies[0]])]   # = what seed_gaia_catalog reads


def test_mode_tables_refuse_a_changed_raw_table(tmp_path, monkeypatch):
    g, raws, copies = _layout(tmp_path, ['F_a'])
    monkeypatch.delenv('BP3M_EUCLID_GAIA_LIST', raising=False)
    raws[0].write_text('source_id,ra,dec\n2,0,0\n')
    with pytest.raises(SystemExit, match='changed'):
        T.gaia_mode_tables(tmp_path, 'F', copies)


def test_mode_tables_need_the_sidecar_source(tmp_path, monkeypatch):
    g, raws, copies = _layout(tmp_path, ['F_a'])
    monkeypatch.delenv('BP3M_EUCLID_GAIA_LIST', raising=False)
    Path(str(copies[0]) + '.json').write_text('{}')
    with pytest.raises(SystemExit, match='source_csv'):
        T.gaia_mode_tables(tmp_path, 'F', copies)


def test_bp3m_run_builds_no_hst_modes_on_the_catalogue_tables():
    run = (ROOT / 'bp3m_run.py').read_text()
    s = run[run.index('# ── Step 2b: Gaia field modes'):run.index('# ── Step 3: PSF fitting')]
    assert '_fm_csvs, _fm_copies = _tel_mode_tables(output_dir, field, _gc_copies)' in s
    assert '_gc_modes(_fm_csvs, _fm_copies,' in s and '[_gaia_csv_path_for(*p) for p in args.pointings], args.gaia_popfit' not in s
