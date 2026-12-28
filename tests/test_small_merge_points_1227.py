"""12-27, small points of audit review 153 left open until review 255: item 3 (an HRC- and an IR-sized image are never split by chip),
item 4 (the unused slim Gaia cache is gone), INT-D (the help of --jwst_link names the default the option really has)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('inst,det,ny,split', [('ACS', 'HRC', 1024, False), ('WFC3', 'IR', 1014, False), ('NIRCAM', 'NRCA1', 2048, False),
                                               ('NIRCAM', 'NRCA1', 4096, False), ('ACS', 'WFC', 4096, True), ('WFC3', 'UVIS', 4102, True)])
def test_only_two_chip_detectors_are_split(inst, det, ny, split):
    from bp3m.data_loader_flc import split_images_by_ccd
    y = np.linspace(1, ny, 200); df = pd.DataFrame({'X': y, 'Y': y, 'Y_orig': y, 'Gaia_id': np.arange(200)})
    im, sp = split_images_by_ccd({'a': {'instrument': inst, 'detector': det}}, {'a': df})
    assert set(im) == set(sp) == ({'a_lo', 'a_hi'} if split else {'a'}) and sum(len(d) for d in sp.values()) == 200


def test_unused_slim_cache_is_gone():
    assert 'gaia_slim' not in (ROOT / 'bp3m/data_loader_flc.py').read_text().lower()


def test_jwst_link_help_names_its_default():
    s = (ROOT / 'bp3m_run.py').read_text(); b = s[s.index("bp.add_argument('--jwst_link',"):s.index("bp.add_argument('--jwst_link_sigma_module_mas'")]
    d = re.search(r"default='(\w+)'", b).group(1)
    assert re.findall(r"'(\w+)' \(default\)", b) == [d]
