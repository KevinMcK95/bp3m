"""12-23: seeded retry judges the residual-sigma gate on well-predicted Gaia rows."""
import inspect
import numpy as np
from gaia_cross_match import cross_match as cm
from bp3m.pipeline import xmatch_seed_retry as sr


def test_tight_mask():
    e = np.r_[np.full(8, 0.1), np.full(20, 3.0)]
    assert cm.tight_mask(e, None) is None and cm.tight_mask(e, 0) is None          # off: standard rule
    k = cm.tight_mask(e, 0.5); assert k.sum() == 8 and k[:8].all()
    assert cm.tight_mask(e[1:], 0.5) is None                                       # 7 rows: too few -> standard rule
    assert cm.tight_mask(np.r_[e, np.inf, np.nan], 0.5).sum() == 8


def test_off_by_default_and_on_for_seeded_retry():
    for f in (cm.process_single_image, cm._run_affine_refinement):
        assert inspect.signature(f).parameters['resid_tight_px'].default is None
    assert sr.TIGHT_ERR_PX == 0.5 and sr.SEED_RETRY_VERSION == 2
    src = inspect.getsource(sr.run_seeded); assert 'resid_tight_px=TIGHT_ERR_PX' in src
    # the only callers that set it: the seeded retry
    import pathlib, re
    root = pathlib.Path(cm.__file__).resolve().parents[1]
    hits = [p.name for p in list((root / 'bp3m').rglob('*.py')) + list((root / 'gaia_cross_match').rglob('*.py'))
            if re.search(r'resid_tight_px\s*=\s*(?!None|resid_tight_px)', p.read_text())]
    assert sorted(set(hits)) == ['xmatch_seed_retry.py'], hits


def test_gate_scatter_uses_tight_rows():
    rng = np.random.default_rng(1); dx = np.r_[rng.normal(0, 0.2, 50), rng.normal(0, 6, 400)]; dy = dx.copy()
    err = np.r_[np.full(50, 0.1), np.full(400, 4.0)]; k = cm.tight_mask(err, 0.5)
    assert cm.counted_resid_sigma(dx, dy, np.ones(450, bool)) > 1.0
    assert cm.counted_resid_sigma(dx[k], dx[k], np.ones(50, bool)) < 0.4
