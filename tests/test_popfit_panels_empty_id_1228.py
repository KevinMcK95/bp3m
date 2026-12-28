"""12-28: the pop fit's membership panels with a field catalogue that holds rows WITHOUT a Gaia id (stars matched to another
survey only).  Before: the whole catalogue was 'unusable for panels' and every HST panel was left out."""
import numpy as np
import pandas as pd
import pytest

from bp3m.pipeline import run_pop_fit as rp

IDS = np.array([4611686018427387905 + 2 * i for i in range(40)], dtype=np.int64)     # odd, > 2^53: a float would change them


def _run(tmp_path, monkeypatch, capsys, n_empty):
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    rows = [dict(gaia_source_id=str(g), filter_camera=b, mag_norm_wmean=20 + 0.01 * i + (b[0:5] == 'F814W'))
            for i, g in enumerate(IDS) for b in ('F606W/ACS', 'F814W/ACS')]
    rows += [dict(gaia_source_id='', filter_camera='F606W/ACS', mag_norm_wmean=25.0) for _ in range(n_empty)]
    pd.DataFrame(rows).to_csv(tmp_path / 'cross_match_catalog.csv', index=False)
    gaia = pd.DataFrame(dict(Gaia_id=IDS, gmag=np.linspace(15, 20, 40), bp_rp=1.0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seen = {}
    close = plt.close

    def keep(fig=None):
        if hasattr(fig, 'axes'):
            seen.update({a.get_title(): np.vstack([c.get_offsets() for c in a.collections]) for a in fig.axes if a.get_visible()})
        close(fig)
    monkeypatch.setattr(plt, 'close', keep)
    out = rp._plot_member_selection_panels(gaia, np.ones(40, bool), np.zeros((40, 2)), np.zeros(40), tmp_path, tmp_path / 'p.png')
    assert out.exists()
    return seen, capsys.readouterr().out


@pytest.mark.parametrize('n_empty', [0, 7])
def test_hst_panel_made_with_right_stars(tmp_path, monkeypatch, capsys, n_empty):
    seen, txt = _run(tmp_path, monkeypatch, capsys, n_empty)
    cmd = [v for k, v in seen.items() if k.startswith('F606W') and 'F814W' in k]
    assert len(cmd) == 1, (list(seen), txt)
    xy = np.asarray(cmd[0], float)
    xy = xy[np.isfinite(xy).all(1)]
    assert len(xy) == 40                                                     # every star once, none of the rows without an id
    np.testing.assert_allclose(np.sort(xy[:, 1]), 21 + 0.01 * np.arange(40), atol=1e-9)
    np.testing.assert_allclose(xy[:, 0], -1.0, atol=1e-9)
    assert 'unusable' not in txt
    assert (f'{n_empty} rows without a Gaia id' in txt) == (n_empty > 0)
