"""12-30 (audit review 508 item 4): the image table joined in batches has the same bytes as joined one by one."""
import gzip
import json

import numpy as np
import pytest

from bp3m.pipeline import residual_export as X


def _records(root, n):
    """records with other columns, types and empty values from image to image, HST and JWST names"""
    names = []
    for k in range(n):
        i = f'jaaa{k:02d}abq' if k % 3 else f'jw01234001001_02101_{k:05d}_nrcb1'
        r = dict(image=i, field='f', n=k if k % 4 else None, x=0.1 * k if k % 5 else k, flag=bool(k % 2) if k % 7 else None, h0={'FILTER': 'F814W', 'EXPTIME': 10.0 + k if k > 5 else 10})
        if k % 6 == 0:
            r['h1'] = {'ONLY': k}
        if k == n - 1:
            r['late'] = 'a,"b"'
        (root / i).mkdir(); (root / i / X.IMAGE_FILE).write_text(json.dumps(r)); names.append(i)
    return names


@pytest.mark.parametrize('sel', ['none', 'one telescope without a list', 'both'])
def test_batches_and_one_by_one_give_the_same_bytes(tmp_path, monkeypatch, sel):
    names = _records(tmp_path, 23); hst = {i for i in names if i.startswith('jaaa')}
    s = {'none': None, 'one telescope without a list': {'HST': set(sorted(hst)[:9]), 'JWST': None}, 'both': {'HST': hst, 'JWST': set()}}[sel]
    out = {}
    for step in (1, 4, 23, 200):
        monkeypatch.setattr(X, 'IMAGE_ROWS_AT_ONCE', step); p = tmp_path / f'{step}.csv.gz'
        assert X._stream_table(tmp_path, names, 'images', s, p) == 23
        out[step] = gzip.open(p, 'rb').read()
    assert out[1].count(b'\n') == 24 and out[4] == out[1] and out[23] == out[1] and out[200] == out[1]
