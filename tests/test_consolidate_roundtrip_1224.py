"""12-24 (audit mark M2 of the marking action, scratch trial 1381w): the incremental consolidation of the GDC label export
must carry the rows of unchanged images over with the SAME VALUES.  Before the fix pd.read_csv's default (fast) float
parser moved some values by one unit in the last place on every carry-over."""
import gzip, json, os, time

import numpy as np
import pandas as pd

from bp3m.pipeline import residual_export as RE

# values the fast parser is known to misread (taken from the And XV field file) plus random doubles
HARD = [4.615547450257179e-10, 2.1503136559626501e-10, 202175121.77281252, 2514.6589440751677, 29937.617054743638,
        205.38407461152477, 18.459862984701502, -23291.326750002074, 2014.7137209924163, 2046.8959200000002]


def _image(root, name, vals, t=None):
    d = root / name; d.mkdir(parents=True)
    (d / 'detections.npz').write_bytes(b'')
    n = len(vals)
    with gzip.open(d / RE.LABEL_FILE, 'wt') as f:
        f.write('image,gaia_id,dx_gdc,flux\n')
        for k, v in enumerate(vals):
            f.write(f'{name},{4611686018427387904 + 128 * k},{v!r},{(v * 3.3)!r}\n')
    with gzip.open(d / RE.HDR_FILE, 'wt') as f:
        f.write('image,gaia_id,pred_y\n')
        for k, v in enumerate(vals):
            f.write(f'{name},{4611686018427387904 + 128 * k},{(v / 7.0)!r}\n')
    (d / RE.IMAGE_FILE).write_text(json.dumps({'image': name, 'label_version': RE.LABEL_VERSION,
                                                'header_frame': {'year': vals[0], 'M': [[vals[1], vals[2]], [vals[3], vals[4]]]}}))
    if t is not None:
        os.utime(d / 'detections.npz', (t - 10, t - 10)); os.utime(d / RE.IMAGE_FILE, (t, t))
    return n


def _cells(path, image):
    """The cells of one image's rows as text, straight from the gzip (no parser in between)."""
    with gzip.open(path, 'rt') as f:
        hdr = f.readline().rstrip('\n').split(',')
        return hdr, [l.rstrip('\n').split(',') for l in f if l.split(',')[hdr.index('image')] == image]


def test_carry_over_keeps_every_value(tmp_path):
    rng = np.random.default_rng(1224)
    vals = HARD + [float(v) for v in rng.normal(0, 1, 400) * 10.0 ** rng.integers(-12, 9, 400)]
    root = tmp_path / 'F' / 'BP3M_indv_results'; t = time.time() - 100
    _image(root, 'img_a', vals, t); _image(root, 'img_b', vals[::-1], t)
    RE.consolidate_field('F', tmp_path, log=lambda s: None)
    first = {f: _cells(root / f, 'img_a') for f in (RE.FIELD_FILES['stage1'], RE.FIELD_FILES['hdr'])}
    for rnd in range(3):                                         # three incremental rounds: a new image each time
        _image(root, f'img_new{rnd}', vals[:5])
        man = RE.consolidate_field('F', tmp_path, log=lambda s: None)
        assert len(man['images']) == 3 + rnd
        for f, (h0, r0) in first.items():
            h1, r1 = _cells(root / f, 'img_a')
            assert len(r0) == len(r1) == len(vals)
            for c in ('dx_gdc', 'flux', 'pred_y'):
                if c in h0:
                    a = [float(r[h0.index(c)]) for r in r0]; b = [float(r[h1.index(c)]) for r in r1]
                    assert a == b, f'{f} {c}: {sum(x != y for x, y in zip(a, b))} of {len(a)} carried-over values changed in round {rnd}'


def test_field_file_holds_the_per_image_values(tmp_path):
    """The first read of a per-image file must not move a value either."""
    root = tmp_path / 'F' / 'BP3M_indv_results'
    _image(root, 'img_a', HARD, time.time() - 100); _image(root, 'img_b', HARD, time.time() - 100)
    RE.consolidate_field('F', tmp_path, log=lambda s: None)                 # full (streamed) build
    _image(root, 'img_c', HARD); RE.consolidate_field('F', tmp_path, log=lambda s: None)     # incremental: img_c re-read
    for im in ('img_a', 'img_c'):
        h, r = _cells(root / RE.FIELD_FILES['stage1'], im)
        assert [float(x[h.index('dx_gdc')]) for x in r] == HARD, im
    t = pd.read_csv(root / RE.FIELD_FILES['images'], float_precision='round_trip')
    assert list(t['hf_year']) == [HARD[0]] * 3 and list(t['hf_M22']) == [HARD[4]] * 3
