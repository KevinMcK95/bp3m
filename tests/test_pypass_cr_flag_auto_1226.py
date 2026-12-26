"""Trial switch BP3M_PYPASS_CR_FLAG=auto (audit review 142 item 3): the trigger that decides, from the pixels only, that the
AstroDrizzle cosmic-ray flag (DQ 4096) of an image marks its stars.  The fit itself is exercised by the scratch trial CR-6."""
import numpy as np, pytest
from astropy.io import fits
import pypass.io as PIO


def _chip(n_star, n_flag, n_cr=300, seed=0, ny=700, nx=700):
    rng = np.random.default_rng(seed); z = rng.normal(50.0, 5.0, (ny, nx)).astype('f4'); q = np.zeros((ny, nx), np.int32)
    g = int(np.ceil(np.sqrt(n_star))); step = (min(ny, nx) - 40) // g
    yy, xx = np.mgrid[-4:5, -4:5]; psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.1 ** 2))
    pos = [(20 + step * (k // g), 20 + step * (k % g)) for k in range(n_star)]
    for k, (y, x) in enumerate(pos):
        z[y - 4:y + 5, x - 4:x + 5] += 8000.0 * psf
        if k < n_flag: q[y - 1:y + 2, x - 1:x + 2] |= 4096
    for _ in range(n_cr):                                    # single-pixel cosmic rays, flagged, between the stars
        y, x = rng.integers(10, ny - 10), rng.integers(10, nx - 10)
        if all(abs(y - a) > 7 or abs(x - b) > 7 for a, b in pos): z[y, x] += 9000.0; q[y, x] |= 4096
    return z, q, pos


def test_star_test_counts_stars_not_cosmic_rays():
    z, q, pos = _chip(64, 10)
    x, y, fl = PIO.bright_star_peaks(z, q)
    assert len(x) == 64 and int(fl.sum()) == 10
    assert set(zip(y.tolist(), x.tolist())) == set(pos)


def test_star_test_drops_other_dq_bits_and_saturation():
    z, q, pos = _chip(16, 0, n_cr=0)
    q[pos[0]] |= 256; z[pos[1]] = 60000.0
    x, y, fl = PIO.bright_star_peaks(z, q)
    assert len(x) == 14


def _image(tmp_path, name, chips):
    h = [fits.PrimaryHDU()]
    for z, q, _ in chips: h += [fits.ImageHDU(z, name='SCI'), fits.ImageHDU(np.zeros_like(z), name='ERR'), fits.ImageHDU(q.astype('i2'), name='DQ')]
    p = tmp_path / name; fits.HDUList(h).writeto(p); return p, [(1 + 3 * k, 3 + 3 * k, 0.0) for k in range(len(chips))]


@pytest.mark.parametrize('stars,flagged,expect', [((130, 120), (128, 119), True),      # 250 stars, 247 flagged: the flag marks the stars
                                                    ((130, 120), (3, 2), False),         # 250 stars, 5 flagged: a normal CR-split pair
                                                    ((130, 120), (65, 60), False),       # exactly half: not MORE than half
                                                    ((60, 60), (60, 60), False)])        # 120 stars, all flagged: below the 200 minimum
def test_trigger(tmp_path, stars, flagged, expect):
    p, chips = _image(tmp_path, 'a_flc.fits', [_chip(s, f, seed=k) for k, (s, f) in enumerate(zip(stars, flagged))])
    ign, n, nf = PIO.cr_flag_untrusted(str(p), chips)
    assert (n, nf) == (sum(stars), sum(flagged)) and ign is expect


def test_mode_default_is_mask(monkeypatch):
    monkeypatch.delenv('BP3M_PYPASS_CR_FLAG', raising=False); assert PIO.cr_flag_mode() == 'mask'
    monkeypatch.setenv('BP3M_PYPASS_CR_FLAG', 'auto'); assert PIO.cr_flag_mode() == 'auto'
    monkeypatch.setenv('BP3M_PYPASS_CR_FLAG', 'on')
    with pytest.raises(ValueError): PIO.cr_flag_mode()
