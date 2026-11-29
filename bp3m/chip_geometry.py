"""Physical chip of a pypass catalogue detection (11-29, decision 10).

pypass writes ``chip_ext`` = the FITS SCI extension the star was measured on.  For a two-chip camera (ACS/WFC, WFC3/UVIS)
read from a full-frame FLC, ext 1 is the bottom chip (WFC2 / UVIS2, reads out at y = 0) and ext 4 the top chip (WFC1 / UVIS1).
A SINGLE-EXTENSION subarray always has ext 1, also when it is on the TOP chip (WFC1-2K, UVIS1-2K4-SUB, UVIS C512A ...), while its
raw y carries the top chip's mosaic offset.  Everything that needs the chip (GDC correction, readout distance, CTE, amplifiers)
must therefore use the PHYSICAL chip, never chip_ext.

The catalogue header records each extension's detector offset: CHIP{ext}_Y_OFFSET = the CCDCHIP mosaic offset - LTV2
(pypass.io.chip_detector_offsets; 2048 or 2049 for top-chip subarrays, 3586 for UVIS C512A, 0 .. 1539 for bottom-chip ones,
2048 for ext 4 of a full frame; 2051 in catalogues from before the UVIS offset fix, still >= 2048).

physical_chip(det, chip_ext, y, offsets) -> (chip in {1, 4}, y_chip):
  primary   offsets (CHIP{ext}_Y_OFFSET of the catalogue) known for the row's extension: top iff offset >= 2048;
  fallback  no offset for that extension: top iff chip_ext == 4, or chip_ext == 1 with y >= HALF;
            WFC3/UVIS chip_ext 1 with 2048 <= y < 2051 and no offset is AMBIGUOUS (bottom-chip rows 2048-2050 vs the first
            rows of a top-chip subarray) -> ValueError;
  y_chip    = y - HALF for the top chip, y for the bottom chip; HALF = 2048 (ACS/WFC), 2051 (WFC3/UVIS): the existing
            convention (full-frame results are bit-identical: physical chip == chip_ext there).
Other detectors (single chip: ACS/HRC, ACS/SBC, WFC3/IR, ...) pass through unchanged: chip = chip_ext,
y_chip = y - (2051 if WFC3 else 2048) where chip_ext == 4 (as the callers did before), else y.
Hard errors: chip_ext other than 1 / 4 on a two-chip detector; a row whose y contradicts its chip by more than SLACK_PX.

A frozen copy of this module is used by the GDC / noise training code (hst_dist_corr/ml/v13a/src_chip_c1130); keep them equal.
"""
from __future__ import annotations

import numpy as np

HALF = {'ACS/WFC': 2048.0, 'WFC3/UVIS': 2051.0}
TOP_OFFSET_PX = 2048.0          # CHIP{ext}_Y_OFFSET >= this -> top chip
SLACK_PX = 8.0                  # y may exceed its chip by this much (centroids at the edge) before it is a contradiction


def det_key(det, detector=None) -> str:
    """'INST/DET' from 'INST/DET[/FILT]', ('INST', 'DET') or (instrument, detector)."""
    if detector is not None:
        return f'{str(det).strip()}/{str(detector).strip()}'
    if isinstance(det, (tuple, list)):
        return f'{str(det[0]).strip()}/{str(det[1]).strip()}'
    return '/'.join(str(det).split('/')[:2])


def offsets_from_header(h) -> dict:
    """{ext: CHIP{ext}_Y_OFFSET} of a pypass catalogue ext-1 header (dict-like); {} when it records none."""
    out = {}
    if h is None:
        return out
    for k in list(h.keys()):
        ks = str(k)
        if ks.startswith('CHIP') and ks.endswith('_Y_OFFSET'):
            mid = ks[4:-len('_Y_OFFSET')]
            if mid.isdigit() and h[k] is not None:
                out[int(mid)] = float(h[k])
    return out


def read_offsets(cat_path) -> dict:
    """offsets_from_header of a catalogue file ({} when the file or the keys are missing)."""
    import os
    from astropy.io import fits
    if cat_path is None or not os.path.exists(str(cat_path)):
        return {}
    return offsets_from_header(fits.getheader(str(cat_path), 1))


def catalog_path_of(flc_path) -> str:
    return str(flc_path).replace('_flc.fits', '_flc_catalog.fits')


def physical_chip(det, chip_ext, y, offsets=None):
    """(chip, y_chip) arrays; see the module docstring."""
    dk = det_key(det)
    y = np.asarray(y, float)
    ce = np.asarray(chip_ext).astype(int) if chip_ext is not None else np.where(y >= 2048, 4, 1)
    ce = np.broadcast_to(ce, y.shape) if ce.shape != y.shape else ce
    if dk not in HALF:                                     # single-chip detector: unchanged
        half = 2051.0 if dk.split('/')[0] == 'WFC3' else 2048.0
        return ce.copy(), np.where(ce == 4, y - half, y)
    half = HALF[dk]
    bad = ~np.isin(ce, (1, 4))
    if bad.any():
        raise ValueError(f'chip_geometry: {dk}: chip_ext {sorted(set(ce[bad].tolist()))} (only 1 and 4)')
    offsets = offsets or {}
    top = np.zeros(y.shape, bool); known = np.zeros(y.shape, bool)
    for e in (1, 4):
        if e in offsets:
            m = ce == e
            top[m] = float(offsets[e]) >= TOP_OFFSET_PX; known[m] = True
    fb = ~known
    if fb.any():
        amb = fb & (ce == 1) & (y >= 2048.0) & (y < half)
        if amb.any():
            raise ValueError(f'chip_geometry: {dk}: {int(amb.sum())} chip_ext-1 row(s) at 2048 <= y < {half:g} without the '
                             f'catalogue CHIP1_Y_OFFSET: bottom- or top-chip row is ambiguous')
        top[fb] = (ce[fb] == 4) | (y[fb] >= half)
    lo_bad = (~top) & (y >= half + SLACK_PX)
    hi_bad = top & (y < TOP_OFFSET_PX - SLACK_PX)
    if lo_bad.any() or hi_bad.any():
        raise ValueError(f'chip_geometry: {dk}: {int(lo_bad.sum())} bottom-chip row(s) at y >= {half + SLACK_PX:g} and '
                         f'{int(hi_bad.sum())} top-chip row(s) at y < {TOP_OFFSET_PX - SLACK_PX:g} (offsets {offsets})')
    chip = np.where(top, 4, 1)
    return chip, np.where(chip == 4, y - half, y)


def amplifier(x, chip):
    """Amplifier 0..3 = A, B, C, D of the PHYSICAL chip (pos_corr_basis._amp)."""
    return np.where(np.asarray(chip).astype(int) == 4, 0, 2) + (np.asarray(x, float) >= 2048)
