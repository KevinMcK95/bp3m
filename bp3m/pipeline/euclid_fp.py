"""Euclid VIS focal-plane (fp) coordinates defined by the detector PIXELS (12-06 euclid-cal, user-approved step 1).

Problem fixed here
------------------
The Euclid camera model (pixel base + fp-dependent terms, including the 15" static fine-scale map) is evaluated at focal-plane
coordinates fp.  The legacy store path (euclid_apply_store_sm15b.py, euclid_calib4.load PIXBASE branch) defines fp as the per-exposure
linearised pixel base expressed as a gnomonic offset from the HEADER RA/DEC (the "boresight"), rotated into the fp frame:

    fp_legacy = A_e . [1, ux/U0, uy/U0]          A_e = least-squares fit of the base (ux, uy) to R(q) gn(ra, dec; header RA/DEC)

so the constant column of A_e carries wherever the header RA/DEC points relative to the pixels.  That reference point differs between
fields by up to ~40" (NEP calibration visits ~0, southern survey fields ~(+3", +39"), UMa II ~(0", +6")), which misregisters every
fp-dependent camera term, catastrophically the 15" static map.

Root cause (12-06, measured on 267 exposures of 7 stores): the primary-header RA / DEC ('reconstructed pointing') is the APPARENT
direction of a fixed focal-plane point, i.e. it includes the annual aberration (Euclid barycentric velocity, ~20.5" x sin of the angle
to the apex), while the catalogue ALPHAPSF/DELTAPSF_J2000 positions (and Gaia) are astrometric.  Fitting
c0_e - c0_ref = -k R(q) ab_e + b over all exposures gives k = 0.996, rms residual 0.08".  Because Euclid's roll is Sun-locked and its
velocity is ~perpendicular to the Sun line, the aberration lands on an almost fixed fp axis with amplitude ~ 20.5" sin(beta): +20.6" at the
NEP, -16" to -19" in the southern fields, +14" in UMa II -> registration errors of ~39" and ~6" relative to the NEP-trained camera.

Fix
---
fp is a FIXED function of the pixel: the pixel base (ux, uy) (per-quadrant static cubic of the detector x, y) mapped by ONE reference
affine A_ref, the median of A_e over NEP camera-reference exposures (the frame the camera and the static map were trained in):

    fp_pixel = A_ref . [1, ux/U0, uy/U0]

which does not depend on the header RA/DEC, the pointing or the exposure's own sky solution.  The astrometric output positions are NOT
changed by this module (the exposure's own linearised base keeps mapping pixels to the sky); only the camera-feature coordinates are.

Units: mas for the affine output before division by U0 (= 1.5e6 mas = 1500"); fp returned in U0 units, as the camera model expects.
"""
import json
import hashlib
import numpy as np

U0 = 1.5e6                                                                     # mas, the camera model's fp unit (1500")
MON = [(i, j) for d in range(4) for i in range(d + 1) for j in [d - i]]        # pixel-base monomials (= pix_base.MON), degree <= 3


def mons(x, y):
    """pixel-base monomials of quadrant pixel (x, y) (identical normalisation to pix_base.mons)."""
    X, Y = (np.asarray(x, float) - 1024.5) / 1024.0, (np.asarray(y, float) - 1033.5) / 1033.0
    return np.stack([X ** i * Y ** j for i, j in MON], 1)


def load_pixel_base(path):
    """(144, 2, 10) per-quadrant static base coefficients S of a pix_base json (monomial list checked)."""
    B = json.load(open(path))
    if [list(m) for m in B['mon']] != [list(m) for m in MON]:
        raise ValueError(f'{path}: pixel-base monomial list differs from euclid_fp.MON')
    S = np.asarray(B['S'], float)
    if S.shape != (144, 2, len(MON)):
        raise ValueError(f'{path}: S shape {S.shape}')
    return S


def base_coords(x, y, quad, S):
    """pixel base (ux, uy) in mas of detections at quadrant pixel (x, y) on quadrant index quad (HDU order 0..143)."""
    quad = np.asarray(quad, np.int64)
    Mo = mons(x, y)
    return np.einsum('nk,nk->n', Mo, S[quad, 0]), np.einsum('nk,nk->n', Mo, S[quad, 1])


def gnomonic(ra, dec, ra0, de0):
    """gnomonic offsets (mas) of (ra, dec) about (ra0, de0) (= pix_base.gn)."""
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, de0))
    cc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cc
    return np.degrees(xi) * 3.6e6, np.degrees(eta) * 3.6e6


def exposure_affine(ux, uy, ra, dec, ra0, de0, q, ok=None):
    """LEGACY per-exposure linearisation A_e (2 x 3, mas): base [1, ux/U0, uy/U0] -> R(q) gn(ra, dec; ra0, de0) (fp frame), least squares
    over rows ok (as euclid_apply_store_sm15b.Calibrator.unit).  Returns A_e, rms (mas)."""
    ux, uy = np.asarray(ux, float), np.asarray(uy, float)
    ok = np.ones(len(ux), bool) if ok is None else np.asarray(ok, bool)
    px, py = gnomonic(ra, dec, ra0, de0); cq, sq = np.cos(q), np.sin(q)
    vx, vy = cq * px - sq * py, sq * px + cq * py
    B = np.c_[np.ones(len(ux)), ux / U0, uy / U0]
    cx = np.linalg.lstsq(B[ok], vx[ok], rcond=None)[0]; cy = np.linalg.lstsq(B[ok], vy[ok], rcond=None)[0]
    rms = float(np.sqrt(np.mean((B[ok] @ cx - vx[ok]) ** 2 + (B[ok] @ cy - vy[ok]) ** 2) / 2))
    return np.vstack([cx, cy]), rms


def fp_from_affine(ux, uy, A):
    """fp (U0 units) of base (ux, uy) under affine A (2 x 3, mas)."""
    B = np.c_[np.ones(len(ux)), np.asarray(ux, float) / U0, np.asarray(uy, float) / U0]
    return (B @ A[0]) / U0, (B @ A[1]) / U0


def fp_legacy(ux, uy, A_e):
    """the legacy (header-boresight) fp of an exposure with linearisation A_e."""
    return fp_from_affine(ux, uy, A_e)


class FPReference:
    """the NEP-calibrated pixel -> fp relation: one affine A_ref (2 x 3, mas) on the pixel base."""

    def __init__(self, A, meta=None):
        self.A = np.asarray(A, float).reshape(2, 3); self.meta = dict(meta or {})

    @classmethod
    def from_exposures(cls, affines, meta=None):
        """median (element-wise) of per-exposure legacy affines of camera-reference exposures."""
        Ar = np.median(np.stack([np.asarray(a, float).reshape(2, 3) for a in affines]), 0)
        return cls(Ar, meta)

    def fp(self, ux, uy):
        """fp (U0 units) of the pixel base -- independent of any header RA/DEC."""
        return fp_from_affine(ux, uy, self.A)

    def fp_pixels(self, x, y, quad, S):
        return self.fp(*base_coords(x, y, quad, S))

    def offset_arcsec(self, A_e, ux=0.0, uy=0.0):
        """legacy minus pixel fp at base point (ux, uy), arcsec: the registration error of exposure A_e."""
        a = fp_from_affine(np.atleast_1d(ux), np.atleast_1d(uy), np.asarray(A_e, float).reshape(2, 3))
        b = self.fp(np.atleast_1d(ux), np.atleast_1d(uy))
        return float((a[0] - b[0])[0] * U0 / 1e3), float((a[1] - b[1])[0] * U0 / 1e3)

    def to_json(self, path, pixel_base_path=None):
        d = dict(A_mas=self.A.tolist(), U0_mas=U0, meta=self.meta, kind='euclid_fp.FPReference')
        if pixel_base_path is not None:
            d['pixel_base'] = str(pixel_base_path); d['pixel_base_sha256'] = hashlib.sha256(open(pixel_base_path, 'rb').read()).hexdigest()
        json.dump(d, open(path, 'w'), indent=1)

    @classmethod
    def from_json(cls, path, pixel_base_path=None):
        d = json.load(open(path))
        if d.get('kind') != 'euclid_fp.FPReference' or float(d['U0_mas']) != U0:
            raise ValueError(f'{path}: not an FPReference with U0 = {U0}')
        if pixel_base_path is not None and 'pixel_base_sha256' in d:
            sha = hashlib.sha256(open(pixel_base_path, 'rb').read()).hexdigest()
            if sha != d['pixel_base_sha256']:
                raise ValueError(f'{path}: built on a different pixel base ({d["pixel_base"]}) than {pixel_base_path}')
        return cls(d['A_mas'], d.get('meta'))
