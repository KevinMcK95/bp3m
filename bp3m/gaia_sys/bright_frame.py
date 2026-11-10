"""Gaia EDR3/DR3 bright-frame (G < 13) proper-motion correction of Cantat-Gaudin & Brandt (2021): the real4c kernel's calibration
inputs carry it (JSON key 'bright_frame'), so every real4c table applies it to G < 13 stars (gaia_corrected).
Vendored VERBATIM from the pop_fit session: pop_fit_review/prod_r5/src/data.py (frozen r5 snapshot)
sha256 92bafa1f77092318437e9f18acdbb02d51605167c367a8b459687fed9611bcaa (copied 2026-11-07): the _CGB21 table and
bright_frame_delta(); pop_fit applies it as pm_ICRF = pm_DR3 - delta, last (after the 6p conditioning and quality cuts).
Re-vendor, never edit."""
import numpy as np


# Cantat-Gaudin & Brandt 2021 (A&A 649, A124) Table 1: spin (µas/yr) of the Gaia EDR3/DR3 bright (G < 13) reference frame,
# rows (G_min, G_max, omega_X, omega_Y, omega_Z); transcribed from arXiv:2103.07432v1, checked against their Appendix A function.
_CGB21 = np.array([[0.0, 9.0, 18.4, 33.8, -11.3], [9.0, 9.5, 14.0, 30.7, -19.4], [9.5, 10.0, 12.8, 31.4, -11.8],
                   [10.0, 10.5, 13.6, 35.7, -10.5], [10.5, 11.0, 16.2, 50.0, 2.1], [11.0, 11.5, 19.4, 59.9, 0.2],
                   [11.5, 11.75, 21.8, 64.2, 1.0], [11.75, 12.0, 17.7, 65.6, -1.9], [12.0, 12.25, 21.3, 74.8, 2.1],
                   [12.25, 12.5, 25.7, 73.6, 1.0], [12.5, 12.75, 27.3, 76.6, 0.5], [12.75, 13.0, 34.9, 68.9, -2.9]])


def bright_frame_delta(ra, dec, g):
    """CG&B 2021 Eq. 5: (DR3 - ICRF) proper-motion offset (mas/yr) of each source; zero for G >= 13 or non-finite G."""
    g = np.asarray(g, float); w = np.zeros((len(g), 3))
    for gmin, gmax, wx, wy, wz in _CGB21:
        s = (g >= gmin) & (g < gmax); w[s] = (wx, wy, wz)
    a = np.radians(np.asarray(ra, float)); d = np.radians(np.asarray(dec, float))
    dra = -np.sin(d) * np.cos(a) * w[:, 0] - np.sin(d) * np.sin(a) * w[:, 1] + np.cos(d) * w[:, 2]
    dde = np.sin(a) * w[:, 0] - np.cos(a) * w[:, 1]
    return dra / 1e3, dde / 1e3
