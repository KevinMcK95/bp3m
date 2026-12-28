"""12-23 (audit split-half finding SH-1): a star whose HST detections disagree with each other is not trusted.

ok_star tests agreement with the Gaia prior only; for a Gaia two-parameter star that is a position test, so a star matched to the
wrong HST source in some images, a blend or a galaxy passed with a small stated error (Leo I: 25 of 1,349 stars with reduced chi2 > 3,
18 of them ok_star).  The rule and its numbers were fixed by the audit session (sixth review, item 2; checked by it on Leo I and
M71), not chosen here:

    hst_misfit = n_det_chi2 >= 3  and  chi2_hst_red > 3  and  P(chi2 > chi2_hst | dof = max(2 n_det_chi2 - 5, 1)) < 1e-6

It is its own column; ok_star and the star's values are unchanged and no star is removed.  Population fits bar flagged stars from
membership and from per-star summaries."""
from __future__ import annotations
import numpy as np

MIN_DET = 3
RED_CHI2 = 3.0
P_VALUE = 1e-6
N_PAR = 5
COLUMN = 'hst_misfit'


def hst_misfit(chi2_hst, n_det) -> np.ndarray:
    from scipy.stats import chi2 as _chi2
    c = np.asarray(chi2_hst, float); n = np.asarray(n_det, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        red = np.where(n > 0, c / (2 * n), np.nan)
        p = _chi2.sf(c, np.maximum(2 * n - N_PAR, 1))
    return np.asarray((n >= MIN_DET) & (red > RED_CHI2) & (p < P_VALUE), bool)       # NaN chi2 -> not flagged (no test possible)


FAIL_COLUMN = 'hst_chi2_fail'
FAIL_RED_CHI2 = 10.0      # the audit's T3 mark: no ok_star star with chi2_hst_red above this


def hst_chi2_fail(chi2_hst, n_det) -> np.ndarray:
    """Test T3 (opt-in BP3M_ASTROM_TEST3=1): the star's HST detections are unacceptable AFTER the residual test had its chance to remove
    single bad ones: hst_misfit, or chi2 per degree of freedom of the detections above FAIL_RED_CHI2.  Such a star gets ok_star False
    and the Gaia prior as its result."""
    c = np.asarray(chi2_hst, float); n = np.asarray(n_det, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        red = np.where(n > 0, c / (2 * n), np.nan)
    return hst_misfit(c, n) | np.asarray(red > FAIL_RED_CHI2, bool)


def of_table(t) -> np.ndarray:
    """The flag of every row of a stellar_astrometry table: its `hst_misfit` column, else the same rule from chi2_hst and n_det_chi2
    (tables written before 12-23).  A table with neither is an error: the caller must not treat every star as tested."""
    if COLUMN in t.columns:
        return t[COLUMN].astype(bool).to_numpy()
    if {'chi2_hst', 'n_det_chi2'}.issubset(t.columns):
        return hst_misfit(t['chi2_hst'].to_numpy(float), t['n_det_chi2'].to_numpy(float))
    raise KeyError("stellar_astrometry table has neither 'hst_misfit' nor chi2_hst/n_det_chi2: the HST misfit flag cannot be formed")


def ids_of_file(path) -> np.ndarray:
    """Gaia ids (> 0) of the flagged stars of a stellar_astrometry.csv."""
    import pandas as pd
    t = pd.read_csv(path, usecols=lambda c: c in ('Gaia_id', COLUMN, 'chi2_hst', 'n_det_chi2'), dtype={'Gaia_id': np.int64})
    g = t['Gaia_id'].to_numpy(np.int64)[of_table(t)]
    return np.unique(g[g > 0])


# ── Support of an image fit (audit OR-1; user decision 2026-12-23) ───────────────────────────────────────────────────────────
# A six-parameter image fit needs 3 alignment stars; with fewer the result is mostly its prior.  Such fits are still made and
# kept (user: "attempting to fit all images, even the prior dominated ones"), but they are labelled so that no reader takes
# "fitted" to mean "measured".
MIN_ALIGN_6P = 3          # below this: 'prior_dominated' (user: "fewer than 3 stars is effectively failed for a 6p fit")
THIN_ALIGN = 6            # below this: 'thin'
SUPPORT_COLUMN = 'fit_support'


def fit_support(n_align) -> str:
    """'no_stars' (0 alignment stars: the result IS the prior; audit ninth review), 'prior_dominated' (1-2), 'thin' (3-5)
    or 'ok'."""
    n = int(n_align)
    return 'no_stars' if n <= 0 else 'prior_dominated' if n < MIN_ALIGN_6P else ('thin' if n < THIN_ALIGN else 'ok')


def support_of_table(t) -> np.ndarray:
    """fit_support per row of an image_transformations table; recomputed from n_stars_alignment when the column is absent
    (tables written before 2026-12-23)."""
    if SUPPORT_COLUMN in t.columns:
        return t[SUPPORT_COLUMN].astype(str).to_numpy()
    return np.array([fit_support(n) for n in t['n_stars_alignment']], dtype=object)


def n_detections_used(table):
    """12-27 (audit review 235 item 3): detections used over EVERY telescope, per star.  `n_images_used` when the table has it
    (a run with a non-HST telescope: there `n_hst_used` is HST alone, and 'n_hst_used > 0' would drop stars seen only by
    Euclid / JWST / ground); else `n_hst_used` (HST-only tables, and joint tables written before 12-27, where that column
    is the total under its historical name)."""
    if 'n_images_used' in table.columns:
        return table['n_images_used']
    return table['n_hst_used']


def n_hst_detections(table):
    """12-27 (audit reviews 235, 236): HST detections used, per star.  A joint table written before 12-27 counts the detections of
    EVERY telescope in `n_hst_used` and has no `n_images_used`: 'seen by HST' cannot be read from it, so that is an error."""
    if 'n_images_used' not in table.columns:
        other = [c for c in table.columns if str(c).endswith('_tier')]
        if other:
            raise ValueError(f"n_hst_used counts every telescope in this joint table ({other[0]} present, no n_images_used; written before "
                             f"2026-12-27): the number of HST detections is not in it")
    return table['n_hst_used']
