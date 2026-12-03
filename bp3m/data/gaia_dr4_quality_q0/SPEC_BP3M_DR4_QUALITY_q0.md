# Gaia DR4 "good star" selection for BP3M: preliminary spec q0

Written 2026-12-03 by the Gaia-only pop_fit session, at the user's request. Status: **preliminary**. It is the
selection the DR4 pop fits use today (cuts approved by the user 12-02) plus the recentred C* work of 12-03. It will be
re-issued when the DR4 systematics model is pinned (expected about Dec 6-7) and after pass-1 pop fits.

Directory: `/bootes_raid6/users/kmckinnon/bp3m/pop_fit_review/dr4_online/bp3m_quality_dr4_1203/`

| File | Purpose |
|---|---|
| `gaia_dr4_quality.py` | standalone numpy module, `quality_dr4(cols, is_qso=None, cstar_nsigma=5.0)` |
| `cstar_recentred_v4.json` | C* calibration tables read by the module |
| `test_table_q0.parquet` | 34,257 real DR4 rows (Leo I 0.30 deg, NGC 6121 0.08 deg, a high-latitude 1 deg cone with 393 CRF4 quasars), inputs + `exp_*` expected outputs |
| `test_quality.py` | recomputes the expected outputs; exits non-zero on any mismatch |
| `build_test_table.py` | how the test table was made (local DR4 mirror) |
| `SHA256SUMS` | hashes of the files above |

## 1. Columns and formula

Inputs (DR4 names): `astro_pipeline, astrometric_params, quality_flag, visibility_periods_used,
astrometric_sigma5d_max, astrometric_gof_al, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude` (AllSourceAstrometry);
`phot_g_mean_mag, bp_rp, phot_g_mean_flux, phot_bp_mean_flux, phot_rp_mean_flux` (AllSourcePhotometry);
`non_single_star` (AllSourceFlags); `phot_proc_flag, classprob_dsc_combmod_galaxy` (GaiaSource; never take astrometry
from GaiaSource). **No RUWE.** n10 is not an input of q0.

Row type `sol`:
- `full`: `astro_pipeline = 3 & astrometric_params = 95 & quality_flag = 0`.
- `2p`: `astro_pipeline = 3 & astrometric_params = 3 & quality_flag = 0`.
- `2p_flagged`: `astro_pipeline = 3 & astrometric_params = 3 & quality_flag != 0`.
- `none`: everything else (other pipelines; full solutions with `quality_flag != 0`, which are duplicate losers).

Star rule on `full` rows (`astrom_ok`), every threshold from `APPROVED_dr4_cuts_1202.json`:
1. Hernandez+26 Eq. 44: `visibility_periods_used >= 9` and `astrometric_sigma5d_max < 1.2 * gamma4(G)`,
   `gamma4 = min(10^(0.2 max(6 - G, 0, G - 18)), 10)`.
2. `astrometric_gof_al <= 3`.
3. `ipd_frac_multi_peak <= 10`.
4. `non_single_star` has none of bits 1, 2, 4 (bit 8 is not a cut).
5. `classprob_dsc_combmod_galaxy <= 0.5`.
A missing value never fails cuts 2-5; cut 1 needs finite inputs.

Photometric class and C*:
- `phot_class`: P = `phot_proc_flag` bit 1 set (values 6, 7), S = 4, O = anything else or missing.
- `z_cstar = ((F_BP + F_RP)/F_G - f(BP-RP) - delta_k(BP-RP) - gamma_k(G)) / sigma_k(G)`, then `(z - mu_cell)/sd_cell`,
  with per-class tables (k = P, S, O). NaN = not evaluated (missing flux, colour outside [-0.6, 4.5], G outside
  [6, 21], or a class/G/colour cell with fewer than 300 calibration stars).

## 2. Thresholds

`|z_cstar| <= 5`, one threshold for all G and colours (the G and colour dependence is inside z). 3 is the stricter
option; the pop fit used 3 sigma on an older locus in pass 0.

## 3. How to use each output

| Output | Meaning | Use |
|---|---|---|
| `ref_ok` = `2p` or `astrom_ok` | Gaia reference eligibility | replaces every "RUWE <= 1.4 trust" rule; hard exclusion of the rest from Gaia priors |
| `astrom_ok` | full solution passing the star (or quasar) rule | rows whose PM / parallax may be used |
| `clean` = `astrom_ok` & not quasar & class P & not (C* evaluated and failed) | calibration grade | replaces `clean_label` and calibrator selections (GDC, Euclid) |
| `colour_ok` | Gaia colour / flux usable | False means: do not use Gaia colour or magnitude features for this star. It does **not** remove the astrometry |
| `phot_class`, `z_cstar` | carry through to outputs | planned inputs of the DR4 Gaia error model (user 12-03); no error inflation on the BP3M side |

- 2p rows: always `ref_ok`, never `clean` (clean is defined for full solutions). No astrometric cut is applied to them:
  none has been tested on 2p rows. Only 44% of 2p rows in the test cones have a colour, so C* is mostly not evaluated.
- `2p_flagged` rows are **not** `ref_ok` in q0. In the test cones they are 10,841 rows at G about 21-22, median 1
  visibility period, almost never in GaiaSource. Whether "2p always kept" includes them is the user's decision.
- 6p: DR4 has no 5p/6p split. Every full solution carries a colour prior, so there is one rule for `full`.

## 4. Quasars

Sources used as quasars (`is_qso`: Gaia-CRF4 or a vetted list) get: `full` row, `ipd_gof_harmonic_amplitude < 0.2`,
`astrometric_gof_al < 3`. No Eq. 44, no stellar C*: 22% of the CRF4 quasars in the test table would fail the stellar
5 sigma C* cut. Quasars are never `clean`.

## 5. DR3

Not decided. Recommendation from this session: DR3 keeps its frozen definition, because these thresholds were set on
DR4 columns that are rescaled or absent in DR3. The user decides.

## 6. Yields in the test cones (full solutions, non-quasars)

| Field | G | n | `astrom_ok` | `clean` | RUWE <= 1.4 (for reference only) |
|---|---|---|---|---|---|
| Leo I | < 17 | 190 | 0.81 | 0.78 | 0.92 |
| Leo I | 17-19 | 301 | 0.91 | 0.86 | 0.98 |
| Leo I | 19-20 | 750 | 0.95 | 0.84 | 0.99 |
| Leo I | 20-21.5 | 1,965 | 0.78 | 0.64 | 0.96 |
| NGC 6121 | < 17 | 3,096 | 0.50 | 0.17 | 0.81 |
| NGC 6121 | 17-19 | 7,039 | 0.57 | 0.17 | 0.89 |
| NGC 6121 | 19-20 | 2,944 | 0.74 | 0.13 | 0.94 |
| NGC 6121 | 20-21.5 | 2,554 | 0.66 | 0.09 | 0.94 |

- No `clean` star has RUWE > 1.4 in any bin, so q0 is stricter than the DR3-style rule everywhere.
- In NGC 6121 only 20% of full solutions are primaries (54% secondaries, 26% other), and 29% have `gof_al > 3`.
  `clean` therefore keeps 9-17% of a crowded cluster. This is the main practical cost for GDC calibrators.
- Evidence behind "primaries only" for `clean` (20,383 pass-0 members, P > 0.9, G 19.5-21): primaries within 3 sigma
  have PM pull sd 0.92 / 0.95 and 1.4% outliers; secondaries 1.06 / 1.06 and 4.2%. The effect is confounded with
  crowding (median n10 of 3 vs 16). A looser calibration tier (`astrom_ok` and C* not failed, any class) is the
  obvious alternative; the use / don't-use secondaries pop-fit test is scheduled after pass 1.

## 7. Known limits

- C* is weakest for bright very blue stars and at 0.1 < BP-RP < 0.3; faint blue stars in M33 / NGC 300 sit 0.6-1.3
  sigma high.
- `gof_al <= 3` was approved as the excess-noise replacement for the pop fit and has not been tuned for BP3M.
- Class O is poorly calibrated (10,701 calibration stars); most O stars are "not evaluated".
