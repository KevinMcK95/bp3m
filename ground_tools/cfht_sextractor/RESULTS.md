# CFHT MegaCam SExtractor + PSFEx prototype: validation results (2026-10-14)

All numbers come from the tables in `validation/` and are reproduced by the scripts in `scripts/`:
* `val_depth.py` -> `depth.csv`
* `val_pulls.py` -> `pulls_pairs.csv`, `pulls_gaia.csv`
* `val_stargal.py` -> `stargal.csv`
* `val_psf_runtime.py` -> `psf_runtime.csv`

Figures are `validation/fig_*.png`. The catalogues were made with the configs in `config/` and
`PSF_SAMPLING=1.0` (native pixels). The recipe default is now auto sampling; see section 6.

## 0. Data (22 frames, 6.9 GB, all public at CADC)

| group | frames | programme | band x exposure | epoch | role |
|---|---|---|---|---|---|
| And XII, Ibata survey | 810404-06p, 810410-12p | 05BF48 (Ibata) | g 3x289 s, i 3x289 s | 2005.67 (MJD 53618) | same-night dithers: pulls |
| And XIV, PAndAS | 1235141-42p, 1235325-26p | 10BP02 (McConnachie) | g 2x450 s, i 2x450 s | 2010.68 | pulls, dwarf RGB star/galaxy test |
| And XII, CFIS-r | 2161592p, 2161757p | 17AP99 (UNIONS) | r 133/149 s | 2017.58 | same-exposure comparison with the UNIONS photcal catalogue |
| Draco, CFIS-r | 2489254p, 2603473p | 20A/21A CFIS | r 176/141 s | 2020.38, 2021.26 | UNIONS comparison; HST field |
| GD-1 (phi1 -39.5, phi2 -0.25) | 884944-45p, 1926609p, 2366519p | 06BO04 (Wilkinson), 16AC03 (de Boer), 18BP99 (CFIS) | i 2x200 s, g 50 s, r 103 s | 2006.97, 2016.34, 2019.02 | three epochs, 12 yr |
| CFHTLS-Wide W3 (w3.-1+3) | 845491-92p, 982190p, 2086284p | 06AL02, 08AL05 (CFHTLS), 17AP30 (CFIS) | i 3x615 s, r 167 s | 2006.34, 2008.28, 2017.22 | CFHTLS legacy; 11 yr baseline |

Data rights: every frame used has a `Plane.dataRelease` date in the past, so all are public and need no login.
* Ibata 05BF48: public from 2007-02.
* PAndAS 10BP02: public from 2011.
* CFHTLS: public from 2007-2009.
* CFIS/UNIONS r frames from 2017-2021: public at CADC from 2023-08-01.
* 25AP33 CFIS frames: public from 2026-08-31.

Every CFIS/UNIONS plane in the GD-1 and W3 queries is public, so UNIONS individual frames become public about
two years after observation. Still proprietary: 25BF23 (Martin; Lacerta I / Cas III; until 2027-02-28) and
25BH19 (Meech). The UNIONS `photcal` catalogues in `CFHT/UNIONS/cat_files/` are local collaboration products.
They were read for comparison only and not copied.

Local UNIONS holdings: 21,200 CFIS-r `*.photcal.cat` catalogues (58 GB) plus the Gaia cross-match products.
There are no UNIONS images on disk.

## 1. Depth vs the UNIONS photcal catalogue (same exposures, 6 CFIS-r frames)

The UNIONS photcal catalogues keep only sources with S/N above about 10 (max MAGERR_PHOT 0.08-0.12). Our zero
point agrees with the photcal scale to 0.01-0.05 mag (Elixir PHOT_C).

| frame | N ours (clean) | N UNIONS | ratio | UNIONS 99th-pct mag | UNIONS turnover | ours 10σ (AUTO) | ours 5σ AUTO | ours 5σ PSF | ours turnover |
|---|---|---|---|---|---|---|---|---|---|
| 2161592p | 75.7k | 28.7k | 2.63 | 23.48 | 22.62 | 23.48 | 24.35 | 24.79 | 23.92 |
| 2161757p | 68.0k | 26.5k | 2.56 | 23.47 | 22.38 | 23.43 | 24.29 | 24.62 | 23.89 |
| 2489254p (Draco) | 106.5k | 35.2k | 3.03 | 23.48 | 22.62 | 23.42 | 24.33 | 24.66 | 23.92 |
| 2603473p (Draco) | 107.0k | 34.2k | 3.13 | 23.45 | 22.62 | 23.41 | 24.34 | 24.68 | 23.92 |
| 2366519p (GD-1) | 84.6k | 25.7k | 3.29 | 23.53 | 22.88 | 23.43 | 24.40 | 24.97 | 23.93 |
| 2086284p (W3) | 76.4k | 24.9k | 3.07 | 23.58 | 22.38 | 23.34 | 24.35 | 24.64 | 23.92 |

* **Depth gain:**
  * 2.6-3.3x more sources per exposure;
  * the counts turnover moves +1.0-1.5 mag fainter;
  * our 5σ limit is 0.8-0.9 mag (MAG_AUTO) or 1.1-1.4 mag (MAG_PSF) fainter than the faintest UNIONS entries.

  Our 10σ limit equals the UNIONS cut, confirming that UNIONS is a S/N~10 catalogue of the same data.
* **Recovery:** 96-98 % of UNIONS photcal sources are recovered within 1".
* **Other frames (5σ MAG_AUTO / MAG_PSF):**

  | frames | 5σ MAG_AUTO / MAG_PSF |
  |---|---|
  | Ibata 289 s | g 25.1 / 25.5, i 24.1 / 24.6 |
  | PAndAS 450 s | g 25.5 / 26.1, i 24.4 / 24.5 |
  | GD-1 06BO04 i 200 s | 23.9 / 24.2 |
  | de Boer g 50 s | 24.0 / 24.3 |
  | W3 i 615 s | 24.5 / 24.3 |

  In the i-band 450-615 s frames MAG_PSF is no deeper than MAG_AUTO, probably because of fringing and residual
  background structure.

Figure: `fig_depth_vs_unions.png`.

## 2. Raw error pulls (quoted SExtractor covariances, no correction applied)

**Repeat pairs.** For each pair of CCDs, a 2nd-order polynomial maps frame B's pixels onto frame A's, fitted
on S/N>30 point sources. All sources are then re-matched within 1.5 px. The residual is whitened with
C_A + J C_B Jᵀ, using the full 2x2 pixel covariances including ERRXY. "z" is the whitened component,
σ is 1.4826·MAD, and the sample is point sources with FLAGS=0. The res_rms column is the per-axis scatter of
the A−B difference.

Robust σ of the pull, (z1+z2)/2, by MAG_AUTO bin (bin start):

| pair | method | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| 810410-11 (i, Ibata) | WIN | 3.26 | 2.14 | 1.35 | 1.01 | 0.91 | 0.88 | 0.92 | 0.98 |
| | PSF | 4.53 | 2.63 | 1.52 | 1.08 | 0.90 | 0.85 | 0.89 | 0.94 |
| 810404-05 (g, Ibata) | WIN | 4.83 | 3.08 | 2.16 | 1.41 | 1.08 | 0.92 | 0.89 | 0.94 |
| | PSF | 6.71 | 4.67 | 2.92 | 1.70 | 1.12 | 0.93 | 0.89 | 0.93 |
| 1235325-26 (i, PAndAS) | WIN | 4.50 | 2.72 | 1.69 | 1.16 | 0.96 | 0.98 | 0.99 | 1.09 |
| | PSF | 6.26 | 3.53 | 1.94 | 1.26 | 0.98 | 0.97 | 1.01 | 1.03 |
| 884944-45 (i, GD-1) | WIN | 3.70 | 2.29 | 1.44 | 1.07 | 0.91 | 0.86 | 0.98 | 1.18 |
| | PSF | 5.33 | 3.18 | 1.59 | 1.13 | 0.90 | 0.91 | 1.00 | 1.07 |
| 845491-92 (i, W3) | WIN | 4.95 | 2.81 | 1.66 | 1.16 | 1.03 | 1.01 | 1.08 | 1.21 |
| | PSF | 6.09 | 3.56 | 1.90 | 1.23 | 1.04 | 1.02 | 1.09 | 1.04 |
| 2161592-757 (r, CFIS, 1 day, 0.4° offset) | WIN | 4.69 | 2.95 | 1.83 | 1.15 | 1.01 | 0.85 | 0.92 | 1.04 |
| | PSF | 5.81 | 4.05 | 1.86 | 1.27 | 1.05 | 0.87 | 0.89 | 0.94 |

* **Means:** pull means μ are within ±0.08 for every bin fainter than 19. The bright-end exceptions (|μ| up to 1-2)
  are in the large-offset CFIS pair and come from residual differential distortion of the 2nd-order map.
* **Faint sources (21-23):** σ(z) is 0.84-1.12, mean 0.95 (WIN) and 0.96 (PSF), so the quoted covariances are
  correct to about ±10 %, slightly conservative.
* **Bright sources:** the scatter of the A−B difference flattens at 1.9-4.9 mas (WIN) and 2.1-4.9 mas (PSF).
  That is about 1.4-3.5 mas per exposure, which SExtractor does not include (its bright-star errors are
  0.4-0.7 mas). Pulls therefore rise to 3-6 at mag 17. This floor is what the collaborators' correction recipe
  must add.
* **WIN vs PSF:** WIN is at least as good as PSF at every magnitude, and better by 10-30 % at the bright end.

**Gaia DR3 at epoch.** Gaia 5p/6p stars with RUWE<1.4 and excess-noise significance<2 are propagated to the
frame epoch with full covariance (no parallax term). The comparison uses the CFHT world covariances
(ERR*WIN/PSF_WORLD, deg² -> mas²), transformed by the fit Jacobian.
* **Per-CCD affine fit:** residuals are 110-145 mas rms at all magnitudes. The Elixir header WCS has no
  distortion terms, and MegaCam distortion within a CCD is far from affine, so pulls are 18-430: an affine fit is
  not enough.
* **Per-CCD cubic fit** (the useful test). Median over frames of σ(z):

  | method | 16 | 17 | 18 | 19 | 20 | 21 | 22 |
  |---|---|---|---|---|---|---|---|
  | WIN | 6.1 | 4.1 | 2.8 | 1.9 | 1.24 | 1.08 | 1.12 |
  | PSF | 8.3 | 4.8 | 3.2 | 2.0 | 1.28 | 1.07 | 1.09 |

  The residual floor is 3.0-3.8 mas rms. It includes Gaia's propagated error (11-20 yr from 2016) and the
  ~2-3 mas per-exposure CFHT floor. At the faint end, the Ibata/PAndAS/GD-1/W3 i frames give σ(z)=0.8-1.0 at
  i≈20, consistent with the pair test.
* **Header WCS:** the Elixir headers of the 2010 PAndAS and 2006/2008 CFHTLS frames are off by 10-15" with
  rotation/scale errors, so matching needs a coarse offset search first (`val_common.gaia_match`).

Figures: `fig_pulls_pairs.png`, `fig_pulls_gaia_cubic.png`, `fig_pulls_gaia_affine.png`.

## 3. Star/galaxy separation (`fig_stargal.png`, `stargal.csv`)

* **Gaia stars** (5p/6p, RUWE<1.4, matched within 0.5"), at mag 17-21 across all 6 test frames:
  * point-like under the strict rule `SPREAD_MODEL + 2·SPREADERR_MODEL < 0.005`: 98.5-100 %;
  * CLASS_STAR>0.5: 99-100 %.
* **Probable galaxies** (no Gaia source within 1.5", MAG_AUTO 16-20.5), classified point-like:
  * 18-20 mag: 0-1.3 % (CLASS_STAR: 0.5-2 %);
  * 20-20.5 mag: 6-25 %, where Gaia is incomplete and the sample contains real stars.
* **Point-like fraction among all sources:**
  * the SPREAD_MODEL stellar locus stays separate to about 23 (r/i) and merges with galaxies by 24;
  * strict rule: 22-50 % of all sources point-like at 21-24 mag;
  * loose rule (`SPREAD_MODEL − 2·SPREADERR < 0.003`, star-retaining): 70-99 % at 23-24, so at the faint end
    the classification is mostly uncertainty-driven.
* **Dwarf RGB, And XIV** (PAndAS i, g−i 0.6-2.0, r<2 r_h, background-subtracted): excess members are
  35 / 103 / 163 at i = 21 / 22 / 23. Of these:
  * strict rule: 53 % / 51 % / 28 % point-like;
  * loose rule: 58 % / 67 % / 86 % point-like.

  This is well below the Gaia-star rate at the same S/N. Unresolved, blended faint members probably raise
  SPREAD_MODEL in the dwarf body.
* **Dwarf RGB, And XII:** too faint and sparse; the excess is only about 10-20 stars per mag.
* **Recommendation:** for member selection in dwarfs, do not hard-cut on SPREAD_MODEL. Use it as a soft
  feature, with the loose rule at most.

## 4. PSF (PSFEx, per CCD; `fig_psf_fwhm.png`, `psf_runtime.csv`)

* **Seeing:** median frame FWHM 0.43-0.83".
* **Across the focal plane:** the FWHM varies by 10-26 % between CCDs (max−min over median), largest in the best
  seeing. See the maps for the pattern.
* **Within a CCD:** the PSFEx min-max FWHM range is only 0.02-0.04" (median per frame). A quadratic PSF per CCD
  is therefore enough.
* **Fit quality:** 48-213 PSF stars per CCD, fewest in the 50 s de Boer g frame. χ²/dof 1.03-1.09, mean
  ellipticity 0.01-0.06.

## 5. Runtime and size (12 single-thread CCD jobs, shared server at load ~165/152 cores)

| per frame | min | median | max |
|---|---|---|---|
| wall time (12 jobs) | 2.9 min | 6.7 min | 14.4 min |
| CPU (≈12 x CCD-phase wall) | 25 min | 70 min | 160 min |
| objects | 30.8k | 93k | 165k |
| catalogue (FITS_LDAC) | 14 MB | 38 MB | 65 MB |
| PSF file | 0.73 MB (36 CCDs) / 0.81 MB (40 CCDs) | | |

* **Where the time goes:** prep about 0.5 min per frame. Pass 2 is 95 % of the CPU, and almost all of that is
  model fitting: on one PAndAS CCD, no model columns took 8 s, PSF fit only 114 s, SPREAD_MODEL only 144 s. CPU
  scales with the object count.
* **Catalogue size:** about 406 bytes per object. **RAM:** about 0.25-0.3 GB per CCD job, under 4 GB for 12 jobs.
* **Archive extrapolation** (CADC count, 2026-10-14). MegaPrime calibrated science planes:
  * g/r/i/gri: about 214k (r 93k, g 48k, i 35k, gri 38k);
  * all bands (adding u 62k, z 13k, CaHK 20k, narrow-band): about 337k;
  * CFIS/UNIONS programmes: 39k.

  At ~1 CPU-h and ~39 MB per frame:

  | sample | CPU | catalogues | downloads (transient) |
  |---|---|---|---|
  | g/r/i | ≈2.1x10^5 CPU-h | ≈8.3 TB (+0.17 TB PSFs) | ≈66 TB |
  | whole archive | ≈3.4x10^5 CPU-h | ≈13 TB | |
  | UNIONS alone | ≈4x10^4 CPU-h | ≈1.5 TB | |

  Gzip, or dropping the X_IMAGE / ISOAREA / KRON-type reference columns, would cut the catalogue volume by about 2x.

## 6. PSF sampling A/B (And XIV i pair, 0.44" seeing, the most undersampled case)

PSFEx auto sampling (0.6 px steps) vs native pixels:
* WIN pulls: identical, as expected.
* PSF-centroid A−B scatter at i=17-19: 2.9 / 3.2 / 3.7 mas (auto) vs 3.1 / 3.4 / 3.9 mas (native), 5-8 % better.
* Faint pulls: unchanged.
* CPU per CCD: no difference (pass 2: 151 / 128 s auto vs 159 / 132 s native on two CCDs).

The recipe default is therefore PSF auto sampling (`PSF_SAMPLING 0.0` in `psfex.psfex`). Set
`PSF_SAMPLING=1.0` to reproduce these prototype catalogues. Tables: `pulls_pairs_AB_samp{0,1}.csv`.
