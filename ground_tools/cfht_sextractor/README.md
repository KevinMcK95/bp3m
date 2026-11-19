# CFHT MegaCam single-frame catalogues with SExtractor + PSFEx: command outline for collaborators

This is a prototype recipe for running the CFHT archive (PAndAS, the Ibata M31 survey, CFHTLS, UNIONS/CFIS, PI
programmes) through one fixed set of commands. Each Elixir-processed MegaPrime exposure ("p" file) becomes one
catalogue with these columns:

* windowed and PSF-fitted centroids, each with its full 2x2 position covariance in both pixel and sky units;
* SPREAD_MODEL / CLASS_STAR star-galaxy information;
* PSF, AUTO and aperture photometry;
* SExtractor, weight and pixel-mask flags.

On the same exposures, detection goes about 1 mag deeper than the UNIONS `photcal` catalogues we use now: the
5σ limit is 0.8-1.4 mag fainter, with 2.6-3.3x more sources (see `RESULTS.md`).

Everything lives in `/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/`:

| path | contents |
|---|---|
| `config/` | SExtractor/PSFEx configs, parameter lists, filter kernel, `default.nnw` |
| `scripts/` | `run_frame.sh` (driver), `run_ccd.sh`, `prep_frame.py`, `frame_zp.py`, `psfex_fwhm.py`, `merge_ldac.py`, `download_cadc.sh`, `ldac.py` (reader), validation scripts `val_*.py` |
| `data/<group>/` | downloaded CADC frames (`*.fits.fz`), no code |
| `out/<group>/` | catalogues `<exp>.cat.ldac`, PSF models `<exp>.psf`, PSFEx diagnostics `<exp>.psfex.csv`, logs |
| `validation/` | validation tables (CSV), figures (PNG), Gaia DR3 caches |
| `RESULTS.md` | short validation summary (numbers quoted below) |

---------------------------------------------------------------------------------------------------------------------

## 1. Prerequisites

```bash
conda create -n sextr_cfht -c conda-forge astromatic-source-extractor astromatic-psfex \
      astropy numpy scipy pandas astroquery matplotlib pyvo
conda activate sextr_cfht
sex --version     # SExtractor 2.28.2 used here (any >= 2.25 has the *PSF/*WIN covariance columns)
psfex --version   # PSFEx 3.24.2
```

* The conda-forge builds link a single-threaded ATLAS, so `NTHREADS` has no effect: one `sex` process uses one
  core. The driver gets its parallelism by running CCDs as independent jobs (`xargs -P`).
* Each CCD job needs about 0.3 GB of RAM. Scratch space per frame in flight is about 2.5 GB (36-40
  uncompressed CCDs as science float32 + uint8 weight + int16 flag). Scratch is deleted when the frame finishes.

## 2. Getting frames (public data needs no login)

```bash
scripts/download_cadc.sh data/AndXII 810410p 810411p      # productIDs; resolved through the CADC datalink service
```

The script asks `https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID=ivo://cadc.nrc.ca/CFHT?<obs>/<obs>p`
for the file URL and downloads `<obs>p.fits.fz` (about 0.3 GB per frame, Rice-compressed MEF). To find frames,
query the CADC TAP service (`https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus`, tables `caom2.Observation` +
`caom2.Plane`) with `collection='CFHT' AND instrument_name='MegaPrime' AND calibrationLevel=2`. Check
`Plane.dataRelease` for public status. `scripts/query_gd1.py` is a worked example.

## 3. The command, for one frame

```bash
export PATH=$CONDA_PREFIX/bin:$PATH
scripts/run_frame.sh data/AndXII/810410p.fits.fz out/AndXII 12     # 12 CCDs in parallel
```

`run_frame.sh` runs the following steps. If you write your own scheduler, these are the exact commands:

```bash
# 0. unpack + per-CCD weight and flag maps; one set of files per CCD k (01..36 or 01..40)
python -I scripts/prep_frame.py 810410p.fits.fz work/ 12           # -> work/810410p_kk.{sci,wht,flg}.fits
ZP=$(python -I scripts/frame_zp.py work/810410p_01.sci.fits)       # PHOT_C + 2.5log10(EXPTIME) + PHOT_K (AIRMASS-1)

# per CCD (run_ccd.sh), from inside config/:
P=work/810410p_kk
# 1. pass 1: bright sources, FITS_LDAC with 35x35 VIGNETs for PSFEx
sex $P.sci.fits -c pass1_psfstars.sex -CATALOG_NAME $P.pass1.ldac \
    -WEIGHT_IMAGE $P.wht.fits -FLAG_IMAGE $P.flg.fits -MAG_ZEROPOINT $ZP
# 2. PSFEx: pixel-basis PSF, 2nd-order polynomial in (X_IMAGE, Y_IMAGE) over the CCD
psfex $P.pass1.ldac -c psfex.psfex -PSF_DIR work/ -XML_NAME $P.psfex.xml
SEE=$(python -I scripts/psfex_fwhm.py $P.psfex.xml)                 # PSFEx FWHM in arcsec, for CLASS_STAR
# 3. pass 2: faint detection + WIN and PSF centroids/covariances + SPREAD_MODEL + photometry
sex $P.sci.fits -c pass2_full.sex -CATALOG_NAME $P.cat.ldac -XML_NAME $P.pass2.xml \
    -WEIGHT_IMAGE $P.wht.fits -FLAG_IMAGE $P.flg.fits -PSF_NAME $P.pass1.psf \
    -SEEING_FWHM $SEE -MAG_ZEROPOINT $ZP

# 4. merge per-CCD catalogues into one multi-extension LDAC (EXT_NUMBER = CCD extension in the original MEF)
python -I scripts/merge_ldac.py work/ 810410p out/AndXII
```

For many frames, `scripts/run_batch.sh list.txt 12` takes a list of "`<group> <expnum>`" lines and processes the
frames one at a time, logging a timestamp, idx/n, the object count, timings and the success rate.

Read a catalogue in Python with `scripts/ldac.py`:
`from ldac import read_ldac; df = read_ldac('out/AndXII/810410p.cat.ldac')`. It flattens the vector columns
to `MAG_APER_0..4` and adds `ccd`. It is also plain FITS: HDU pairs `LDAC_IMHEAD` (full CCD header) +
`LDAC_OBJECTS`. For the SExtractor output used directly, `CATALOG_TYPE FITS_1.0` gives the same columns.

### Why per CCD rather than the whole MEF in one `sex` call?

SExtractor and PSFEx both handle MEFs natively, and the commands work unchanged on the MEF (that is how the first
test ran). Splitting by CCD changes three things:
* it makes the work parallel, since the binaries are single-threaded;
* a crash, or a bad CCD, costs one CCD instead of the whole frame;
* one CCD's scratch files are about 70 MB, not 3.5 GB.

The results are the same: PSFEx fits each extension separately in either mode.

---------------------------------------------------------------------------------------------------------------------

## 4. Configuration, parameter by parameter

### 4.1 `prep_frame.py` (weight and flag maps)

Elixir "p" frames carry no weight or mask extension. They are bias-subtracted and flat-fielded 16-bit images
(BZERO 32768) that keep the pre/overscan strips (`DATASEC = [33:2080,1:4612]` out of 2112x4644). The maps are
built per CCD:

| item | rule | why |
|---|---|---|
| weight = 0 | non-finite, exactly 0, outside `DATASEC`, or < median - 10 x robust sigma | removes overscan strips, Elixir-zeroed bad columns and dead columns. Gives FLAGS_WEIGHT |
| weight = 1 otherwise | relative weight (`WEIGHT_TYPE MAP_WEIGHT`, rescaled to the measured background noise) | photon noise from the sources is added through GAIN (`WEIGHT_GAIN Y`) |
| flag bit 1 | pixel >= 0.98 x `SATURATE` (per extension) | saturated core |
| flag bit 2 | within 3 px of a saturated pixel, or within +-40 px along the column (bleed trail) | catches bleeds and the wings of saturated stars that SExtractor's FLAGS=4 misses |
| flag bit 4 | weight = 0 pixel | |
| flag bit 8 | within 8 px of the DATASEC boundary | edge objects |

`IMAFLAGS_ISO` is the OR of these bits over each object's isophote. `NIMAFLAGS_ISO` counts the flagged pixels.

### 4.2 `pass1_psfstars.sex` (PSF star candidates)

| parameter | value | reason |
|---|---|---|
| CATALOG_TYPE | FITS_LDAC | the format PSFEx reads |
| PARAMETERS_NAME | pass1_psfstars.param | PSFEx inputs (VIGNET(35,35), FLUX_APER, FLUX_RADIUS, SNR_WIN, ELONGATION, FLAGS) + WIN positions |
| DETECT_THRESH / ANALYSIS_THRESH | 5.0 / 5.0 | only high-S/N objects are useful PSF stars; keeps the pass-1 file small |
| DETECT_MINAREA | 5 | |
| FILTER_NAME | gauss_3.0_7x7.conv | FWHM 3 px = 0.56"; see pass 2 |
| DEBLEND_NTHRESH / MINCONT | 32 / 0.005 | |
| PHOT_APERTURES | 16 | 3.0" diameter flux, PSFEx's normalisation flux (PHOTFLUX_KEY FLUX_APER(1)) |
| SATUR_KEY / GAIN_KEY | SATURATE / GAIN | read per extension from the header, so each CCD gets its own values. SATUR_LEVEL/GAIN are fallbacks only |
| WEIGHT_TYPE, FLAG_IMAGE | MAP_WEIGHT, flag map | as in 4.1 |
| BACK_SIZE / BACK_FILTERSIZE | 128 / 3 | 24" mesh. Fine enough to follow MegaCam scattered-light and amplifier-level background structure, coarse enough not to eat the wings of g~18 stars or small galaxies |
| BACKPHOTO_TYPE / THICK | LOCAL / 24 | local annulus background for photometry, robust to residual background structure |
| NTHREADS | 1 (set by the driver) | single-threaded build |

### 4.3 `psfex.psfex`

| parameter | value | reason |
|---|---|---|
| BASIS_TYPE | PIXEL_AUTO | non-parametric pixel basis. MegaCam PSFs are not Moffat-like enough for parametric bases |
| PSF_SAMPLING | 0.0 (auto) | PSFEx super-resolves when the seeing is good (0.6 px steps at 0.45"; MegaCam is undersampled below about 0.5"). In an A/B test it gave 5-8 % smaller PSF-centroid scatter for bright stars at no CPU cost (RESULTS.md §6). The prototype catalogues used 1.0 (`PSF_SAMPLING=1.0` env override) |
| PSF_SIZE | 25,25 | in PSF samples: 4.7" at native sampling, 2.8" at 0.6 px sampling. Either way that is more than 5 x FWHM |
| PSFVAR_KEYS / GROUPS / DEGREES | X_IMAGE,Y_IMAGE / 1,1 / 2 | the PSF varies as a quadratic over each CCD, which is enough for the MegaCam focal-plane variation at the CCD scale and keeps 6 terms well constrained by 100-250 stars |
| PSF_RECENTER | Y | recentre the samples before stacking |
| SAMPLE_AUTOSELECT | Y | star selection in the FLUX_RADIUS / S/N plane |
| SAMPLE_FWHMRANGE | 1.5,12 px | covers 0.3-2.2" seeing |
| SAMPLE_VARIABILITY | 0.2 | allowed FWHM spread among selected stars (the PSF does vary across the CCD) |
| SAMPLE_MINSN | 20 | |
| SAMPLE_MAXELLIP | 0.3 | rejects blends and galaxies |
| SAMPLE_FLAGMASK / WFLAGMASK / IMAFLAGMASK | 0xfe / 0xff / 0xff | reject blended, saturated, truncated, weight- or mask-flagged samples (neighbours allowed) |
| BADPIXEL_FILTER / NMAX | Y / 0 | no bad pixel allowed in a PSF star's vignette |

### 4.4 `pass2_full.sex` (science catalogue)

| parameter | value | reason |
|---|---|---|
| DETECT_THRESH / ANALYSIS_THRESH | 1.3 / 1.3 (sigma per pixel, on the filtered image) | faint detection. With the matched filter and MINAREA 4, the false-detection rate stays small (see the depth plots: counts turn over, they do not rise). Raise to 1.5 for less noise |
| DETECT_MINAREA | 4 | point sources at the limit cover about 4-8 px above 1.3 sigma in 0.5-1" seeing |
| FILTER_NAME | gauss_3.0_7x7.conv | Gaussian with FWHM 3.0 px = 0.56", near CFHT's median image quality (0.5-0.9"). A matched filter maximises point-source S/N, and the loss for a 30 % mismatch is a few %. One kernel everywhere keeps the commands identical |
| DEBLEND_NTHRESH / MINCONT | 32 / 0.002 | aggressive deblending for crowded dwarf and M31 halo fields |
| CLEAN / CLEAN_PARAM | Y / 1.0 | removes spurious detections in the wings of bright objects |
| MASK_TYPE | CORRECT | replaces neighbour pixels by their symmetric counterparts for photometry |
| PHOT_APERTURES | 5,8,11,16,27 px | diameters 0.94, 1.50, 2.06, 2.99, 5.05": 1-6 x FWHM, giving curve of growth and colours |
| PHOT_AUTOPARAMS | 2.5,3.5 | standard Kron factor and minimum radius |
| PSF_NAME | `<exp>_kk.pass1.psf` (set by the driver) | enables XPSF/YPSF, MAG_PSF and SPREAD_MODEL |
| PSF_NMAX | 1 | single-PSF fit per detection (no multi-star blending fit) |
| SEEING_FWHM | PSFEx FWHM in arcsec (set by the driver) | needed for CLASS_STAR |
| MAG_ZEROPOINT | Elixir ZP (set by the driver) | `PHOT_C + 2.5 log10(EXPTIME) + PHOT_K (AIRMASS-1)`. Elixir/MegaPrime AB system, before any survey recalibration |
| SATUR_KEY / GAIN_KEY | SATURATE / GAIN | per extension (e.g. GAIN 1.585, SATURATE 65435 for PAndAS ccd00) |
| WEIGHT_TYPE / WEIGHT_GAIN / RESCALE_WEIGHTS | MAP_WEIGHT / Y / Y | relative weight map, rescaled to the measured sky noise, plus source Poisson noise through GAIN |
| BACK_* | as pass 1 | |
| INTERP_TYPE | VAR_ONLY | interpolate only the variance over zero-weight pixels, never the data |
| MEMORY_OBJSTACK / PIXSTACK | 30000 / 3e6 | enough for M31-halo crowding at 1.3 sigma |
| WRITE_XML | Y | per-CCD run metadata (background, RMS, thresholds) |

---------------------------------------------------------------------------------------------------------------------

## 5. Output columns (`config/pass2_full.param`)

The positions are 1-based FITS pixel coordinates in the original CCD frame, including the 32-column prescan, so they
are directly comparable with the Elixir header WCS and with the UNIONS photcal X_IMAGE/Y_IMAGE.

| column | unit | meaning |
|---|---|---|
| NUMBER, EXT_NUMBER | | object id within CCD; CCD = extension index in the original MEF (1..36 or 1..40) |
| X_IMAGE, Y_IMAGE | px | isophotal barycentre (reference only; no covariance kept) |
| **XWIN_IMAGE, YWIN_IMAGE** | px | windowed centroid (iterative Gaussian-weighted, sigma = FLUX_RADIUS-based) |
| **ERRX2WIN_IMAGE, ERRY2WIN_IMAGE, ERRXYWIN_IMAGE** | px² | full covariance of the windowed centroid |
| **ALPHAWIN_J2000, DELTAWIN_J2000** | deg | windowed centroid through the header WCS (see caveat 1) |
| **ERRX2WIN_WORLD, ERRY2WIN_WORLD, ERRXYWIN_WORLD** | **deg²** | world covariance = CD · C_pix · CDᵀ, i.e. variances along local East (alpha*cos delta) and North in degrees of arc squared, **not** of the RA coordinate. Multiply by 1.296e13 for mas² |
| FLAGS_WIN, NITER_WIN, SNR_WIN | | windowed-centroid flags (0 = good), iterations, S/N |
| **XPSF_IMAGE, YPSF_IMAGE** | px | PSF-fitted centroid (PSFEx model at that position) |
| **ERRX2PSF_IMAGE, ERRY2PSF_IMAGE, ERRXYPSF_IMAGE** | px² | full covariance of the PSF centroid |
| **ALPHAPSF_J2000, DELTAPSF_J2000** | deg | PSF centroid through the header WCS |
| **ERRX2PSF_WORLD, ERRY2PSF_WORLD, ERRXYPSF_WORLD** | **deg²** | as for WIN |
| FLUX_PSF, FLUXERR_PSF | ADU | PSF-fit flux |
| MAG_PSF, MAGERR_PSF | mag (AB, Elixir ZP) | 99 = failed fit |
| CHI2_PSF, NITER_PSF, FLAGS_MODEL | | PSF-fit diagnostics (CHI2_PSF is normalised oddly in this SExtractor version; do not cut on it) |
| SPREAD_MODEL, SPREADERR_MODEL | | star/galaxy: about 0 for point sources, > 0 for extended (Desai+12) |
| CLASS_STAR | 0..1 | neural-network stellarity (needs SEEING_FWHM) |
| FLUX_RADIUS | px | half-light radius |
| MU_MAX | mag/arcsec² | peak surface brightness above background |
| ELONGATION, ELLIPTICITY, A_IMAGE, B_IMAGE, THETA_IMAGE | –, –, px, px, deg | second-moment shape |
| FWHM_IMAGE, FWHM_WORLD, FWHMPSF_IMAGE | px, deg, px | object FWHM (Gaussian-equivalent); local PSF-model FWHM |
| ISOAREA_IMAGE | px² | isophotal area above ANALYSIS_THRESH |
| FLUX_AUTO, FLUXERR_AUTO, MAG_AUTO, MAGERR_AUTO, KRON_RADIUS | ADU, mag, – | Kron photometry |
| FLUX_APER, FLUXERR_APER, MAG_APER, MAGERR_APER (x5) | ADU, mag | apertures 0.94/1.50/2.06/2.99/5.05" diameter |
| FLUX_MAX, BACKGROUND, THRESHOLD | ADU | peak, local background, detection threshold |
| FLAGS | bits | SExtractor: 1 neighbours, 2 blended, 4 saturated, 8 truncated, 16 aperture data corrupted, 32 isophotal corrupted, 64/128 memory overflow |
| FLAGS_WEIGHT | bits | 2 = weight-0 pixel inside the object |
| IMAFLAGS_ISO, NIMAFLAGS_ISO | bits, count | OR of the flag-map bits (4.1) over the isophote, and the count of flagged pixels |

Clean astrometric sample: `FLAGS <= 3 & FLAGS_WEIGHT == 0 & IMAFLAGS_ISO == 0` (plus `FLAGS_WIN == 0` for WIN,
`MAG_PSF < 90 & FLAGS_MODEL == 0` for PSF).

---------------------------------------------------------------------------------------------------------------------

## 6. Known caveats

1. **Header WCS.** The Elixir "p" header WCS is a plain linear TAN (`CD` diagonal, no `PV` distortion terms) for
   the 2005-2010 frames tested. The zero point and rotation can also be off: by 10-15" for the 2010 PAndAS and
   2006/08 CFHTLS frames tested, while the CFIS and Ibata headers are good to about 1". Treat ALPHA/DELTA as
   approximate. Use the pixel centroids with your own astrometric solution (per-CCD polynomial to Gaia DR3, as in
   bp3m's CFHT step, or SCAMP), and transform the pixel covariances with the Jacobian of that solution. The
   `*_WORLD` covariances use the header CD matrix and are exact for that linear WCS.
2. **Use individual exposures, not stacks.** Resampled and co-added images have correlated pixel noise, so
   SExtractor's covariances (which assume independent pixels) are underestimated by a factor that depends on the
   resampling kernel. All numbers here are for single exposures.
3. **Error calibration.** Raw pulls are in RESULTS.md, measured on the quoted covariances. Faint sources have
   pulls slightly below 1. Bright stars have pulls well above 1 because of a few-mas floor per exposure
   (atmospheric image motion, PSF-model and distortion residuals). The collaborators' correction recipe should be
   applied on top: either an additive floor in quadrature, or a magnitude-dependent scale factor.
4. **Saturation and bleeds.** `SATURATE` is taken from each extension. Saturated objects get FLAGS bit 4, and
   objects touching the bleed or saturation-wing mask get IMAFLAGS_ISO bits 1/2. Halos and ghosts of very bright
   stars (V < 10) are not masked: cut on distance to bright Gaia/Tycho stars downstream if needed.
5. **PSF model.** Quadratic variation per CCD from 100-250 stars. In very sparse high-latitude fields with short
   exposures (e.g. 50 s CFIS/de Boer frames), check `<exp>.psfex.csv` (n_psf_stars, chi2). PSFEx falls back to a
   lower-order fit when there are too few stars.
6. **Photometric zero point.** The Elixir per-frame zero point, from header `PHOT_C/PHOT_K`. It is not the UNIONS or
   PAndAS recalibration. For CFIS frames the offset to the UNIONS photcal scale is listed in
   `validation/depth.csv`.
7. **MegaCam CCD count.** 36 CCDs before 2015 and 40 from 2015 (the four "ears"). The driver handles both;
   EXT_NUMBER follows the MEF order.
8. **Two-amplifier gains.** Each CCD has two amplifiers (e.g. GAINA 1.54, GAINB 1.63). The header GAIN (their mean)
   is used for the whole CCD, a ~3 % effect on the Poisson term only.


---------------------------------------------------------------------------------------------------------------------

## 7. Storage and runtime (measured here; details in RESULTS.md §5)

* **Per frame:**
  * 36-40 CCD jobs, about 1 CPU-hour (25-160 CPU-min, proportional to the object count; pass-2 model fitting is
    95 % of it);
  * 3-14 min wall with 12 jobs;
  * catalogue 14-65 MB (median 38 MB, about 406 B/object, 31k-165k objects);
  * PSF file 0.7-0.8 MB;
  * input download about 0.31 GB (deleted or kept as you like);
  * scratch about 2.5 GB while running.
* **Archive scale:**

  | sample | CADC p frames | CPU | catalogues |
  |---|---|---|---|
  | MegaPrime g/r/i | about 214k | ≈2x10^5 CPU-h | ≈8 TB |
  | all bands | about 337k | ≈3.4x10^5 CPU-h | ≈13 TB |
  | UNIONS/CFIS | about 39k | ≈4x10^4 CPU-h | ≈1.5 TB |

* **To halve the cost:** drop SPREAD_MODEL or the PSF fit. A pass with no model columns takes about 8 s per CCD,
  against 100-160 s with them.

## 8. Validation summary (full tables and figures: `RESULTS.md`, `validation/`)

* **Depth:** on the same CFIS-r exposures the 5σ limit is r = 24.3-24.4 (AUTO) and 24.6-25.0 (PSF), against
  UNIONS photcal's faintest entries at about 23.5 (a S/N~10 catalogue). That is 2.6-3.3x more sources, a counts
  turnover 1.0-1.5 mag fainter, and 96-98 % of UNIONS sources recovered.
* **Raw pulls of the quoted covariances:**
  * repeat pairs at 21-23 mag: σ(z) = 0.84-1.12 (mean 0.95 WIN, 0.96 PSF), with |μ| < 0.08;
  * bright stars: there is an unmodelled per-exposure floor of about 1.4-3.5 mas, giving pulls of 3-6 at mag 17;
  * Gaia DR3 at epoch, per-CCD cubic: σ(z) about 1.1 at the faint end, rising to 4-8 at mag 16-17;
  * a per-CCD affine fit leaves about 130 mas of distortion and is not usable.
* **Star/galaxy:** 98.5-100 % of Gaia stars are point-like to mag 21. 0-1.3 % of bright Gaia-less galaxies at
  mag 18-20 are point-like. Dwarf RGB members (And XIV) are only about 50 % point-like under the strict rule,
  so do not hard-cut members on SPREAD_MODEL.
* **PSF:** FWHM 0.43-0.83". The CCD-to-CCD variation is 10-26 %; within a CCD it is 0.02-0.04".

## 9. Test fields, data rights, and the GD-1 / W3 survey of CADC holdings

| group | productIDs | programme | epoch |
|---|---|---|---|
| And XII Ibata survey (g, i 289 s) | 810404p 810405p 810406p 810410p 810411p 810412p | 05BF48 | 2005.67 |
| And XIV PAndAS (g, i 450 s) | 1235141p 1235142p 1235325p 1235326p | 10BP02 | 2010.68 |
| And XII CFIS-r | 2161592p 2161757p | 17AP99 | 2017.58 |
| Draco CFIS-r | 2489254p 2603473p | 20A/21A CFIS | 2020.4, 2021.3 |
| GD-1 (phi1 -39.5, phi2 -0.25) | 884944p 884945p (i 200 s), 1926609p (g 50 s), 2366519p (r 103 s) | 06BO04, 16AC03, 18BP99 | 2006.97, 2016.34, 2019.02 |
| CFHTLS-Wide W3 w3.-1+3 | 845491p 845492p (i 615 s), 982190p (i 615 s), 2086284p (r 167 s) | 06AL02, 08AL05, 17AP30 | 2006.34, 2008.28, 2017.22 |

All 22 frames are public (`Plane.dataRelease` in the past; CFIS frames from 2023-08-01). `scripts/download_test_set.sh`
re-downloads them. The original target, a PAndAS and an Ibata-survey epoch on the *same* dwarf, does not exist:
PAndAS (2008-10) did not re-observe the inner Ibata-survey area (2003-06) that contains And XII, XIII and XI. And XIV
(PAndAS) therefore stands in for the PAndAS epoch.

**Local UNIONS material:** 21,200 CFIS-r `photcal` catalogues (`CFHT/UNIONS/cat_files`, 58 GB) and Gaia cross-match
products. There are no UNIONS images on disk. The catalogue columns are ALPHA/DELTA (barycentre), X/Y_IMAGE,
EXT_NUMBER, MAG_PHOT (5.15 x IQ aperture), MAGERR_PHOT, FLUX_RADIUS, FLAGS and PHOTFLAGS. There are no position
errors: bp3m's CFHT adapter uses `sigma_px = FLUX_RADIUS x MAGERR / 1.28`. The catalogue keeps only S/N above about
10.

**UNIONS/CFIS frames at CADC are public.** Every CFIS plane from 2017-2025 found here has a past `dataRelease`, about
two years after observation. Recent programmes are still proprietary, e.g. 25BF23 (Martin, until 2027-02-28).

### GD-1 (Koposov+10 frame, |phi2| < 1.5 deg, -65 < phi1 < 5): MegaPrime g/r/i programmes at CADC

From `scripts/query_gd1.py` (output `gd1_megaprime_planes.csv`, programme summary `gd1_programmes.csv`).
* Totals within |phi2|<1.5: 3549 planes (r 1503, u 765, g 668, CaHK 355, gri 141, i 77, z 33).
* Every g/r/i programme listed below is fully public.
* Pristine CaHK (355 planes) and u-band are not listed.

| programme | PI | bands | n | epochs | t_exp (s, median) | phi1 range |
|---|---|---|---|---|---|---|
| 16AC03 | T. de Boer (GD-1 survey) | g r | 947 | 2016.2-2016.5 | 50 | -54 to -9 |
| 15AC13 | T. de Boer | g r | 98 | 2015.1 | 50 | -54 to -31 |
| 18BP99 / 19AP30 / 17BP99 / 18AP30 | CFIS (Cuillandre) | r | 180 / 117 / 17 / 3 | 2018-2021 | 106-147 | -49 to -17 |
| 17AP30 / 21AP30 / 22BP33 / 25AP33 | CFIS / UNIONS | r | 61 / 48 / 127 / 38 | 2017-2025 | 100-180 | -49 to 6 |
| 06BO04 | M. Wilkinson (new MW satellite) | g i | 18 | 2006.9-2007.0 | 200 | -41 to -39 |
| 05AL03, 06AL03, 05AL06, 07BL03, 06BL03, 05BL03, 04BL03, 03ALP3 | CFHTLS Very-Wide / pre-survey | g r i | 9-26 each | 2003.1-2008.0 | 80-180 | -65 to -61 |
| 07AC23 | J. Kavelaars (KBOs) | r | 57 | 2007.1-2007.3 | 60 | -5 to 0 |
| 16AF20, 14AP07, 09AF05, 09BF07, 10BF11, 11AF06, 13AP08, 14BP07, 15AP08, 12AD98 | P.-A. Duc (MATLAS) | g r i | 7-36 each | 2009-2016 | 150-350 | -58 to 5 |
| 14BH27, 15AH99, 12BH45, 12BH43, 15BH07, 12AH16, 16AH29, 10AH19 | solar-system programmes (Meech, Wainscoat, Hsieh, Jedicke, Tholen) | g r i | 6-39 each | 2010-2016 | 60-150 | -65 to -29 |
| 10AB99 | E. Cypriano | g r | 10 | 2010.1 | 848 | -37 |
| 17BD87 | A. McConnachie | g r | 7 | 2018.0 | 580 | -50 |
| 09BF06 | R. Ibata | g r | 6 | 2009.9 | 310 | -61 |

**Best multi-epoch GD-1 material:**
* the de Boer 2015 and 2016 survey (g/r, 50 s, shallow, about 1 yr apart);
* 06BO04 (2006.9, g/i 200 s, phi1 about -40), which overlaps de Boer and CFIS. This gives three epochs over 12 yr
  at phi1 about -40; the test frames above come from there;
* CFHTLS Very-Wide (2003-08) near phi1 about -62, overlapping CFIS.

### CFHTLS-Wide W3 vs GD-1

From `scripts/query_w3.py`, with output `w3_planes.csv` and `w3_pointings.csv`. The query covers g/r/i planes in RA
205-225, Dec 50-62.

* **W3 does not intersect GD-1.** The W3 Wide g/r/i pointings span phi1 = +4.6 to +10.0. They lie at
  phi2 = -2.86 (northernmost row, `w3.*+3`, Dec 57.3) to -8.6.
* **Distance from the track:** the GD-1 track (phi2 about 0) passes Dec about 60.2 at RA 215, so the nearest W3
  frame centres are 2.9 deg, and the frame edges about 2.4 deg, from the track.
* **The Pre-W3 r-band strip** (03ALP2/08AL05, Dec 57.8) reaches phi2 = -2.33. That is still outside ±1 deg.
* **Northern-row pointings:** w3.-3+3 … w3.+3+3 at RA 209.5-219.5, Dec 57.30. Each has g/r/i at 500-615 s in
  06AL02 (2006.3) and 08AL02/08AL05 (2008.2-2008.3), and all are public since 2007-2009.
* **Later epoch:** CFIS-r 17AP30 (2017.2) covers the same pointings.
* **What was processed:** w3.-1+3 (phi1 6.4, phi2 -2.9), as an off-stream CFHTLS-legacy control and a three-epoch
  astrometric test (2006.34 / 2008.28 / 2017.22).
* **Frames that do lie on the stream near phi1 0-10:** MATLAS (09AF05/09BF07/11AF06/12AD98/14AP07/16AF20, phi2
  -0.3 to +1.2) and CFIS (17AP30/18AP30, phi2 up to +1.9).
