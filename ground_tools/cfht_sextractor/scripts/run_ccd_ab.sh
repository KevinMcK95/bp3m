#!/bin/bash
# 10-28 A/B variant of run_ccd.sh (production script untouched).  Env: ITER (0/1: PSF v1 from clean pass-2 stars),
# KERN (fixed/matched: detection kernel = 3-px Gaussian or this CCD's PSFEx FWHM), NMAX (PSF_NMAX of the final pass 2).
set -euo pipefail
p=$1; zp=$2; here=$(cd "$(dirname "$0")" && pwd)
cd "$CFG"
sex "$p.sci.fits" -c pass1_psfstars.sex -CATALOG_NAME "$p.pass1.ldac" \
    -WEIGHT_IMAGE "$p.wht.fits" -FLAG_IMAGE "$p.flg.fits" -MAG_ZEROPOINT "$zp" -NTHREADS 1 > "$p.run.log" 2>&1
psfex "$p.pass1.ldac" -c psfex.psfex -PSF_DIR "$(dirname "$p")" -XML_NAME "$p.psfex.xml" -NTHREADS 1 >> "$p.run.log" 2>&1
PSF=$p.pass1.psf; XML=$p.psfex.xml; python3 -I "$here/psfex_stats.py" "$XML" "$(basename "$p") v0"
see=$(python3 -I "$here/psfex_fwhm.py" "$XML")
if [ "${ITER:-0}" = 1 ]; then
  sex "$p.sci.fits" -c pass2_full.sex -CATALOG_NAME "$p.v0.ldac" -XML_NAME "$p.v0.xml" -WEIGHT_IMAGE "$p.wht.fits" -FLAG_IMAGE "$p.flg.fits" \
      -PSF_NAME "$PSF" -SEEING_FWHM "$see" -MAG_ZEROPOINT "$zp" -NTHREADS 1 >> "$p.run.log" 2>&1
  python3 -I "$here/select_psf_stars.py" "$p.v0.ldac" "$p.pass1.ldac" "$p.sel.ldac"
  if [ -s "$p.sel.ldac" ]; then
    psfex "$p.sel.ldac" -c psfex.psfex -PSF_DIR "$(dirname "$p")" -XML_NAME "$p.sel.xml" -NTHREADS 1 >> "$p.run.log" 2>&1
    PSF=$p.sel.psf; XML=$p.sel.xml; see=$(python3 -I "$here/psfex_fwhm.py" "$XML"); python3 -I "$here/psfex_stats.py" "$XML" "$(basename "$p") v1"
  fi
fi
FILT=gauss_3.0_7x7.conv
if [ "${KERN:-fixed}" = matched ]; then python3 -I "$here/make_kernel.py" "$XML" "$p.conv"; FILT=$p.conv; fi
sex "$p.sci.fits" -c pass2_full.sex -CATALOG_NAME "$p.cat.ldac" -XML_NAME "$p.pass2.xml" -WEIGHT_IMAGE "$p.wht.fits" -FLAG_IMAGE "$p.flg.fits" \
    -PSF_NAME "$PSF" -PSF_NMAX "${NMAX:-1}" -FILTER_NAME "$FILT" -SEEING_FWHM "$see" -MAG_ZEROPOINT "$zp" -NTHREADS 1 >> "$p.run.log" 2>&1
echo "$(basename "$p") seeing=$see iter=${ITER:-0} kern=${KERN:-fixed} nmax=${NMAX:-1}"
