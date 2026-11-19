#!/bin/bash
# One CCD:  pass 1 (PSF stars, LDAC with VIGNETs) -> PSFEx -> pass 2 (full catalogue).
# Usage: run_ccd.sh <prefix> <zeropoint>      (prefix = <work>/<expnum>_<kk>, as printed by prep_frame.py)
# Env:   CFG (config dir); PSF_SAMPLING overrides psfex.psfex (default there: 0.0 = auto)
set -euo pipefail
p=$1; zp=$2
cd "$CFG"
sex "$p.sci.fits" -c pass1_psfstars.sex -CATALOG_NAME "$p.pass1.ldac" \
    -WEIGHT_IMAGE "$p.wht.fits" -FLAG_IMAGE "$p.flg.fits" -MAG_ZEROPOINT "$zp" -NTHREADS 1 > "$p.run.log" 2>&1
psfex "$p.pass1.ldac" -c psfex.psfex -PSF_DIR "$(dirname "$p")" -XML_NAME "$p.psfex.xml" \
    ${PSF_SAMPLING:+-PSF_SAMPLING $PSF_SAMPLING} -NTHREADS 1 >> "$p.run.log" 2>&1
see=$(python3 -I "$(dirname "$0")/psfex_fwhm.py" "$p.psfex.xml")
sex "$p.sci.fits" -c pass2_full.sex -CATALOG_NAME "$p.cat.ldac" -XML_NAME "$p.pass2.xml" \
    -WEIGHT_IMAGE "$p.wht.fits" -FLAG_IMAGE "$p.flg.fits" -PSF_NAME "$p.pass1.psf" \
    -SEEING_FWHM "$see" -MAG_ZEROPOINT "$zp" -NTHREADS 1 >> "$p.run.log" 2>&1
echo "$(basename "$p") seeing=$see"
