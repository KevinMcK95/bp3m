#!/bin/bash
# One MegaPrime Elixir 'p' frame -> per-CCD [pass 1 -> PSFEx -> pass 2] -> one multi-CCD FITS_LDAC catalogue.
#
# Usage:  run_frame.sh <frame.fits.fz> <outdir> [njobs]
#   njobs  CCDs processed in parallel (default 8; each job is single-threaded, ~0.3 GB RAM)
# Env:    CFG    config dir (default: ../config next to this script)
#         WORK   scratch dir for the per-CCD sci/weight/flag files (default <outdir>/work); removed at the end
#         KEEP=1 keep the scratch files (pass-1 LDACs, per-CCD logs)
#         PSF_SAMPLING  override PSFEx sampling (config default 0.0 = auto, super-resolved in good seeing;
#                       1.0 = native pixels, used for the 2026-10 prototype catalogues)
# Needs:  sex (SExtractor >= 2.25) and psfex (>= 3.21) on PATH; python3 with numpy, scipy, astropy.
# Output: <outdir>/<expnum>.cat.ldac   catalogue, one LDAC_IMHEAD + LDAC_OBJECTS pair per CCD (EXT_NUMBER = CCD extension)
#         <outdir>/<expnum>.psf        PSFEx models, one HDU per CCD
#         <outdir>/<expnum>.psfex.csv  per-CCD PSFEx diagnostics (FWHM, ellipticity, chi2, n stars)
#         <outdir>/<expnum>.log        timings
set -euo pipefail
in=$1; out=$2; nj=${3:-8}
here=$(cd "$(dirname "$0")" && pwd)
export CFG=${CFG:-$(cd "$here/../config" && pwd)}
mkdir -p "$out"; out=$(cd "$out" && pwd)
exp=$(basename "$in"); exp=${exp%%.*}
W=${WORK:-$out/work}/$exp; mkdir -p "$W"
log=$out/$exp.log; : > "$log"
t() { date +%s.%N; }
T0=$(t)
python3 -I "$here/prep_frame.py" "$in" "$W" "$nj" > "$W/ccds.txt"
ZP=$(python3 -I "$here/frame_zp.py" "$(awk 'NR==1{print $2}' "$W/ccds.txt").sci.fits")
T1=$(t)
awk -v S="${CCDS:-}" 'S=="" || index(" "S" ", " "$1" "){print $2}' "$W/ccds.txt" | xargs -P "$nj" -I{} "$here/run_ccd_ab.sh" {} "$ZP" >> "$log"
T2=$(t)
python3 -I "$here/merge_ldac.py" "$W" "$exp" "$out" >> "$log"
if [ "${KEEP:-0}" != 1 ]; then
  find "$W" -maxdepth 1 -type f -name "${exp}_*" -delete; rm -f -- "$W/ccds.txt"; rmdir -- "$W" 2>/dev/null || true
fi
T3=$(t)
python3 -I - "$exp" "$T0" "$T1" "$T2" "$T3" "$ZP" "$out/$exp.cat.ldac" >> "$log" <<'P'
import sys, os
e, *ts, zp, cat = sys.argv[1:]
t = [float(x) for x in ts]
print(f"TIMING {e} prep={t[1]-t[0]:.1f}s ccds={t[2]-t[1]:.1f}s merge={t[3]-t[2]:.1f}s total={t[3]-t[0]:.1f}s "
      f"zp={zp} size_MB={os.path.getsize(cat)/1e6:.1f}")
P
tail -1 "$log"
