#!/bin/bash
# Download public CFHT Elixir 'p' MEFs from CADC: datalink first, direct data URL as fallback (10-23: datalink returned
# 503 for every request while the data service answered), with retry/backoff on 5xx.  Usage: download_cadc2.sh <outdir> <pid>...
set -u; out=$1; shift; mkdir -p "$out"
for pid in "$@"; do
  obs=${pid%p}; dest="$out/${pid}.fits.fz"; [ -s "$dest" ] && { echo "$(date +%T) have $dest"; continue; }
  url=$(curl -s --max-time 60 "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID=ivo://cadc.nrc.ca/CFHT?${obs}/${pid}" 2>/dev/null | grep -oE "https://[^<]*/${pid}\.fits(\.fz)?</TD>" | head -1 | sed 's#</TD>##')
  [ -z "$url" ] && url="https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/${pid}.fits.fz"
  case "$url" in *.fz) ;; *) dest="$out/${pid}.fits";; esac
  t0=$(date +%s); okk=0
  for try in 1 2 3 4; do
    code=$(curl -s -L --retry 2 --max-time 3600 -o "$dest.part" -w "%{http_code}" "$url")
    if [ "$code" = "200" ] && [ -s "$dest.part" ]; then mv "$dest.part" "$dest"; okk=1; break; fi
    if [ "$code" = "404" ] && [[ "$url" == *.fz ]]; then url="${url%.fz}"; dest="$out/${pid}.fits"; continue; fi
    sleep $((30 * try))
  done
  [ $okk = 1 ] && echo "$(date +%T) ok $pid $(du -h "$dest" | cut -f1) $(( $(date +%s)-t0 ))s" || { rm -f "$dest.part"; echo "$(date +%T) FAIL $pid http=$code $url"; }
done
