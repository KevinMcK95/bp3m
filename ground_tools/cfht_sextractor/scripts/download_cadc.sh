#!/bin/bash
# Download public CFHT Elixir 'p' MEFs from CADC via the datalink service (no login needed for public data).
# Usage: download_cadc.sh <outdir> <productID> [<productID> ...]     e.g. download_cadc.sh data/AndXII 810404p
set -u
out=$1; shift; mkdir -p "$out"
for pid in "$@"; do
  obs=${pid%p}
  dest="$out/${pid}.fits.fz"
  [ -s "$dest" ] && { echo "$(date +%T) have $dest"; continue; }
  url=$(curl -s --max-time 120 "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink?ID=ivo://cadc.nrc.ca/CFHT?${obs}/${pid}" \
        | grep -oE "https://[^<]*/${pid}\.fits(\.fz)?</TD>" | head -1 | sed 's#</TD>##')
  [ -z "$url" ] && { echo "$(date +%T) NO URL for $pid"; continue; }
  case "$url" in *.fz) ;; *) dest="$out/${pid}.fits";; esac
  t0=$(date +%s)
  curl -s -L --fail --retry 3 --max-time 3600 -o "$dest.part" "$url" && mv "$dest.part" "$dest" \
    && echo "$(date +%T) ok $pid $(du -h "$dest" | cut -f1) $(( $(date +%s)-t0 ))s" || echo "$(date +%T) FAIL $pid $url"
done
