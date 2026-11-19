#!/bin/bash
# The prototype test set (see README). Run from your work dir ($GROUND_WORK_ROOT/cfht_sextractor). Groups download in parallel (~1 MB/s per stream from CADC).
S=$(cd "$(dirname "$0")" && pwd)/download_cadc.sh; . "$(dirname "$S")/../../common/paths.sh"; gt_guard_output "$PWD"
$S data/AndXII_Ibata2005 810404p 810405p 810406p 810410p 810411p 810412p &
$S data/AndXIV_PAndAS2010 1235141p 1235142p 1235325p 1235326p &
$S data/AndXII_CFIS 2161592p 2161757p &
$S data/Draco_CFIS 2489254p 2603473p &
wait
# GD-1 (phi1 ~ -39.5, phi2 ~ -0.25): 06BO04 i 2006.97 same-night pair, de Boer 16AC03 g 2016.34, CFIS-r 2019.02
$S data/GD1 884944p 884945p 1926609p 2366519p
# CFHTLS-Wide W3 northern row (w3.-1+3, phi1 6.4, phi2 -2.9: nearest W3 pointing to GD-1, NOT on the track):
# 06AL02 i 2006.34 dither pair, 08AL05 i 2008.28, CFIS-r 2017.22
$S data/W3 845491p 845492p 982190p 2086284p
