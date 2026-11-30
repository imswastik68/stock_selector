#!/bin/bash
# usage: fetch.sh YYYYMMDD OUTDIR  -- one BSE equity bhavcopy (old zip <= 2024-07-05, new csv after)
d=$1; out=$2
if [ "$d" -le 20240705 ]; then
  f=$out/EQ$(date -d $d +%d%m%y)_CSV.ZIP; u="https://www.bseindia.com/download/BhavCopy/Equity/$(basename $f)"
  [ -s $f ] && exit 0
  curl -s -m 60 --retry 2 -A "Mozilla/5.0" -o $f "$u"; head -c 2 $f 2>/dev/null | grep -q PK || rm -f $f
else
  f=$out/$d.csv; [ -s $f.gz ] && exit 0
  curl -s -m 90 --retry 2 --compressed -A "Mozilla/5.0" -o $f "https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_${d}_F_0000.CSV"
  if head -c 200 $f 2>/dev/null | grep -q TradDt; then gzip -f $f; else rm -f $f; fi
fi
