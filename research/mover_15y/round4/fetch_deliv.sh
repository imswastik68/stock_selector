#!/bin/sh
# usage: fetch_deliv.sh YYYY DDMM YYYYMMDD OUTDIR  (one BSE delivery file, skipped if already there, 4 tries)
f="$4/$3.zip"; [ -s "$f" ] && exit 0
for k in 1 2 3 4; do
  c=$(curl -s -m 40 -A "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36" -e "https://www.bseindia.com/" -o "$f.part" -w '%{http_code}' "https://www.bseindia.com/BSEDATA/gross/$1/SCBSEALL$2.zip")
  if [ "$c" = 200 ] && [ "$(head -c 2 "$f.part")" = PK ]; then mv "$f.part" "$f"; exit 0; fi
  [ "$c" = 404 ] && { rm -f "$f.part"; echo "404 $3"; exit 0; }
  sleep $((k * 3))
done
rm -f "$f.part"; echo "fail $c $3"
