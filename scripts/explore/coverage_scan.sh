#!/usr/bin/env bash
# Historical coverage check: for sampled UTC days, stream the adsb.lol daily archive through
# landings.py and append aggregate counts to coverage.txt. Nothing raw is stored.
# Run detached on the server:  nohup setsid bash coverage_scan.sh > coverage.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
OUT=coverage.txt
DAYS="${*:-2026-11-07 2026-09-07 2026-06-07 2026-03-07 2025-12-07 2025-06-07 2024-12-07}"

for day in $DAYS; do
  year=${day:0:4}
  tag="v${day//-/.}-planes-readsb-prod-0"
  urls=""
  for repo in "globe_history_$year" globe_history; do
    urls=$(curl -s "https://api.github.com/repos/adsblol/$repo/releases/tags/$tag" | python3 -c '
import json, sys
d = json.load(sys.stdin)
for a in sorted(d.get("assets", []), key=lambda a: a["name"]):
    if ".tar" in a["name"]:
        print(a["browser_download_url"])
')
    [ -n "$urls" ] && break
  done
  if [ -z "$urls" ]; then
    echo "=== $day: release $tag not found" >> "$OUT"
    continue
  fi
  day0=$(date -u -d "$day" +%s)
  echo "=== $day ($repo, $(echo "$urls" | wc -l) parts) started $(date -u +%H:%M)" >> "$OUT"
  for u in $urls; do curl -sL "$u"; done | nice -n 15 python3 landings.py archive airlines.csv "$day0" >> "$OUT" 2>&1
  echo "--- $day finished $(date -u +%H:%M)" >> "$OUT"
done
echo "ALL DONE $(date -u)" >> "$OUT"
