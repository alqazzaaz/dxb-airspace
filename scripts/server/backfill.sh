#!/usr/bin/env bash
# Detached adsb.lol backfill, safe against disconnects and against the daily timer (shared lock).
# One container per day: memory starts fresh each day, and one failing day (e.g. OOM kill, which
# Python cannot log) doesn't stop the rest. Exit codes are logged; 137 = killed (usually OOM).
# Usage on the server:  bash ~/airspace/backfill.sh 2025-12-01 2026-12-09
# Progress:             tail -f ~/airspace/backfill.log ; ls ~/airspace/data/adsblol/manifest | wc -l
set -euo pipefail
cd ~/airspace
if [ "${1:-}" != "--run" ]; then
  nohup setsid flock -n import.lock bash "$0" --run "$1" "$2" >> backfill.log 2>&1 < /dev/null &
  echo "backfill started for $1..$2 (log: ~/airspace/backfill.log)"
  exit 0
fi
from="$2"; to="$3"
d="$to"
while [[ "$d" > "$from" || "$d" == "$from" ]]; do    # newest first
  if [ ! -f "data/adsblol/manifest/$d.json" ]; then
    set +e
    nice -n 15 docker compose run --rm -T importer airspace-import-adsblol "$d"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
      echo "{\"msg\": \"backfill day failed\", \"day\": \"$d\", \"exit_code\": $rc}"
    fi
  fi
  d=$(date -u -d "$d - 1 day" +%F)
done
echo "{\"msg\": \"backfill finished\", \"from\": \"$from\", \"to\": \"$to\"}"
