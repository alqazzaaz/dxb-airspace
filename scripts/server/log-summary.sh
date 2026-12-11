#!/usr/bin/env bash
# Summarize collector health from Docker logs. Usage: bash ~/airspace/log-summary.sh [since, default 48h]
set -euo pipefail
cd ~/airspace
since="${1:-48h}"
docker compose logs --since "$since" --no-log-prefix 2>/dev/null | python3 -c '
import sys, json, collections
from datetime import datetime, timezone
polls = backfill = 0
levels = collections.Counter()
credits = []
events = []
for line in sys.stdin:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    levels[r.get("level")] += 1
    if r.get("msg") == "poll":
        polls += 1
        backfill += bool(r.get("backfill"))
        if r.get("credits") is not None:
            credits.append((r["ts"], r["credits"]))
    elif r.get("msg") not in ("flush",):
        events.append(r)
fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%m-%d %H:%M")
print(f"polls: {polls} (backfill: {backfill}), log levels: {dict(levels)}")
if credits:
    lo = min(credits, key=lambda x: x[1]); hi = max(credits, key=lambda x: x[1])
    print(f"credits remaining: min {lo[1]} at {fmt(lo[0])} UTC, max {hi[1]} at {fmt(hi[0])} UTC, last {credits[-1][1]}")
    by_hour = {}
    for t, c in credits:
        by_hour.setdefault(fmt(t)[:-3], c)
    print("credits at start of each hour (UTC):", " ".join(f"{h[-2:]}h={c}" for h, c in list(by_hour.items())[-30:]))
for r in events[-15:]:
    extra = {k: v for k, v in r.items() if k not in ("ts", "level", "msg")}
    print(fmt(r["ts"]), r["level"], r["msg"], json.dumps(extra)[:200])
'
