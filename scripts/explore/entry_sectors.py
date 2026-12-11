"""DXB arrivals from the imported adsb.lol days: label quality stats + entry-bearing histogram
(the basis for ASMA sectors). Prints aggregates only. Writes data/derived/arrivals_dxb.parquet
(git-ignored; contains identifiers, never publish).

Usage: python scripts/explore/entry_sectors.py [data_dir]
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from airspace.labels import arrivals_from_points

COLS = ["hex", "callsign", "t", "lat", "lon", "on_ground", "track_deg", "alt_baro_ft"]

base = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
days = sorted(p.parent.name[5:] for p in (base / "adsblol" / "traces").glob("date=*/part-0.parquet"))
frames, prev = [], None
for d in days:
    cur = pq.read_table(base / "adsblol" / "traces" / f"date={d}" / "part-0.parquet", columns=COLS).to_pandas()
    day0 = pd.Timestamp(d, tz="UTC").timestamp()
    pts = cur
    if prev is not None and prev[0] == str(date.fromisoformat(d) - timedelta(days=1)):
        pts = pd.concat([prev[1][prev[1].t >= day0 - 3 * 3600], cur])
    arr = arrivals_from_points(pts)
    if len(arr):
        arr = arr[(arr.landing_t >= day0) & (arr.landing_t < day0 + 86400)].assign(day=d)
        frames.append(arr)
    prev = (d, cur)
    print(f"{d}: {len(arr)} DXB arrivals, valid {int(arr.valid.sum()) if len(arr) else 0}", flush=True)

a = pd.concat(frames, ignore_index=True)
out = base / "derived"
out.mkdir(exist_ok=True)
a.to_parquet(out / "arrivals_dxb.parquet")

print(f"\nTOTAL arrivals {len(a)}, valid {a.valid.sum()} ({a.valid.mean():.0%})")
print("reasons not valid:", a[~a.valid].reason.value_counts().to_dict())
print("touchdown from ground flag:", f"{a.landing_from_ground_flag.mean():.0%}")
print("runway use (all arrivals):", a.runway.value_counts().to_dict())
v = a[a.valid]
print(f"transit min (valid): median {v.transit_s.median()/60:.1f}, p05 {v.transit_s.quantile(.05)/60:.1f}, "
      f"p95 {v.transit_s.quantile(.95)/60:.1f}, max {v.transit_s.max()/60:.1f}")
print("\nentry bearing histogram (valid, 10-degree bins, by landing direction):")
for direction in ("12", "30"):
    s = v[v.runway.str.startswith(direction)].entry_bearing
    h, _ = np.histogram(s, bins=36, range=(0, 360))
    print(f"  landing {direction}: n={len(s)}")
    print("   " + " ".join(f"{i*10:03d}:{n}" for i, n in enumerate(h)))
