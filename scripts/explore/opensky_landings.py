"""Same landing detector on our OpenSky data (already airline-filtered). Aggregates only."""
import sys
from pathlib import Path

import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).parent))
from landings import AIRPORTS, landings  # noqa: E402

base, day0 = Path(sys.argv[1]), int(sys.argv[2])
s = ds.dataset(base / "states", format="parquet", partitioning="hive").to_table(
    columns=["icao24", "time_position", "latitude", "longitude", "baro_altitude", "on_ground"]).to_pandas()
s = s.dropna(subset=["time_position", "latitude", "longitude"]).drop_duplicates(["icao24", "time_position"])
s = s[(s.time_position >= day0 - 6 * 3600) & (s.time_position < day0 + 86400 + 3600)].sort_values(["icao24", "time_position"])
counts = {c: 0 for c in AIRPORTS}
for _, g in s.groupby("icao24"):
    pts = [(t, la, lo, None if a != a else a / 0.3048, bool(gr))
           for t, la, lo, a, gr in zip(g.time_position, g.latitude, g.longitude, g.baro_altitude, g.on_ground)]
    for t, code in landings(pts):
        if day0 <= t < day0 + 86400:
            counts[code] += 1
print("OpenSky (airline-filtered) landings, UTC day:", counts)
