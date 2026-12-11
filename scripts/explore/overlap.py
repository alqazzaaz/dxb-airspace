"""Overlap of DXB airline landings: OpenSky (local data) vs adsb.lol (exported list). Prints counts only;
an OpenSky and adsb.lol landing match if same aircraft and within 15 min."""
import sys
from pathlib import Path

import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).parent))
from landings import landings, takeoffs  # noqa: E402

base, day0, lol_file = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
s = ds.dataset(base / "states", format="parquet", partitioning="hive").to_table(
    columns=["icao24", "time_position", "latitude", "longitude", "baro_altitude", "on_ground"]).to_pandas()
s = s.dropna(subset=["time_position", "latitude", "longitude"]).drop_duplicates(["icao24", "time_position"])
s = s[(s.time_position >= day0 - 6 * 3600) & (s.time_position < day0 + 86400 + 3600)].sort_values(["icao24", "time_position"])
osky, dep = [], 0
for hex_, g in s.groupby("icao24"):
    pts = [(t, la, lo, None if a != a else a / 0.3048, bool(gr))
           for t, la, lo, a, gr in zip(g.time_position, g.latitude, g.longitude, g.baro_altitude, g.on_ground)]
    osky += [(hex_.lower(), t) for t, c in landings(pts) if c == "DXB" and day0 <= t < day0 + 86400]
    dep += sum(1 for t, c in takeoffs(pts) if c == "DXB" and day0 <= t < day0 + 86400)
lol = [(h.strip().lower().lstrip("~"), int(t)) for h, t in (l.split(",") for l in open(lol_file) if l.strip())]
matched = sum(any(h == h2 and abs(t - t2) < 900 for h2, t2 in lol) for h, t in osky)
print(f"DXB airline landings: OpenSky {len(osky)}, adsb.lol {len(lol)}, in both {matched}, "
      f"only OpenSky {len(osky) - matched}, union {len(lol) + len(osky) - matched}")
print(f"OpenSky DXB airline takeoffs: {dep}")
