"""Sanity checks on collected data. Prints aggregates only (no callsigns / ICAO24).

Usage:  python scripts/check_data.py [data_dir]   (default: data/)
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# Approximate airport reference points (from memory, ~1 km accuracy; confirm with OSM before modelling)
AIRPORTS = {
    "DXB": (25.2528, 55.3644),
    "DWC": (24.8964, 55.1614),
    "SHJ": (25.3286, 55.5172),
    "AUH": (24.4330, 54.6511),
}
DUBAI_TZ = "Asia/Dubai"


def load(base: Path, table: str) -> pd.DataFrame:
    return ds.dataset(base / table, format="parquet", partitioning="hive").to_table().to_pandas()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def section(title):
    print(f"\n=== {title}")


def main() -> int:
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    polls = load(base, "polls").sort_values("poll_time")
    states = load(base, "states")
    dropped = load(base, "dropped_prefixes")

    # ---------------------------------------------------------------- coverage in time
    section("Polls / completeness")
    live = polls[~polls.is_backfill]
    t0, t1 = polls.poll_time.min(), polls.poll_time.max()
    span_h = (t1 - t0) / 3600
    print(f"span: {pd.to_datetime(t0, unit='s')} -> {pd.to_datetime(t1, unit='s')} UTC ({span_h:.1f} h)")
    print(f"requests: {len(polls)} (live {len(live)}, backfill {polls.is_backfill.sum()}), "
          f"expected live at 30 s: {span_h * 120:.0f}")
    uniq = polls.poll_time.drop_duplicates().sort_values()
    gaps = uniq.diff().dropna()
    print(f"distinct poll times: {len(uniq)}, duplicate poll_time rows: {len(polls) - len(uniq)}")
    print(f"gap between polls (s): median {gaps.median():.0f}, p99 {gaps.quantile(.99):.0f}, max {gaps.max():.0f}")
    big = gaps[gaps > 60]
    print(f"gaps > 60 s: {len(big)}" + (f" (largest {big.max():.0f} s)" if len(big) else ""))
    print(f"HTTP status counts: {polls.status.value_counts().to_dict()}")
    print(f"latency ms: median {polls.latency_ms.median():.0f}, p99 {polls.latency_ms.quantile(.99):.0f}")

    section("Aircraft per poll (all / kept airline / dropped)")
    print(polls[["n_states", "n_kept", "n_dropped"]].describe().loc[["mean", "min", "50%", "max"]].round(1).to_string())
    print(f"share dropped: {polls.n_dropped.sum() / polls.n_states.sum():.1%}")
    hourly = live.assign(h=pd.to_datetime(live.poll_time, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.hour) \
                 .groupby("h").n_kept.mean().round(1)
    print("mean airline aircraft in bbox by Dubai hour:")
    print("  " + " ".join(f"{h:02d}:{v:.0f}" for h, v in hourly.items()))

    # ---------------------------------------------------------------- values
    section("State vectors: nulls and ranges")
    print(f"rows: {len(states)}, unique aircraft (icao24): {states.icao24.nunique()}, "
          f"duplicate (icao24, poll_time): {states.duplicated(['icao24', 'poll_time']).sum()}")
    cols = ["longitude", "latitude", "baro_altitude", "geo_altitude", "velocity", "true_track",
            "vertical_rate", "time_position", "squawk", "category"]
    print("null share: " + ", ".join(f"{c} {states[c].isna().mean():.1%}" for c in cols))
    num = states[["latitude", "longitude", "baro_altitude", "geo_altitude", "velocity", "vertical_rate"]]
    print(num.describe(percentiles=[.01, .5, .99]).loc[["min", "1%", "50%", "99%", "max"]].round(2).to_string())
    print(f"on_ground share: {states.on_ground.mean():.2%}, position_source: {states.position_source.value_counts().to_dict()}")
    print(f"velocity > 340 m/s (implausible): {(states.velocity > 340).sum()}, "
          f"baro_altitude > 15 km: {(states.baro_altitude > 15000).sum()}, < -100 m: {(states.baro_altitude < -100).sum()}")
    alt_diff = (states.geo_altitude - states.baro_altitude).dropna()
    print(f"geo - baro altitude (m): median {alt_diff.median():.0f}, p1 {alt_diff.quantile(.01):.0f}, p99 {alt_diff.quantile(.99):.0f}")

    section("Staleness (poll_time - time_position)")
    age = (states.poll_time - states.time_position).dropna()
    print(f"seconds: median {age.median():.0f}, p90 {age.quantile(.9):.0f}, p99 {age.quantile(.99):.0f}, max {age.max():.0f}")
    print(f"share older than 30 s: {(age > 30).mean():.1%}, older than 120 s: {(age > 120).mean():.1%}")
    # repeated identical positions across polls = no new data for that aircraft
    rep = states.sort_values("poll_time").duplicated(["icao24", "time_position"]).mean()
    print(f"share of rows repeating an already-seen position (same icao24 + time_position): {rep:.1%}")

    # ---------------------------------------------------------------- filter
    section("Airline filter")
    pref = states.callsign.str[:3]
    print("top kept operator prefixes:", pref.value_counts().head(15).to_dict())
    print(f"distinct kept prefixes: {pref.nunique()}")
    if len(dropped):
        d = dropped.groupby("prefix")["count"].sum().sort_values(ascending=False)
        print(f"dropped airline-style prefixes: {len(d)} distinct; top:", d.head(15).to_dict())

    # ---------------------------------------------------------------- space
    section("Coverage by distance from DXB (positions, last 24 h equivalent)")
    lat0, lon0 = AIRPORTS["DXB"]
    s = states.dropna(subset=["latitude", "longitude"]).copy()
    s["d_dxb"] = haversine_km(s.latitude, s.longitude, lat0, lon0)
    bins = [0, 10, 25, 50, 75, 100, 150, 250]
    per_bin = pd.cut(s.d_dxb, bins).value_counts(sort=False)
    area = {iv: math.pi * (iv.right ** 2 - iv.left ** 2) for iv in per_bin.index}
    for iv, n in per_bin.items():
        print(f"  {int(iv.left):>3}-{int(iv.right):<3} km: {n:>8} positions, {n / area[iv]:8.2f} per km2")
    low = s[(s.baro_altitude < 300) | s.on_ground]
    for code, (la, lo) in AIRPORTS.items():
        near = low[haversine_km(low.latitude, low.longitude, la, lo) < 6]
        print(f"  {code}: positions < 300 m or on ground within 6 km: {len(near)}, "
              f"of which on_ground: {int(near.on_ground.sum())}, min baro alt {near.baro_altitude.min():.0f} m")

    # ---------------------------------------------------------------- arrivals (rough)
    section("Rough arrival count per airport and day (track ends low near airport)")
    s = s.sort_values(["icao24", "poll_time"])
    new_track = (s.icao24 != s.icao24.shift()) | (s.poll_time - s.poll_time.shift() > 1200)
    s["track"] = new_track.cumsum()
    last = s.groupby("track").tail(1)
    first = s.groupby("track").head(1).set_index("track")
    rows = []
    for code, (la, lo) in AIRPORTS.items():
        d = haversine_km(last.latitude, last.longitude, la, lo)
        arr = last[(d < 12) & ((last.baro_altitude < 600) | last.on_ground)]
        # must have come from higher up (not a departure that briefly appeared)
        came_from_above = first.loc[arr.track, "baro_altitude"].values > arr.baro_altitude.fillna(0).values + 300
        arr = arr[came_from_above]
        day = pd.to_datetime(arr.poll_time, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.date
        rows.append(day.value_counts().rename(code))
    table = pd.concat(rows, axis=1).fillna(0).astype(int).sort_index()
    print(table.to_string())
    print("(first/last day partial; DXB 2025 official: 454,800 movements, ~1,246/day average)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
