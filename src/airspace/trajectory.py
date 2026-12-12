"""Trajectory geometry of DXB arrivals inside the 40 NM ring: WHERE and HOW the extra time is absorbed.

Per arrival (entry -> touchdown, points from the adsb.lol traces):
- track_km: geodesic length of the flown path (pyproj.Geod on WGS84, summed over consecutive points,
  starting at the interpolated entry point). The extra distance = track_km - reference distance of its
  sector x runway combo (P05 from TRAIN only, like the time reference; see features.py).
- holding loops: a "loop" = the aircraft's track turns a full 360 degrees in one direction within
  LOOP_MAX_S (signed turn accumulated point to point). A racetrack holding pattern gives one loop per lap,
  an orbit (360 for spacing) one loop. Path stretching by vectoring (trombone, S-turns, downwind
  extensions) turns back and forth and does NOT reach 360 in one direction, so it shows up in the extra
  distance but not as a loop. hold_s = summed loop durations.

Every loop is reported with its completion time: a feature at time T may only count loops completed
before T (a loop is only recognisable once the 360 is done).

python -m airspace.trajectory  -> data/derived/arrivals_traj_dxb.parquet (per arrival, internal: has hex)
                                  data/derived/hex_dxb.json (H3 aggregate, anonymous, for the map)
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Geod

GEOD = Geod(ellps="WGS84")
LOOP_DEG = 360.0
LOOP_MAX_S = 15 * 60        # a full turn must complete within this time (racetrack lap ~4-6 min)
LOOP_CLOSE_KM = 8.0         # a holding lap / orbit ends near where it started; a stretched approach does not
TURN_GAP_S = 60             # do not accumulate turn across a data gap longer than this
H3_RES = 6                  # ~36 km2 cells (edge ~3.7 km)
COLS = ["hex", "t", "lat", "lon", "on_ground", "track_deg"]


def path_km(lat, lon) -> float:
    if len(lat) < 2:
        return 0.0
    return float(GEOD.line_length(np.asarray(lon, float), np.asarray(lat, float)) / 1000)


def signed_turns(t, track) -> np.ndarray:
    """Turn (deg, + = right/clockwise) between consecutive points; 0 across gaps or missing track."""
    tr = np.asarray(track, float)
    d = (np.diff(tr) + 180) % 360 - 180
    d[~np.isfinite(d) | (np.diff(np.asarray(t, float)) > TURN_GAP_S)] = 0
    return d


def find_loops(t, track, lat=None, lon=None) -> list[tuple[int, int]]:
    """Non-overlapping (start_idx, end_idx): track turned >= 360 deg in one direction within LOOP_MAX_S
    and (if positions are given) ended within LOOP_CLOSE_KM of where it started (a closed loop)."""
    t = np.asarray(t, float)
    if len(t) < 3:
        return []
    cum = np.concatenate([[0.0], np.cumsum(signed_turns(t, track))])
    loops, i, n = [], 0, len(t)
    while i < n - 1:
        k = np.searchsorted(t, t[i] + LOOP_MAX_S, side="right")
        hit = np.flatnonzero(np.abs(cum[i + 1:k] - cum[i]) >= LOOP_DEG)
        if hit.size == 0:
            i += 1
            continue
        found = i + 1 + int(hit[0])
        # trim straight flight before the turn: latest start that still completes the 360
        ok = np.flatnonzero(np.abs(cum[found] - cum[i:found]) >= LOOP_DEG)
        a = i + int(ok[-1])
        if lat is not None and GEOD.inv(lon[a], lat[a], lon[found], lat[found])[2] / 1000 > LOOP_CLOSE_KM:
            i += 1          # turned 360 but did not come back: path stretching, not a loop
            continue
        loops.append((a, found))
        i = found
    return loops


def arrival_metrics(g: pd.DataFrame, entry_t: float, entry_lat: float, entry_lon: float, landing_t: float) -> dict:
    """g: points of one aircraft sorted by t. Path from the interpolated entry point to touchdown."""
    s = g[(g.t > entry_t) & (g.t <= landing_t) & ~g.on_ground.astype(bool)]
    lat = np.concatenate([[entry_lat], s.lat.to_numpy()])
    lon = np.concatenate([[entry_lon], s.lon.to_numpy()])
    t, tr = s.t.to_numpy(float), s.track_deg.to_numpy(float)
    loops = find_loops(t, tr, s.lat.to_numpy(float), s.lon.to_numpy(float))
    return {
        "track_km": path_km(lat, lon),
        "direct_km": float(GEOD.inv(entry_lon, entry_lat, lon[-1], lat[-1])[2] / 1000) if len(lat) > 1 else 0.0,
        "hold_n": len(loops),
        "hold_s": float(sum(t[b] - t[a] for a, b in loops)),
        "hold_done_t": [float(t[b]) for _, b in loops],       # completion times (feature-safe)
        "hold_lat": [float(np.mean(s.lat.to_numpy()[a:b + 1])) for a, b in loops],
        "hold_lon": [float(np.mean(s.lon.to_numpy()[a:b + 1])) for a, b in loops],
        "_cells": h3_minutes(t, s.lat.to_numpy(), s.lon.to_numpy(), loops),
    }


def annotate(arr: pd.DataFrame, pts: pd.DataFrame) -> pd.DataFrame:
    """Add track_km / hold_n / hold_s / hold_done_t to every arrival with an entry point (same
    computation as the training table, used by replay so serving matches training)."""
    by_hex = {h: g for h, g in pts.sort_values("t").groupby("hex", sort=False)}
    cols = {"track_km": [], "hold_n": [], "hold_s": [], "hold_done_t": []}
    for a in arr.itertuples():
        g = by_hex.get(a.hex)
        if g is None or not a.valid or a.entry_t != a.entry_t:
            m = {"track_km": np.nan, "hold_n": np.nan, "hold_s": np.nan, "hold_done_t": []}
        else:
            m = arrival_metrics(g, a.entry_t, a.entry_lat, a.entry_lon, a.landing_t)
        for k in cols:
            cols[k].append(m[k])
    return arr.assign(**cols)


def h3_minutes(t, lat, lon, loops) -> dict:
    """Minutes spent per H3 cell (time attributed to each point = gap to the next point, capped), and
    minutes of holding per cell."""
    if len(t) < 2:
        return {}
    dt = np.minimum(np.diff(t), TURN_GAP_S) / 60
    in_loop = np.zeros(len(t) - 1, bool)
    for a, b in loops:
        in_loop[a:b] = True
    out: dict[str, list[float]] = {}
    for k in range(len(dt)):
        c = h3.latlng_to_cell(float(lat[k]), float(lon[k]), H3_RES)
        v = out.setdefault(c, [0.0, 0.0])
        v[0] += dt[k]
        v[1] += dt[k] if in_loop[k] else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--out", default="data/derived/arrivals_traj_dxb.parquet")
    ap.add_argument("--hex-out", default="data/derived/hex_dxb.json")
    ap.add_argument("--hex-days", nargs=2, default=["2025-11-06", "2025-12-20"],
                    help="day range aggregated for the map layer (full coverage, before the benchmark)")
    args = ap.parse_args()
    base = Path(args.data_dir)

    arr = pd.read_parquet(args.arrivals)
    arr = arr[arr.valid].copy()
    arr["day"] = pd.to_datetime(arr.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    days = sorted(set(arr.day) & {p.parent.name[5:] for p in (base / "adsblol" / "traces").glob("date=*/part-0.parquet")})
    rows, cells, cell_days = [], {}, 0
    prev = None
    for d in days:
        cur = pq.read_table(base / "adsblol" / "traces" / f"date={d}" / "part-0.parquet", columns=COLS).to_pandas()
        pts = cur
        if prev is not None and prev[0] == str(date.fromisoformat(d) - timedelta(days=1)):
            pts = pd.concat([prev[1][prev[1].t >= pd.Timestamp(d, tz="UTC").timestamp() - 3 * 3600], cur])
        by_hex = {h: g for h, g in pts.sort_values("t").groupby("hex", sort=False)}
        agg = args.hex_days[0] <= d <= args.hex_days[1]
        cell_days += agg
        for a in arr[arr.day == d].itertuples():
            g = by_hex.get(a.hex)
            if g is None:
                continue
            m = arrival_metrics(g, a.entry_t, a.entry_lat, a.entry_lon, a.landing_t)
            c = m.pop("_cells")
            if agg:
                for k, (mins, hold) in c.items():
                    v = cells.setdefault(k, [0.0, 0.0])
                    v[0] += mins
                    v[1] += hold
            rows.append({"hex": a.hex, "landing_t": a.landing_t, **m})
        prev = (d, cur)
        print(f"{d}: {len(rows)} arrivals so far, loops {sum(r['hold_n'] for r in rows)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_parquet(args.out)
    # anonymous aggregate: minutes per cell per day (cells with very little traffic dropped)
    feats = []
    for k, (mins, hold) in cells.items():
        per_day = mins / max(cell_days, 1)
        if per_day < 1:
            continue
        ring = [[lo, la] for la, lo in h3.cell_to_boundary(k)]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                      "properties": {"cell": k, "arrival_min_per_day": round(per_day, 1),
                                     "holding_min_per_day": round(hold / max(cell_days, 1), 2)}})
    Path(args.hex_out).write_text(json.dumps({"type": "FeatureCollection", "h3_res": H3_RES,
                                              "days": args.hex_days, "n_days": cell_days, "features": feats}))
    print(f"wrote {args.out} ({len(out)} arrivals) and {args.hex_out} ({len(feats)} cells, {cell_days} days)")


if __name__ == "__main__":
    main()
