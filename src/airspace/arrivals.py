"""Incremental per-day cache of labelled DXB arrivals + trajectory metrics (a small feature store).

Each imported day D is processed once (points of D plus the last 3 h of D-1, so arrivals shortly after
midnight still have their ring entry) and cached in data/derived/days/v<VERSION>/date=D/:
  arrivals.parquet  labels (labels.arrivals_from_points) + trajectory metrics (trajectory.annotate);
                    internal, contains the aircraft address: never published
  cells.json        H3 minutes / holding minutes per cell (anonymous aggregate)
  meta.json         what the cache entry was built from
A day is rebuilt when its trace file changed, when D-1 has been imported since, or when VERSION is
bumped (change it whenever labels.py / trajectory.py logic changes).

consolidate() writes the tables the training code reads:
  data/derived/arrivals_dxb.parquet, data/derived/arrivals_traj_dxb.parquet, data/derived/hex_dxb.json
"""

import json
from datetime import date, timedelta
from pathlib import Path

import h3
import pandas as pd
import pyarrow.parquet as pq

from airspace import trajectory as TJ
from airspace.labels import arrivals_from_points

VERSION = 2          # v1 = scripts/explore/entry_sectors.py + trajectory.py of 2026-12-12
COLS = ["hex", "callsign", "t", "lat", "lon", "on_ground", "track_deg", "alt_baro_ft"]
TRAJ_COLS = ["hex", "landing_t", "track_km", "direct_km", "hold_n", "hold_s", "hold_done_t"]


def _trace(base: Path, d: str) -> Path:
    return base / "adsblol" / "traces" / f"date={d}" / "part-0.parquet"


def cache_dir(base: Path, d: str) -> Path:
    return base / "derived" / "days" / f"v{VERSION}" / f"date={d}"


def imported_days(base: Path) -> list[str]:
    return sorted(p.parent.name[5:] for p in (base / "adsblol" / "traces").glob("date=*/part-0.parquet"))


def _up_to_date(base: Path, d: str) -> bool:
    m = cache_dir(base, d) / "meta.json"
    if not m.exists():
        return False
    meta = json.loads(m.read_text())
    prev = _trace(base, str(date.fromisoformat(d) - timedelta(days=1)))
    return (meta.get("trace_mtime") == _trace(base, d).stat().st_mtime_ns
            and meta.get("prev_available") == prev.exists())


def process_day(base: Path, d: str) -> dict:
    day0 = pd.Timestamp(d, tz="UTC").timestamp()
    pts = pq.read_table(_trace(base, d), columns=COLS).to_pandas()
    prev = _trace(base, str(date.fromisoformat(d) - timedelta(days=1)))
    if prev.exists():
        p = pq.read_table(prev, columns=COLS, filters=[("t", ">=", day0 - 3 * 3600)]).to_pandas()
        pts = pd.concat([p, pts], ignore_index=True)
    arr = arrivals_from_points(pts)
    cells: dict[str, list[float]] = {}
    if len(arr):
        arr = arr[(arr.landing_t >= day0) & (arr.landing_t < day0 + 86400)].reset_index(drop=True)
        by_hex = {h: g for h, g in pts.sort_values("t").groupby("hex", sort=False)}
        traj = {k: [] for k in TRAJ_COLS[2:]}
        for a in arr.itertuples():
            g = by_hex.get(a.hex)
            if g is None or not a.valid:
                m = {"track_km": float("nan"), "direct_km": float("nan"), "hold_n": float("nan"),
                     "hold_s": float("nan"), "hold_done_t": [], "_cells": {}}
            else:
                m = TJ.arrival_metrics(g, a.entry_t, a.entry_lat, a.entry_lon, a.landing_t)
            for k, (mins, hold) in m.pop("_cells").items():
                v = cells.setdefault(k, [0.0, 0.0])
                v[0] += mins
                v[1] += hold
            for k in traj:
                traj[k].append(m[k])
        arr = arr.assign(**traj)
    out = cache_dir(base, d)
    out.mkdir(parents=True, exist_ok=True)
    arr.to_parquet(out / "arrivals.parquet")
    (out / "cells.json").write_text(json.dumps({k: [round(a, 3), round(b, 3)] for k, (a, b) in cells.items()}))
    meta = {"day": d, "version": VERSION, "trace_mtime": _trace(base, d).stat().st_mtime_ns,
            "prev_available": prev.exists(), "arrivals": int(len(arr)),
            "valid": int(arr.valid.sum()) if len(arr) else 0}
    (out / "meta.json").write_text(json.dumps(meta))
    return meta


def refresh(base: Path, days: list[str] | None = None, log=print) -> list[str]:
    """Build/refresh the cache for every imported day that is missing or stale. Returns rebuilt days."""
    rebuilt = []
    for d in days or imported_days(base):
        if not _trace(base, d).exists() or _up_to_date(base, d):
            continue
        m = process_day(base, d)
        rebuilt.append(d)
        log(f"arrivals cache {d}: {m['arrivals']} arrivals, {m['valid']} valid")
    return rebuilt


def load(base: Path, days: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for d in days or imported_days(base):
        f = cache_dir(base, d) / "arrivals.parquet"
        if f.exists():
            a = pd.read_parquet(f)
            if len(a):
                frames.append(a.assign(day=d))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def consolidate(base: Path, hex_days: list[str]) -> dict:
    """Write the training tables + the anonymous holding-areas layer (aggregated over hex_days)."""
    a = load(base)
    out = base / "derived"
    a.drop(columns=TRAJ_COLS[2:]).to_parquet(out / "arrivals_dxb.parquet")
    a.loc[a.valid, TRAJ_COLS].to_parquet(out / "arrivals_traj_dxb.parquet")
    cells: dict[str, list[float]] = {}
    n = 0
    for d in hex_days:
        f = cache_dir(base, d) / "cells.json"
        if not f.exists():
            continue
        n += 1
        for k, (mins, hold) in json.loads(f.read_text()).items():
            v = cells.setdefault(k, [0.0, 0.0])
            v[0] += mins
            v[1] += hold
    feats = []
    for k, (mins, hold) in cells.items():
        if mins / max(n, 1) < 1:          # cells with < 1 arrival-minute per day dropped
            continue
        ring = [[lo, la] for la, lo in h3.cell_to_boundary(k)]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                      "properties": {"cell": k, "arrival_min_per_day": round(mins / n, 1),
                                     "holding_min_per_day": round(hold / n, 2)}})
    days_used = [d for d in hex_days if (cache_dir(base, d) / "cells.json").exists()]
    (out / "hex_dxb.json").write_text(json.dumps({
        "type": "FeatureCollection", "h3_res": TJ.H3_RES,
        "days": [days_used[0], days_used[-1]] if days_used else [], "n_days": n, "features": feats}))
    return {"arrivals": int(len(a)), "valid": int(a.valid.sum()) if len(a) else 0, "hex_days": n, "cells": len(feats)}
