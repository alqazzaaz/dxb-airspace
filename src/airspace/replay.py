"""Build a replay file for one UTC day: anonymous aircraft positions every 30 s + model predictions.

  python -m airspace.replay 2025-12-28 [--data-dir data] [--bundle data/models/latest]

Features and predictions are computed exactly as in training (labels.arrivals_from_points ->
features.build -> bundle model), so replay shows what the model would have said at each moment.
The output contains NO identifiers (no hex, no callsign): only rounded positions and numbers.
Pick a day outside the model's training range (meta.json "train_range") for an honest replay.
"""

import argparse
import gzip
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from airspace import bundle as B
from airspace import features as F
from airspace.labels import airport_reference, arrivals_from_points, dist_km

STEP_S = 30
VIEW_KM = 130            # dots within this distance of DXB
RECENT_S = 1800          # headline windows
COLS = ["hex", "callsign", "t", "lat", "lon", "on_ground", "track_deg", "alt_baro_ft"]


def load_points(data_dir: Path, day: str) -> pd.DataFrame:
    parts = []
    for d, keep in ((str(date.fromisoformat(day) - timedelta(days=1)), "tail"), (day, "all")):
        f = data_dir / "adsblol" / "traces" / f"date={d}" / "part-0.parquet"
        if f.exists():
            p = pq.read_table(f, columns=COLS).to_pandas()
            day0 = pd.Timestamp(day, tz="UTC").timestamp()
            parts.append(p[p.t >= day0 - 3 * 3600] if keep == "tail" else p)
    if not parts:
        raise SystemExit(f"no imported data for {day}")
    return pd.concat(parts, ignore_index=True)


def build_replay(data_dir: Path, day: str, bundle: B.Bundle) -> dict:
    day0 = pd.Timestamp(day, tz="UTC").timestamp()
    pts = load_points(data_dir, day)
    arr = F.add_combo(arrivals_from_points(pts)).sort_values("landing_t").reset_index(drop=True)
    X = F.build(arr, bundle.ref, bundle.typical_hourly)
    X["pred"] = bundle.predict(X)
    X = X[(X.landing_t >= day0) & (X.entry_t < day0 + 86400)]

    # dots: last airborne position per aircraft per 30-s frame, within VIEW_KM of DXB
    ref = airport_reference()["DXB"]
    p = pts[(pts.t >= day0) & (pts.t < day0 + 86400) & ~pts.on_ground.astype(bool)].copy()
    p = p[dist_km(ref[0], ref[1], p.lat.to_numpy(), p.lon.to_numpy()) < VIEW_KM]
    p["frame"] = (np.ceil((p.t - day0) / STEP_S) * STEP_S + day0).astype(np.int64)
    p = p.sort_values("t").groupby(["hex", "frame"]).tail(1)
    # attach the prediction while the aircraft is between ring entry and landing
    m = p.merge(X[["hex", "entry_t", "landing_t", "pred"]], on="hex", how="left")
    active = (m.frame >= m.entry_t) & (m.frame < m.landing_t)
    m["pred_active"] = np.where(active, m.pred, np.nan)
    p = m.sort_values("pred_active").groupby(["hex", "frame"]).head(1)  # one row per aircraft/frame

    # Anonymous per-day ids so the browser can glide each plane between frames. Random, reassigned
    # for every replay file, not derived from the aircraft address: they identify nothing outside
    # this file. The real addresses never leave this function.
    rng = np.random.default_rng()
    hexes = p.hex.unique()
    anon = dict(zip(hexes, rng.permutation(len(hexes)) + 1))
    p["aid"] = p.hex.map(anon)

    frames = []
    by_frame = {f: g for f, g in p.groupby("frame")}
    entry, land, pred, sector = X.entry_t.to_numpy(), X.landing_t.to_numpy(), X.pred.to_numpy(), X.sector.to_numpy()
    actual = X.add_min.to_numpy()
    for f in range(int(day0) + STEP_S, int(day0) + 86400 + 1, STEP_S):
        g = by_frame.get(f)
        # [anon id, lat, lon, track deg, predicted extra min or null]
        dots = [] if g is None else [
            [int(i), round(a, 4), round(b, 4), None if np.isnan(tr) else int(round(tr)),
             None if np.isnan(c) else round(float(c), 1)]
            for i, a, b, tr, c in zip(g.aid, g.lat, g.lon, g.track_deg.astype(float), g.pred_active)]
        in_ring = (entry <= f) & (land > f)
        sectors = {s: round(float(pred[in_ring & (sector == s)].mean()), 1)
                   for s in ("NNE", "ESE", "WSW", "WNW") if (in_ring & (sector == s)).any()}
        new = (entry > f - RECENT_S) & (entry <= f)
        landed = (land > f - RECENT_S) & (land <= f)
        frames.append({
            "t": f, "dots": dots, "sectors": sectors, "n_in_ring": int(in_ring.sum()),
            "pred_recent": round(float(pred[new].mean()), 1) if new.any() else None,
            "actual_recent": round(float(actual[landed].mean()), 1) if landed.any() else None,
        })

    hour = pd.to_datetime(X.entry_t, unit="s", utc=True).dt.tz_convert("Asia/Dubai").dt.hour
    base_hour = hour.map(bundle.hour_mean)
    train_lo, train_hi = bundle.meta["train_range"]
    return {
        "day": day, "step_s": STEP_S, "model_run_id": bundle.meta["run_id"],
        "in_training_range": train_lo <= day <= train_hi,
        "day_stats": {
            "arrivals_predicted": int(len(X)),
            "mae_model": round(float(np.mean(np.abs(X.add_min - X.pred))), 2),
            "mae_hour_mean": round(float(np.mean(np.abs(X.add_min - base_hour))), 2),
            "mae_zero": round(float(np.mean(np.abs(X.add_min))), 2),
            "mean_actual": round(float(X.add_min.mean()), 2),
        },
        "frames": frames,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--bundle", default="data/models/latest")
    ap.add_argument("--out", default="data/derived/replay")
    args = ap.parse_args()
    bundle = B.load(args.bundle)
    rep = build_replay(Path(args.data_dir), args.day, bundle)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{args.day}.json.gz"
    with gzip.open(f, "wt", encoding="utf-8") as fh:
        json.dump(rep, fh, separators=(",", ":"))
    n_dots = sum(len(fr["dots"]) for fr in rep["frames"])
    print(f"{f}: {len(rep['frames'])} frames, {n_dots} dots, {f.stat().st_size / 1e6:.1f} MB, "
          f"in_training_range={rep['in_training_range']}, day_stats={rep['day_stats']}")


if __name__ == "__main__":
    main()
