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
from airspace import forecast as FC
from airspace.trajectory import annotate
from airspace.labels import airport_reference, arrivals_from_points, dist_km

STEP_S = 30
VIEW_KM = 130            # dots within this distance of DXB
RECENT_S = 1800          # headline windows
COLS = ["hex", "callsign", "t", "lat", "lon", "on_ground", "track_deg", "alt_baro_ft"]


def load_points(data_dir: Path, day: str) -> pd.DataFrame:
    parts = []
    d0 = date.fromisoformat(day)
    day0 = pd.Timestamp(day, tz="UTC").timestamp()
    # 3 h before (features at early frames) and 3 h after (forecast targets of late frames)
    for d, keep in ((str(d0 - timedelta(days=1)), "tail"), (day, "all"), (str(d0 + timedelta(days=1)), "head")):
        f = data_dir / "adsblol" / "traces" / f"date={d}" / "part-0.parquet"
        if f.exists():
            p = pq.read_table(f, columns=COLS).to_pandas()
            parts.append(p[p.t >= day0 - 3 * 3600] if keep == "tail"
                         else p[p.t < day0 + 86400 + 3 * 3600] if keep == "head" else p)
    if not parts:
        raise SystemExit(f"no imported data for {day}")
    return pd.concat(parts, ignore_index=True)


def build_replay(data_dir: Path, day: str, bundle: B.Bundle, fb: B.ForecastBundle) -> dict:
    day0 = pd.Timestamp(day, tz="UTC").timestamp()
    pts = load_points(data_dir, day)
    arr = F.add_combo(arrivals_from_points(pts)).sort_values("landing_t").reset_index(drop=True)
    arr = annotate(arr, pts)   # holding loops / track length, as in training (airspace.trajectory)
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

    # forecast (early warning) at every frame, from what is known at that moment
    frame_t = np.arange(int(day0) + STEP_S, int(day0) + 86400 + 1, STEP_S)
    st = FC.State(arr, pd.Series(fb.meta["references_s"], dtype=float))
    typical_fc = pd.Series({int(k): v for k, v in fb.meta["typical_hourly"].items()}).sort_index()
    fc = fb.predict(st.features(frame_t, typical_fc))
    fc_day = {}
    for h, pr in fc.items():   # honest per-day score at the 15-min issue times where the target exists
        y, _ = st.target(frame_t, h)
        ok = np.isfinite(y) & (np.arange(len(frame_t)) % 30 == 29)
        wh = pd.to_datetime(frame_t[ok] + h * 60, unit="s", utc=True).tz_convert("Asia/Dubai").hour
        hm = fb.meta["horizons"][str(h)]
        base = np.array([hm["hour_mean_min"].get(str(x), hm["train_mean_min"]) for x in wh])
        fc_day[str(h)] = {"mae_model": round(float(np.mean(np.abs(y[ok] - pr[ok]))), 2),
                          "mae_hour_mean": round(float(np.mean(np.abs(y[ok] - base))), 2), "n": int(ok.sum())}

    # holding: aircraft that completed a 360-degree loop in the last 15 min (same rule as the feature)
    n_hold = st.hold.n_holding(frame_t)
    held = set()
    for hx, done in zip(arr.hex, arr.hold_done_t):
        for d in done:
            first = int(np.floor(d / STEP_S) * STEP_S) + STEP_S       # first frame strictly after d
            for f in range(first, int(d + F.HOLD_WINDOW_S) + 1, STEP_S):
                held.add((hx, f))

    frames = []
    by_frame = {f: g for f, g in p.groupby("frame")}
    entry, land, pred, sector = X.entry_t.to_numpy(), X.landing_t.to_numpy(), X.pred.to_numpy(), X.sector.to_numpy()
    actual = X.add_min.to_numpy()
    for fi, f in enumerate(frame_t):
        f = int(f)
        g = by_frame.get(f)
        # [anon id, lat, lon, track deg, predicted extra min or null(, 1 if holding)]
        dots = [] if g is None else [
            [int(i), round(a, 4), round(b, 4), None if np.isnan(tr) else int(round(tr)),
             None if np.isnan(c) else round(float(c), 1)] + ([1] if (hx, f) in held else [])
            for i, hx, a, b, tr, c in zip(g.aid, g.hex, g.lat, g.lon, g.track_deg.astype(float), g.pred_active)]
        in_ring = (entry <= f) & (land > f)
        sectors = {s: round(float(pred[in_ring & (sector == s)].mean()), 1)
                   for s in ("NNE", "ESE", "WSW", "WNW") if (in_ring & (sector == s)).any()}
        new = (entry > f - RECENT_S) & (entry <= f)
        landed = (land > f - RECENT_S) & (land <= f)
        r1 = lambda v: round(float(v), 1)
        frames.append({
            "t": f, "dots": dots, "sectors": sectors, "n_in_ring": int(in_ring.sum()),
            "n_holding": int(n_hold[fi]),
            # now: mean prediction for arrivals that entered the ring in the last 30 min (+ their actual,
            # known only after they land: hindsight, used for the day chart only)
            "now_pred": r1(pred[new].mean()) if new.any() else None,
            "now_actual": r1(actual[new].mean()) if new.any() else None,
            # did it hold: the SAME flights (landed in the last 30 min), predicted at entry vs actual
            "check_pred": r1(pred[landed].mean()) if landed.any() else None,
            "check_actual": r1(actual[landed].mean()) if landed.any() else None,
            "check_n": int(landed.sum()),
            # early warning: forecast mean for arrivals entering in [t+H, t+H+30 min)
            "fc": {str(h): r1(max(0.0, pr[fi])) for h, pr in fc.items()},
        })

    hour = pd.to_datetime(X.entry_t, unit="s", utc=True).dt.tz_convert("Asia/Dubai").dt.hour
    base_hour = hour.map(bundle.hour_mean)
    train_lo, train_hi = bundle.meta["train_range"]
    return {
        "day": day, "step_s": STEP_S, "model_run_id": bundle.meta["run_id"],
        "in_training_range": train_lo <= day <= train_hi,
        "forecast_run_id": fb.meta["run_id"], "forecast_day": fc_day,
        "thresholds_min": fb.thresholds,
        "day_stats": {
            "arrivals_predicted": int(len(X)),
            "mae_model": round(float(np.mean(np.abs(X.add_min - X.pred))), 2),
            "mae_hour_mean": round(float(np.mean(np.abs(X.add_min - base_hour))), 2),
            "mae_zero": round(float(np.mean(np.abs(X.add_min))), 2),
            "mean_actual": round(float(X.add_min.mean()), 2),
        },
        "frames": frames,
    }


def write(rep: dict, out: Path, day: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{day}.json.gz"
    tmp = f.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(rep, fh, separators=(",", ":"))
    tmp.replace(f)          # atomic: the API never serves a half-written file
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--bundle", default="data/models/latest")
    ap.add_argument("--forecast", default="data/models/forecast")
    ap.add_argument("--out", default="data/derived/replay")
    args = ap.parse_args()
    bundle = B.load(args.bundle)
    rep = build_replay(Path(args.data_dir), args.day, bundle, B.load_forecast(args.forecast))
    f = write(rep, Path(args.out), args.day)
    n_dots = sum(len(fr["dots"]) for fr in rep["frames"])
    print(f"{f}: {len(rep['frames'])} frames, {n_dots} dots, {f.stat().st_size / 1e6:.1f} MB, "
          f"in_training_range={rep['in_training_range']}, day_stats={rep['day_stats']}")


if __name__ == "__main__":
    main()
