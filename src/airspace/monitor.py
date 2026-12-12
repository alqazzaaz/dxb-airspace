"""Daily model monitoring on yesterday's real outcomes (the archive import delivers them each morning).

For day D (all arrivals that landed on D, labels from the full-day archive):
- quality: landings seen and the share of arrivals tracked completely (airspace.coverage)
- coverage: DXB landings seen / typical 2025 full-coverage day (kept for reference)
- quality: the champion per-flight model, predicted exactly as at ring entry, vs the hour-of-day and
  persistence baselines; the 30-min forecast at every 15-min issue time vs the hour-of-day baseline
- drift: PSI of every model input vs its training distribution (bundle meta "feature_profile")

Drift is split in two (one day vs the training distribution):
  - DATA drift: the arrival-demand inputs (flights entering the ring per 15/30 min). They do not depend
    on congestion, so a shift there means missing data or a pipeline bug (or a real demand change).
    Calibrated on Dec 2025: normal and congested days PSI <= 0.07, a 25%-coverage day ~7.
  - CONDITION shift: delay, holding and in-ring/landing counts. These move on congested days by design
    (that is what the model predicts), so they are reported, not alerted.
  Calendar and one-hot inputs (weekday, hour, sector, runway direction) are skipped: one day cannot match
  a multi-week distribution there.
Alert (Sentry warning, only if SENTRY_DSN is set) when the day has enough data (airspace.coverage:
enough landings AND complete tracks) and the model does not beat the hour-of-day baseline on that day.
Drift is reported only: with complete tracks, fewer entries mean less traffic, not a collection problem
(2026 traffic is lower than 2025). Too little data is expected (public receivers) and reported, not alerted.
Output: data/monitoring/D.json (aggregates only, no identifiers), served by /api/monitoring.
"""

import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from airspace import arrivals as A
from airspace import bundle as B
from airspace import features as F
from airspace import forecast as FC
from airspace import coverage as C
from airspace.train import day_coverage, mae, psi

PSI_LARGE = 0.25        # common rule of thumb for a large distribution shift (convention)
DATA_DRIFT = ("n_entered_15", "n_entered_30")
NO_DRIFT = {"dow", "hour_sin", "hour_cos", "sector_wnw", "sector_nne", "sector_wsw", "landing_dir_12"}


def _alert(msg: str, report: dict) -> None:
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        return
    import sentry_sdk
    if not sentry_sdk.is_initialized():
        sentry_sdk.init(dsn=dsn, environment=os.environ.get("SENTRY_ENVIRONMENT", "production"),
                        release="airspace-pipeline@0.1.0")
    with sentry_sdk.new_scope() as scope:
        scope.set_context("monitoring", {k: v for k, v in report.items() if k != "psi"})
        sentry_sdk.capture_message(msg, level="warning")
    sentry_sdk.flush(5)


def evaluate_live(base: Path, day: str, arr: pd.DataFrame) -> dict | None:
    """Live predictions made on `day` (liveserve log) vs the real extra time from the archive labels."""
    f = Path(os.environ.get("LIVE_DIR", base / "live")) / f"predictions-{day}.jsonl"
    lb = base / "models" / "live"
    if not f.exists() or not (lb / "meta.json").exists():
        return None
    meta = json.loads((lb / "meta.json").read_text())
    ref = pd.Series(meta["references_s"], dtype=float)
    P = pd.read_json(f, lines=True)
    if P.empty:
        return None
    t = arr[arr.valid & arr.combo.isin(ref.index)].copy()
    t["y"] = (t.transit_s - t.combo.map(ref)) / 60
    m = P.merge(t[["hex", "entry_t", "y"]].rename(columns={"entry_t": "true_entry"}), on="hex")
    m = m[(m.true_entry - m.entry_t).abs() <= 300].drop_duplicates(["hex", "entry_t"])
    out = {"n_predictions": int(len(P)), "n_checked": int(len(m))}
    if len(m):
        mean = meta["train_mean_min"]
        out.update(mae_model=round(mae(m.y, m.pred), 3),
                   mae_hour_mean=round(mae(m.y, m.hour.map(lambda h: meta["hour_mean_min"].get(str(h), mean))), 3),
                   mae_persistence=round(mae(m.y, m.persistence.fillna(mean)), 3))
    return out


def evaluate_day(base: Path, day: str, pf: B.Bundle, fb: B.ForecastBundle) -> dict:
    prev = str(date.fromisoformat(day) - timedelta(days=1))
    arr = A.load(base, [prev, day])
    cov = day_coverage(base)
    typical_day = float(pf.typical_hourly.sum())
    landings = int(cov.get(day, 0))
    report = {"day": day, "model_run_id": pf.meta["run_id"], "forecast_run_id": fb.meta["run_id"],
              "dxb_landings": landings, "coverage": round(landings / typical_day, 3) if typical_day else None,
              "min_coverage_for_model": pf.meta.get("min_coverage_for_model")}
    report["quality"] = C.day_quality(base, day)
    if arr.empty:
        return {**report, "status": "no data"}
    arr = F.add_trajectory(F.add_combo(arr), None)
    day0 = pd.Timestamp(day, tz="UTC").timestamp()

    # per-flight model, features exactly as at ring entry
    X = F.build(arr, pf.ref, pf.typical_hourly)
    X = X[(X.landing_t >= day0) & (X.landing_t < day0 + 86400)]
    if len(X):
        y = X.add_min
        report["per_flight"] = {
            "n": int(len(X)), "mean_actual": round(float(y.mean()), 2),
            "mae_model": round(mae(y, pf.predict(X)), 3),
            "mae_hour_mean": round(mae(y, X.hour.map(lambda h: pf.hour_mean(int(h)))), 3),
            "mae_persistence": round(mae(y, X.recent_add_mean_60.fillna(pf.meta["train_mean_min"])), 3)}
        prof = pf.meta.get("feature_profile", {})
        report["psi"] = {f: round(psi(p, X[f]), 3) for f, p in prof.items() if f in X and f not in NO_DRIFT}

    report["live"] = evaluate_live(base, day, arr)

    # 30-min forecast at the 15-min issue times of the day
    st = FC.State(arr, pd.Series(fb.meta["references_s"], dtype=float))
    T = day0 + np.arange(0, 86400, FC.STEP_S)
    typ = pd.Series({int(k): v for k, v in fb.meta["typical_hourly"].items()}).sort_index()
    yv, _ = st.target(T, 30)
    ok = np.isfinite(yv) & (T + 30 * 60 + FC.WINDOW_S <= day0 + 86400)
    if ok.any():
        pred = fb.predict(st.features(T, typ))[30][ok]
        hm = fb.meta["horizons"]["30"]
        wh = FC.window_hour(T[ok], 30)
        base_pred = np.array([hm["hour_mean_min"].get(str(h), hm["train_mean_min"]) for h in wh])
        report["forecast_30"] = {"n": int(ok.sum()), "mae_model": round(mae(yv[ok], pred), 3),
                                 "mae_hour_mean": round(mae(yv[ok], base_pred), 3)}

    # Enough data = enough landings AND complete tracks (airspace.coverage). Landings / a typical 2025 day is
    # kept in the report for reference, but it also drops when fewer flights fly (2026), so it no longer
    # decides whether the day is judged.
    trusted = bool(report["quality"] and report["quality"]["enough"])
    alerts = []
    p = report.get("per_flight")
    if trusted and p and p["mae_model"] >= p["mae_hour_mean"]:
        alerts.append(f"model did not beat the hour-of-day baseline ({p['mae_model']} vs {p['mae_hour_mean']} min)")
    ps = report.get("psi", {})
    large = sorted(f for f, v in ps.items() if v == v and v > PSI_LARGE)
    data_drift = bool(ps) and all(ps.get(f, 0) > PSI_LARGE for f in DATA_DRIFT)
    report["drift"] = {"data": data_drift, "condition_shift": [f for f in large if f not in DATA_DRIFT]}
    # Data drift is reported, not alerted: on a day with complete tracks, fewer entries mean less traffic
    # (a real change), not a collection problem. Collection problems are caught by the quality check.
    report["status"] = ("alert" if alerts else "ok") if trusted else "too little data (quality not judged)"
    report["alerts"] = alerts
    return report


def run(base: Path, day: str) -> dict:
    models = base / "models"
    pf, fb = B.load(models / "latest"), B.load_forecast(models / "forecast")
    report = evaluate_day(base, day, pf, fb)
    out = base / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{day}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "psi"}), flush=True)
    if report.get("alerts"):
        _alert(f"DXB model monitoring {day}: " + "; ".join(report["alerts"]), report)
    return report
