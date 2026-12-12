"""Congestion forecast (early warning): at issue time t, predict the mean additional ASMA time of
the arrivals that will ENTER the 40 NM ring in a future 30-min window [t+H, t+H+30 min), H in HORIZONS.

  python -m airspace.forecast [--min-coverage 550]

Why a second model: the per-flight model (airspace.train) predicts at ring entry, i.e. only ~17 min
(median) before landing. This one looks 30-60 / 60-90 min ahead, using only what is known at t:
traffic now, recent additional times of flights that have already landed, their trend, runway
direction, time of day, coverage. No schedules (we have none), so it cannot see a bank coming
that has not started yet; the time-of-day features carry the typical daily pattern.

Same evaluation rules as train.py (train / selection / report days, refit on train + selection,
references only from the days a model is fitted on);
targets whose window crosses into another split are dropped. Also evaluated as a warning system:
"Heavy or worse" (window mean >= P75 of training windows) as an event, precision/recall vs baselines.
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import features as F
from airspace.train import (
    BENCH, SELECT, append_history, full_coverage_arrivals, mae, min_coverage_for_model, params, split_days,
)

DUBAI_TZ = "Asia/Dubai"
HORIZONS = (30, 60)        # minutes from issue time to the start of the target window
WINDOW_S = 1800
STEP_S = 900               # issue times every 15 min
MIN_FLIGHTS = 3            # target windows with fewer labelled arrivals are too noisy
LEVELS = ("Normal", "Elevated", "Heavy", "Severe")   # cut at P50 / P75 / P90 of training windows

FEATURES = [
    "hour_sin", "hour_cos", "dow", "n_in_ring", "n_entered_15", "n_entered_30", "n_entered_60",
    "entered_trend_30", "n_landed_30", "n_landed_60", "recent_add_mean_30", "recent_add_mean_60",
    "recent_add_n_60", "recent_add_trend", "landing_dir_12", "coverage_ratio_3h",
    "n_holding_15", "recent_hold_min_60",
]


class State:
    """Arrivals table prepared for fast window queries (all arrays sorted)."""

    def __init__(self, arr: pd.DataFrame, ref: pd.Series):
        a = arr.sort_values("landing_t").reset_index(drop=True)
        if "hold_done_t" not in a:
            a = F.add_trajectory(a, None)
        self.land = a.landing_t.to_numpy(float)
        self.hold = F.Holding(a)
        hm = (a.hold_s / 60).to_numpy(float)
        self.cs_hold = np.concatenate([[0], np.cumsum(np.where(np.isfinite(hm), hm, 0))])
        self.cn_hold = np.concatenate([[0], np.cumsum(np.isfinite(hm))])
        self.entry_sorted = np.sort(a.entry_t.fillna(a.landing_t - F.TYPICAL_TRANSIT_S).to_numpy(float))
        add = np.where(a.valid & a.combo.isin(ref.index), (a.transit_s - a.combo.map(ref)) / 60, np.nan)
        known = np.isfinite(add)
        # cumulative sums over landing order -> mean additional time of flights LANDED in a window
        self.cs_land = np.concatenate([[0], np.cumsum(np.where(known, add, 0))])
        self.cn_land = np.concatenate([[0], np.cumsum(known)])
        self.dir12 = np.array([str(r).startswith("12") for r in a.runway], float)
        # labelled flights by ENTRY time -> targets
        e = a.entry_t.to_numpy(float)[known]
        o = np.argsort(e)
        self.lab_entry, lab_add = e[o], add[known][o]
        self.cs_lab = np.concatenate([[0], np.cumsum(lab_add)])

    def _landed_mean(self, lo_t, hi_t):
        lo, hi = np.searchsorted(self.land, lo_t), np.searchsorted(self.land, hi_t)
        n = self.cn_land[hi] - self.cn_land[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (self.cs_land[hi] - self.cs_land[lo]) / n, np.nan), n

    def _hold_mean(self, lo_t, hi_t):
        lo, hi = np.searchsorted(self.land, lo_t), np.searchsorted(self.land, hi_t)
        n = self.cn_hold[hi] - self.cn_hold[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (self.cs_hold[hi] - self.cs_hold[lo]) / n, np.nan)

    def features(self, T: np.ndarray, typical_hourly: pd.Series) -> pd.DataFrame:
        T = np.asarray(T, float)
        landed = lambda w: np.searchsorted(self.land, T) - np.searchsorted(self.land, T - w)
        # flights that entered the ring in [T - a, T - b)
        entered = lambda a, b: np.searchsorted(self.entry_sorted, T - b) - np.searchsorted(self.entry_sorted, T - a)
        m30, _ = self._landed_mean(T - 1800, T)
        m60, n60 = self._landed_mean(T - 3600, T)
        m_prev, _ = self._landed_mean(T - 3600, T - 1800)
        last = np.searchsorted(self.land, T) - 1
        X = pd.DataFrame({
            "t": T,
            # in the ring now: entered before T and not yet landed (every flight enters before it lands)
            "n_in_ring": np.searchsorted(self.entry_sorted, T) - np.searchsorted(self.land, T, side="right"),
            "n_entered_15": entered(900, 0), "n_entered_30": entered(1800, 0), "n_entered_60": entered(3600, 0),
            "entered_trend_30": entered(1800, 0) - entered(3600, 1800),
            "n_landed_30": landed(1800), "n_landed_60": landed(3600),
            "recent_add_mean_30": m30, "recent_add_mean_60": m60, "recent_add_n_60": n60,
            "recent_add_trend": m30 - m_prev,
            "landing_dir_12": np.where(last >= 0, self.dir12[np.maximum(last, 0)], np.nan),
            "n_holding_15": self.hold.n_holding(T),
            "recent_hold_min_60": self._hold_mean(T - 3600, T),
        })
        local = pd.to_datetime(X.t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ)
        hour = local.dt.hour + local.dt.minute / 60
        X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        X["dow"] = local.dt.day_of_week
        X["hour"] = local.dt.hour
        exp = sum(typical_hourly.reindex([(h - k) % 24 for h in X.hour]).to_numpy() for k in (1, 2, 3))
        X["coverage_ratio_3h"] = landed(3 * 3600) / exp
        return X

    def target(self, T: np.ndarray, horizon_min: int) -> tuple[np.ndarray, np.ndarray]:
        lo = np.searchsorted(self.lab_entry, T + horizon_min * 60)
        hi = np.searchsorted(self.lab_entry, T + horizon_min * 60 + WINDOW_S)
        n = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n >= MIN_FLIGHTS, (self.cs_lab[hi] - self.cs_lab[lo]) / n, np.nan), n


def window_hour(T, horizon_min):
    return pd.to_datetime(np.asarray(T) + horizon_min * 60, unit="s", utc=True).tz_convert(DUBAI_TZ).hour


def warn_scores(y, p, thr):
    ev, al = np.asarray(y) >= thr, np.asarray(p) >= thr
    tp = int((ev & al).sum())
    prec = tp / al.sum() if al.sum() else float("nan")
    rec = tp / ev.sum() if ev.sum() else float("nan")
    return {"precision": float(prec), "recall": float(rec), "events": int(ev.sum()), "alarms": int(al.sum())}


def prepare(arr: pd.DataFrame, fit_days, score_days) -> dict:
    """References/typical from fit_days only; features at every issue time of fit_days + score_days."""
    split_of = {**{d: "fit" for d in fit_days}, **{d: "score" for d in score_days}}
    tr_arr = arr[arr.day.isin(fit_days)]
    ref = F.reference_times(tr_arr)
    typical = (pd.to_datetime(tr_arr.landing_t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.hour
               .value_counts().sort_index() / len(fit_days))
    days = list(fit_days) + list(score_days)
    st = State(arr[arr.day.isin(days)], ref)
    T = np.array([pd.Timestamp(d, tz="UTC").timestamp() + k * STEP_S for d in days for k in range(86400 // STEP_S)])
    X = st.features(T, typical)
    X["split"] = pd.to_datetime(X.t, unit="s", utc=True).dt.strftime("%Y-%m-%d").map(split_of)
    return {"st": st, "T": T, "X": X, "split_of": split_of, "ref": ref, "typical": typical}


def horizon_splits(P: dict, H: int):
    """fit/score rows with target y for horizon H; windows crossing into the other split dropped."""
    T, X, split_of = P["T"], P["X"], P["split_of"]
    y, _ = P["st"].target(T, H)
    end_day = pd.to_datetime(T + H * 60 + WINDOW_S, unit="s", utc=True).strftime("%Y-%m-%d")
    ok = np.isfinite(y) & (X.split.to_numpy() == pd.Series(end_day).map(split_of).to_numpy())
    D = X[ok].assign(y=y[ok], whour=window_hour(T[ok], H))
    return tuple(D[D.split == s] for s in ("fit", "score"))


def fit_model(tr: pd.DataFrame, va: pd.DataFrame | None = None, n_trees: int | None = None,
              p: dict | None = None) -> xgb.XGBRegressor:
    """With va: early stopping on it (selection). Without: fixed n_trees (final refit)."""
    p = p or params("forecast")
    if va is not None:
        model = xgb.XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", early_stopping_rounds=100,
                                 random_state=0, **p)
        model.fit(tr[FEATURES], tr.y, eval_set=[(va[FEATURES], va.y)], verbose=False)
    else:
        model = xgb.XGBRegressor(n_estimators=n_trees, objective="reg:absoluteerror", random_state=0, **p)
        model.fit(tr[FEATURES], tr.y, verbose=False)
    return model


def fit_select(P_sel: dict, H: int, p: dict | None = None) -> dict:
    """Selection model for horizon H: train on TRAIN, early stopping + score on SELECT."""
    tr, se = horizon_splits(P_sel, H)
    heavy = float(np.percentile(tr.y, 75))
    model = fit_model(tr, se, p=p)
    res = evaluate(se, model, tr.groupby("whour").y.mean(), float(tr.y.mean()), heavy)
    return {"model": model, "best_iteration": int(model.best_iteration), "selection": res}


def evaluate(S: pd.DataFrame, model, hour_mean: pd.Series, train_mean: float, heavy: float) -> dict:
    preds = {"zero": np.zeros(len(S)), "hour_mean": S.whour.map(hour_mean).fillna(train_mean).to_numpy(),
             "persistence": S.recent_add_mean_60.fillna(train_mean).to_numpy(),
             "model": model.predict(S[FEATURES])}
    r = {f"mae_{k}": mae(S.y, p) for k, p in preds.items()}
    r["n"] = int(len(S))
    r["warn_heavy"] = {k: warn_scores(S.y, p, heavy) for k, p in preds.items() if k != "zero"}
    return r


def history_row(meta: dict, note: str = "", **extra) -> dict:
    """One model-history line from a forecast bundle meta (H=30: selection + report scores)."""
    h = meta["horizons"]["30"]
    t, s = h["test"], h.get("selection")
    return {"model": "forecast_30_60", "run_id": meta["run_id"], "note": note, "train_range": meta["train_range"],
            "train_days": meta.get("train_days"), "n_train": h["n_train"],
            "mae_select": round(s["mae_model"], 3) if s else None, "mae_model": round(t["mae_model"], 3),
            "mae_best_baseline": round(min(t["mae_persistence"], t["mae_hour_mean"]), 3),
            "mae_hour_mean": round(t["mae_hour_mean"], 3), "mae_persistence": round(t["mae_persistence"], 3),
            "warn_precision": round(t["warn_heavy"]["model"]["precision"], 3),
            "warn_recall": round(t["warn_heavy"]["model"]["recall"], 3), **extra}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bundle-dir", default="data/models/forecast")
    ap.add_argument("--note", default="", help="what changed in this run (shown in the model history)")
    ap.add_argument("--no-history", action="store_true")
    args = ap.parse_args(argv)

    arr, days = full_coverage_arrivals(args.arrivals, Path(args.data_dir), args.min_coverage)
    train_days, sel_days, test_days = split_days(days)
    fit_days = train_days + sel_days
    p = params("forecast")
    P_sel = prepare(arr, train_days, sel_days)     # selection: references from TRAIN, scored on SELECT
    P = prepare(arr, fit_days, test_days)          # final: references from TRAIN + SELECT, scored on REPORT
    ref, typical = P["ref"], P["typical"]

    mlflow.set_experiment("dxb-congestion-forecast")
    out = {"horizons": {}}
    with mlflow.start_run():
        mlflow.log_params({"min_coverage": args.min_coverage, "train_range": f"{train_days[0]}..{train_days[-1]}",
                           "select": f"{SELECT[0]}..{SELECT[1]}", "report": f"{BENCH[0]}..{BENCH[1]}",
                           "step_s": STEP_S, "window_s": WINDOW_S, "min_flights": MIN_FLIGHTS,
                           "features": ",".join(FEATURES), **p})
        thresholds = None
        model_uris = {}
        for H in HORIZONS:
            s = fit_select(P_sel, H, p)
            tr, te = horizon_splits(P, H)
            if thresholds is None:   # alert levels from the distribution of the final model's training windows
                thresholds = {k: float(np.percentile(tr.y, q)) for k, q in (("p50", 50), ("p75", 75), ("p90", 90))}
            hour_mean = tr.groupby("whour").y.mean()
            train_mean = float(tr.y.mean())
            model = fit_model(tr, n_trees=s["best_iteration"] + 1, p=p)
            ev = lambda S: evaluate(S, model, hour_mean, train_mean, thresholds["p75"])
            res = {"selection": s["selection"], "test": ev(te)}
            # coverage degradation on the report days (features AND targets from the visible flights only)
            degr = {}
            others, test_arr = arr[arr.day.isin(fit_days)], arr[arr.day.isin(test_days)]
            for q in (1.0, 0.75, 0.5, 0.25):
                ms = []
                for seed in range(args.seeds if q < 1 else 1):
                    keep = np.random.default_rng(seed).random(len(test_arr)) < q
                    sd = State(pd.concat([others, test_arr[keep]]), ref)
                    Td = te.t.to_numpy()
                    Xd = sd.features(Td, typical)
                    yd, _ = sd.target(Td, H)
                    okd = np.isfinite(yd)
                    Sd = Xd[okd].assign(y=yd[okd], whour=window_hour(Td[okd], H))
                    ms.append({k: v for k, v in ev(Sd).items() if k != "warn_heavy"})
                degr[str(q)] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

            for split, m in res.items():
                mlflow.log_metrics({f"h{H}_{split}_{k}": v for k, v in m.items() if not isinstance(v, dict)})
                for k, w in m["warn_heavy"].items():
                    mlflow.log_metrics({f"h{H}_{split}_warn_{k}_{st}": v for st, v in w.items()})
            for q, m in degr.items():
                mlflow.log_metrics({f"h{H}_cov{int(float(q) * 100)}_{k}": v for k, v in m.items()})
            imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
            mlflow.log_dict(imp.round(4).to_dict(), f"feature_importance_h{H}.json")

            bundle = Path(args.bundle_dir)
            bundle.mkdir(parents=True, exist_ok=True)
            model.save_model(bundle / f"model_h{H}.json")
            model_uris[str(H)] = mlflow.xgboost.log_model(model, name=f"model_h{H}",
                                                          input_example=te[FEATURES].head(5)).model_uri
            out["horizons"][str(H)] = {"test": res["test"], "selection": res["selection"], "degradation": degr,
                                      "hour_mean_min": {int(k): float(v) for k, v in hour_mean.items()},
                                      "train_mean_min": train_mean, "n_train": int(len(tr)),
                                      "best_iteration": s["best_iteration"],
                                      "importance": imp.round(3).head(8).to_dict(),
                                      "min_coverage_for_model": min_coverage_for_model(degr)}

        run_id = mlflow.active_run().info.run_id
        out.update({"run_id": run_id, "model_uris": model_uris, "features": FEATURES, "params": p,
                    "levels": LEVELS, "thresholds_min": thresholds,
                    "window_s": WINDOW_S, "references_s": {k: float(v) for k, v in ref.items()},
                    "typical_hourly": {int(k): float(v) for k, v in typical.items()},
                    "train_range": [fit_days[0], fit_days[-1]], "select_range": list(SELECT),
                    "test_range": [test_days[0], test_days[-1]], "benchmark": list(BENCH),
                    "train_days": len(fit_days)})
        (Path(args.bundle_dir) / "meta.json").write_text(json.dumps(out, indent=1))
        mlflow.log_artifacts(args.bundle_dir, "bundle")

    if not args.no_history:
        append_history(history_row(out, args.note))

    print(f"days: train {len(train_days)} ({train_days[0]}..{train_days[-1]}), selection {len(sel_days)}, "
          f"report {len(test_days)} ({test_days[0]}..{test_days[-1]})")
    print("alert thresholds (min, P50/P75/P90 of training 30-min windows):", {k: round(v, 1) for k, v in thresholds.items()})
    for H, h in out["horizons"].items():
        t = h["test"]
        print(f"\nH={H}: selection MAE {h['selection']['mae_model']:.2f}")
        print(f"H={H}: window starts {H} min ahead (n test {t['n']}, train {h['n_train']})")
        print(f"  test MAE  zero {t['mae_zero']:.2f}  hour-mean {t['mae_hour_mean']:.2f}  "
              f"persistence {t['mae_persistence']:.2f}  MODEL {t['mae_model']:.2f}")
        for k, w in t["warn_heavy"].items():
            print(f"  heavy+ alarm {k:11s} precision {w['precision']:.2f}  recall {w['recall']:.2f}  "
                  f"(events {w['events']}, alarms {w['alarms']})")
        print("  degradation (model / persistence / hour-mean):",
              {p: f"{m['mae_model']:.2f}/{m['mae_persistence']:.2f}/{m['mae_hour_mean']:.2f}"
               for p, m in h["degradation"].items()})
        print("  top features:", h["importance"])


if __name__ == "__main__":
    main()
