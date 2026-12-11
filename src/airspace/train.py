"""Train + evaluate the additional-ASMA-time model, log everything to MLflow.

  python -m airspace.train [--min-coverage 550] [--arrivals data/derived/arrivals_dxb.parquet]

Steps:
1. Keep only days whose DXB landing count (importer manifest) shows near-full coverage.
2. Chronological split by day: train / validation / test (no shuffling: future must not leak).
3. Reference times from TRAIN only; features at ring entry (features.build).
4. Baselines: zero (= unimpeded), hour-of-day mean, persistence (recent 60-min mean).
5. XGBoost with early stopping on validation.
6. Coverage-degradation experiment on the test days: keep each arrival with prob p, rebuild the
   features, evaluate on the arrivals still visible (as live mode would).
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import features as F

DUBAI_TZ = "Asia/Dubai"


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def day_coverage(data_dir: Path) -> pd.Series:
    rows = {}
    for m in (data_dir / "adsblol" / "manifest").glob("*.json"):
        s = json.loads(m.read_text())
        rows[s["day"]] = s["events"].get("DXB_landings", 0)
    return pd.Series(rows).sort_index()


def min_coverage_for_model(degr: dict) -> float:
    """Lowest coverage level from which upwards the model beats BOTH persistence and the hour mean
    in the degradation experiment (below it, serving should fall back to the baseline)."""
    ok = 1.0
    for p in sorted(degr, key=float, reverse=True):
        m = degr[p]
        if m["mae_model"] < min(m["mae_persistence"], m["mae_hour_mean"]):
            ok = float(p)
        else:
            break
    return ok


def evaluate(X: pd.DataFrame, model, hour_mean: pd.Series, train_mean: float) -> dict:
    y = X.add_min
    return {
        "mae_zero": mae(y, 0),
        "mae_hour_mean": mae(y, X.hour.map(hour_mean).fillna(train_mean)),
        "mae_persistence": mae(y, X.recent_add_mean_60.fillna(train_mean)),
        "mae_model": mae(y, model.predict(X[F.FEATURES])),
        "n": int(len(X)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550, help="min DXB landings/day to count as full coverage")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bundle-dir", default="data/models/latest")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    cov = day_coverage(data_dir)
    days = sorted(cov[cov >= args.min_coverage].index)
    if len(days) < 5:
        raise SystemExit(f"only {len(days)} full-coverage days (>= {args.min_coverage} DXB landings); need more data")
    arr = F.add_combo(pd.read_parquet(args.arrivals))
    arr["day"] = pd.to_datetime(arr.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    arr = arr[arr.day.isin(days)]

    n_test = max(1, round(len(days) * args.test_frac))
    n_val = max(1, round(len(days) * args.val_frac))
    test_days, val_days, train_days = days[-n_test:], days[-n_test - n_val:-n_test], days[:-n_test - n_val]
    ref = F.reference_times(arr[arr.day.isin(train_days)])
    tr_arr = arr[arr.day.isin(train_days)]
    typical = (pd.to_datetime(tr_arr.landing_t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.hour
               .value_counts().sort_index() / len(train_days))

    X = F.build(arr, ref, typical)
    X["day"] = pd.to_datetime(X.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    tr, va, te = (X[X.day.isin(d)] for d in (train_days, val_days, test_days))
    hour_mean = tr.groupby("hour").add_min.mean()
    train_mean = float(tr.add_min.mean())

    mlflow.set_experiment("dxb-additional-asma")
    with mlflow.start_run():
        mlflow.log_params({
            "min_coverage": args.min_coverage, "train_days": len(train_days), "val_days": len(val_days),
            "test_days": len(test_days), "train_range": f"{train_days[0]}..{train_days[-1]}",
            "test_range": f"{test_days[0]}..{test_days[-1]}", "n_train": len(tr), "n_val": len(va),
            "n_test": len(te), "features": ",".join(F.FEATURES),
            "references_min": json.dumps({k: round(v / 60, 2) for k, v in ref.items()}),
        })
        model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=10, objective="reg:absoluteerror",
                                 early_stopping_rounds=100, random_state=0)
        model.fit(tr[F.FEATURES], tr.add_min, eval_set=[(va[F.FEATURES], va.add_min)], verbose=False)
        mlflow.log_param("best_iteration", model.best_iteration)

        res = {"val": evaluate(va, model, hour_mean, train_mean), "test": evaluate(te, model, hour_mean, train_mean)}
        for split, m in res.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in m.items()})

        # coverage degradation on the test days
        others = arr[~arr.day.isin(test_days)]
        test_arr = arr[arr.day.isin(test_days)]
        degr = {}
        for p in (1.0, 0.75, 0.5, 0.25):
            ms = []
            for seed in range(args.seeds if p < 1 else 1):
                keep = np.random.default_rng(seed).random(len(test_arr)) < p
                Xd = F.build(pd.concat([others, test_arr[keep]]), ref, typical)
                Xd["day"] = pd.to_datetime(Xd.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
                ms.append(evaluate(Xd[Xd.day.isin(test_days)], model, hour_mean, train_mean))
            degr[p] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            mlflow.log_metrics({f"cov{int(p*100)}_{k}": v for k, v in degr[p].items()})

        imp = pd.Series(model.feature_importances_, index=F.FEATURES).sort_values(ascending=False)
        mlflow.log_dict(imp.round(4).to_dict(), "feature_importance.json")
        mlflow.xgboost.log_model(model, name="model", input_example=te[F.FEATURES].head(5))

        # serving bundle: everything the API needs to reproduce features + predictions
        run_id = mlflow.active_run().info.run_id
        bundle = Path(args.bundle_dir)
        bundle.mkdir(parents=True, exist_ok=True)
        model.save_model(bundle / "model.json")
        (bundle / "meta.json").write_text(json.dumps({
            "run_id": run_id, "features": F.FEATURES,
            "references_s": {k: float(v) for k, v in ref.items()},
            "typical_hourly": {int(k): float(v) for k, v in typical.items()},
            "hour_mean_min": {int(k): float(v) for k, v in hour_mean.items()},
            "train_mean_min": train_mean,
            "train_range": [train_days[0], train_days[-1]], "test_range": [test_days[0], test_days[-1]],
            "test": res["test"], "degradation": {str(p): m for p, m in degr.items()},
            "min_coverage_for_model": min_coverage_for_model(degr),
        }, indent=1))
        mlflow.log_artifacts(str(bundle), "bundle")

    print(f"days: train {len(train_days)} ({train_days[0]}..{train_days[-1]}), val {len(val_days)}, "
          f"test {len(test_days)} ({test_days[0]}..{test_days[-1]})")
    print(f"rows: train {len(tr)}, val {len(va)}, test {len(te)}; label mean (train) {train_mean:.2f} min")
    print("references (min):", {k: round(v / 60, 1) for k, v in ref.items()})
    for split, m in res.items():
        print(f"{split:5s} MAE  zero {m['mae_zero']:.2f}  hour-mean {m['mae_hour_mean']:.2f}  "
              f"persistence {m['mae_persistence']:.2f}  MODEL {m['mae_model']:.2f}  (n={m['n']})")
    print("coverage degradation on test (MAE, min):")
    for p, m in degr.items():
        print(f"  keep {p:.0%}: model {m['mae_model']:.2f}  persistence {m['mae_persistence']:.2f}  "
              f"hour-mean {m['mae_hour_mean']:.2f}  zero {m['mae_zero']:.2f}  (n={m['n']:.0f})")
    print("feature importance:", imp.round(3).head(8).to_dict())


if __name__ == "__main__":
    main()
