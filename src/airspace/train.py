"""Train + evaluate the additional-ASMA-time model, log everything to MLflow.

  python -m airspace.train [--min-coverage 550] [--arrivals data/derived/arrivals_dxb.parquet]

Steps:
1. Keep only days whose DXB landing count (importer manifest) shows near-full coverage.
2. Split by day. TEST = the frozen BENCHMARK days (BENCH, never trained on), so every run, past and
   future, is scored on exactly the same flights and runs are comparable over time. They are the
   last full-coverage period we have, so all training data lies before them (a true forecast test).
   Validation = the last days before the benchmark, train = everything earlier.
3. Reference times from TRAIN only; features at ring entry (features.build).
4. Baselines: zero (= unimpeded), hour-of-day mean, persistence (recent 60-min mean).
5. XGBoost with early stopping on validation.
6. Coverage-degradation experiment on the test days: keep each arrival with prob p, rebuild the
   features, evaluate on the arrivals still visible (as live mode would).
7. Append the benchmark result to data/models/history.jsonl (model history shown on the map).
"""

import argparse
import json
import os
from datetime import datetime, UTC
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import features as F

DUBAI_TZ = "Asia/Dubai"
BENCH = ("2025-12-21", "2025-12-31")
MAX_VAL_DAYS = 7     # frozen benchmark (test) days; never change, never train on
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
HISTORY = DATA_DIR / "models" / "history.jsonl"


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def day_coverage(data_dir: Path) -> pd.Series:
    rows = {}
    for m in (data_dir / "adsblol" / "manifest").glob("*.json"):
        s = json.loads(m.read_text())
        rows[s["day"]] = s["events"].get("DXB_landings", 0)
    return pd.Series(rows).sort_index()


def split_days(days: list[str], val_frac: float = 0.15, bench=BENCH) -> tuple[list, list, list]:
    """train / val / test(benchmark). Only days BEFORE the benchmark are used for training."""
    test = [d for d in days if bench[0] <= d <= bench[1]]
    before = [d for d in days if d < bench[0]]
    if not test or len(before) < 3:
        raise SystemExit(f"need benchmark days {bench} and >= 3 earlier full-coverage days")
    # validation is only for early stopping: cap it, so the most recent days (closest to the test period)
    # stay in training (with 189 days, 15% would have moved all of late Nov/Dec into validation)
    n_val = max(1, min(round(len(before) * val_frac), MAX_VAL_DAYS))
    return before[:-n_val], before[-n_val:], test


TRAJ = str(DATA_DIR / "derived" / "arrivals_traj_dxb.parquet")


def full_coverage_arrivals(arrivals: str, data_dir: Path, min_coverage: int,
                           traj: str | None = TRAJ) -> tuple[pd.DataFrame, list[str]]:
    cov = day_coverage(data_dir)
    days = sorted(cov[cov >= min_coverage].index)
    arr = F.add_trajectory(F.add_combo(pd.read_parquet(arrivals)), traj)
    arr["day"] = pd.to_datetime(arr.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    return arr[arr.day.isin(days)], days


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


def fit(arr: pd.DataFrame, train_days, val_days, test_days) -> dict:
    """References + features from TRAIN only, XGBoost with early stopping; returns everything needed."""
    tr_arr = arr[arr.day.isin(train_days)]
    ref = F.reference_times(tr_arr)
    typical = (pd.to_datetime(tr_arr.landing_t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.hour
               .value_counts().sort_index() / len(train_days))
    X = F.build(arr[arr.day.isin(list(train_days) + list(val_days) + list(test_days))], ref, typical)
    X["day"] = pd.to_datetime(X.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    tr, va, te = (X[X.day.isin(d)] for d in (train_days, val_days, test_days))
    hour_mean = tr.groupby("hour").add_min.mean()
    train_mean = float(tr.add_min.mean())
    model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=10, objective="reg:absoluteerror",
                             early_stopping_rounds=100, random_state=0)
    model.fit(tr[F.FEATURES], tr.add_min, eval_set=[(va[F.FEATURES], va.add_min)], verbose=False)
    return {"model": model, "ref": ref, "typical": typical, "tr": tr, "va": va, "te": te,
            "hour_mean": hour_mean, "train_mean": train_mean,
            "test": evaluate(te, model, hour_mean, train_mean), "val": evaluate(va, model, hour_mean, train_mean)}


def feature_profile(X: pd.DataFrame, features: list[str], bins: int = 10) -> dict:
    """Decile edges + share per bin of each training feature: the reference for drift (PSI) checks."""
    prof = {}
    for f in features:
        v = X[f].dropna().to_numpy(float)
        if len(v) < 50:
            continue
        edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1)
        prof[f] = {"edges": edges.round(4).tolist(), "share": (counts / counts.sum()).round(5).tolist(),
                   "missing": float(X[f].isna().mean())}
    return prof


def psi(profile: dict, v) -> float:
    """Population stability index of values v against a training profile (0 = same distribution).
    Rule of thumb (convention, not a law): < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan")
    edges, ref = np.asarray(profile["edges"]), np.asarray(profile["share"])
    cur = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(ref)) / len(v)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def history_row(meta: dict, note: str = "", **extra) -> dict:
    """One model-history line from a per-flight bundle meta (scored on the frozen benchmark)."""
    t = meta["test"]
    return {"model": "per_flight", "run_id": meta["run_id"], "note": note, "train_range": meta["train_range"],
            "train_days": meta.get("train_days"), "n_train": meta.get("n_train"), "mae_model": round(t["mae_model"], 3),
            "mae_best_baseline": round(min(t["mae_persistence"], t["mae_hour_mean"]), 3),
            "mae_hour_mean": round(t["mae_hour_mean"], 3), "mae_persistence": round(t["mae_persistence"], 3), **extra}


def append_history(row: dict, path: Path = HISTORY) -> None:
    """One line per production training run, scored on the frozen benchmark."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "benchmark": list(BENCH), **row}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550, help="min DXB landings/day to count as full coverage")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bundle-dir", default="data/models/latest")
    ap.add_argument("--note", default="", help="what changed in this run (shown in the model history)")
    ap.add_argument("--no-history", action="store_true", help="do not append to the model history")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)

    arr, days = full_coverage_arrivals(args.arrivals, data_dir, args.min_coverage)
    train_days, val_days, test_days = split_days(days, args.val_frac)
    r = fit(arr, train_days, val_days, test_days)
    model, ref, typical, tr, va, te = r["model"], r["ref"], r["typical"], r["tr"], r["va"], r["te"]
    hour_mean, train_mean = r["hour_mean"], r["train_mean"]
    res = {"val": r["val"], "test": r["test"]}

    mlflow.set_experiment("dxb-additional-asma")
    with mlflow.start_run():
        mlflow.log_params({
            "min_coverage": args.min_coverage, "train_days": len(train_days), "val_days": len(val_days),
            "test_days": len(test_days), "train_range": f"{train_days[0]}..{train_days[-1]}",
            "test_range": f"{test_days[0]}..{test_days[-1]}", "benchmark": f"{BENCH[0]}..{BENCH[1]}",
            "n_train": len(tr), "n_val": len(va), "n_test": len(te), "features": ",".join(F.FEATURES),
            "references_min": json.dumps({k: round(v / 60, 2) for k, v in ref.items()}),
        })
        mlflow.log_param("best_iteration", model.best_iteration)
        for split, m in res.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in m.items()})

        # coverage degradation on the test days
        others = arr[arr.day.isin(train_days + val_days)]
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
        logged = mlflow.xgboost.log_model(model, name="model", input_example=te[F.FEATURES].head(5))

        # serving bundle: everything the API needs to reproduce features + predictions
        run_id = mlflow.active_run().info.run_id
        bundle = Path(args.bundle_dir)
        bundle.mkdir(parents=True, exist_ok=True)
        model.save_model(bundle / "model.json")
        (bundle / "meta.json").write_text(json.dumps({
            "run_id": run_id, "model_uri": logged.model_uri, "features": F.FEATURES,
            "references_s": {k: float(v) for k, v in ref.items()},
            "typical_hourly": {int(k): float(v) for k, v in typical.items()},
            "hour_mean_min": {int(k): float(v) for k, v in hour_mean.items()},
            "train_mean_min": train_mean,
            "train_range": [train_days[0], train_days[-1]], "test_range": [test_days[0], test_days[-1]],
            "benchmark": list(BENCH), "train_days": len(train_days), "n_train": int(len(tr)),
            "train_day_list": list(train_days),
            "feature_profile": feature_profile(tr, F.FEATURES),
            "test": res["test"], "degradation": {str(p): m for p, m in degr.items()},
            "min_coverage_for_model": min_coverage_for_model(degr),
        }, indent=1))
        mlflow.log_artifacts(str(bundle), "bundle")

    if not args.no_history:
        append_history(history_row(json.loads((bundle / "meta.json").read_text()), args.note))

    print(f"days: train {len(train_days)} ({train_days[0]}..{train_days[-1]}), val {len(val_days)}, "
          f"test/benchmark {len(test_days)} ({test_days[0]}..{test_days[-1]})")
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
