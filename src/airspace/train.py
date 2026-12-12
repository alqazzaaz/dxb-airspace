"""Train + evaluate the additional-ASMA-time model, log everything to MLflow.

  python -m airspace.train [--min-coverage 550] [--arrivals data/derived/arrivals_dxb.parquet]

Evaluation rules (decided 2026-12-12, see CLAUDE.md):
- Usable days: DXB landing count shows near-full coverage (>= min_coverage) AND >= MIN_VALID_SHARE of
  the day's arrivals got a valid label (weak tracking, e.g. March 2025, is excluded). The report days are
  kept as they are, so the report period never changes.
- TRAIN = usable days before the selection period.
- SELECT (30 Nov - 20 Dec 2025) = early stopping + EVERY decision (features, tuning, promotion gate).
- REPORT (21 - 31 Dec 2025) = the final, held-out score. Never used to decide anything; all training
  data lies before it (a true "predict the future" test).
- The served model is refit on TRAIN + SELECT with the number of trees chosen on SELECT (standard
  refit), then scored once on REPORT.
Reference times always come from the training data of the model in question (train-only for the
selection model, train + selection for the final model), never from the days being scored.
Coverage-degradation experiment on the report days. Hyperparameters: src/airspace/params.json (tuned on
the selection period only, airspace.tune).
"""

import argparse
import json
import os
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import features as F

DUBAI_TZ = "Asia/Dubai"
SELECT = ("2025-11-30", "2025-12-20")   # selection period: all decisions
BENCH = ("2025-12-21", "2025-12-31")    # report period: final score only, never decides anything
MIN_VALID_SHARE = 0.6                   # day filter: share of arrivals with a valid label
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
HISTORY = DATA_DIR / "models" / "history.jsonl"
TRAJ = str(DATA_DIR / "derived" / "arrivals_traj_dxb.parquet")


def params(model: str) -> dict:
    """Versioned hyperparameters (changed only by a tuning run on the selection period)."""
    return json.loads(resources.files("airspace.data").joinpath("params.json").read_text("utf-8"))[model]


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def day_coverage(data_dir: Path) -> pd.Series:
    rows = {}
    for m in (data_dir / "adsblol" / "manifest").glob("*.json"):
        s = json.loads(m.read_text())
        rows[s["day"]] = s["events"].get("DXB_landings", 0)
    return pd.Series(rows).sort_index()


def split_days(days: list[str], select=SELECT, bench=BENCH) -> tuple[list, list, list]:
    """train / selection / report. Training only uses days before the selection period."""
    sel = [d for d in days if select[0] <= d <= select[1]]
    test = [d for d in days if bench[0] <= d <= bench[1]]
    train = [d for d in days if d < select[0]]
    if not test or not sel or len(train) < 3:
        raise SystemExit(f"need report days {bench}, selection days {select} and >= 3 earlier usable days")
    return train, sel, test


def full_coverage_arrivals(arrivals: str, data_dir: Path, min_coverage: int,
                           traj: str | None = TRAJ) -> tuple[pd.DataFrame, list[str]]:
    """Arrivals of the usable days (coverage + label-validity filter; report days always kept)."""
    cov = day_coverage(data_dir)
    arr = F.add_trajectory(F.add_combo(pd.read_parquet(arrivals)), traj)
    arr["day"] = pd.to_datetime(arr.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    valid_share = arr.groupby("day").valid.mean()
    days = sorted(d for d in cov[cov >= min_coverage].index
                  if valid_share.get(d, 0) >= MIN_VALID_SHARE or BENCH[0] <= d <= BENCH[1])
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


def _prepare(arr, fit_days, score_days):
    """References/typical from fit_days only; features for fit_days + score_days."""
    fa = arr[arr.day.isin(fit_days)]
    ref = F.reference_times(fa)
    typical = (pd.to_datetime(fa.landing_t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ).dt.hour
               .value_counts().sort_index() / len(fit_days))
    X = F.build(arr[arr.day.isin(list(fit_days) + list(score_days))], ref, typical)
    X["day"] = pd.to_datetime(X.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    return ref, typical, X


def fit_select(arr, train_days, sel_days, p: dict | None = None) -> dict:
    """Selection model: train on TRAIN, early stopping + score on SELECT. Used by the gate, tuning and
    the learning curve. Never touches the report days."""
    p = p or params("per_flight")
    ref, typical, X = _prepare(arr, train_days, sel_days)
    tr, se = X[X.day.isin(train_days)], X[X.day.isin(sel_days)]
    hour_mean, train_mean = tr.groupby("hour").add_min.mean(), float(tr.add_min.mean())
    model = xgb.XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", early_stopping_rounds=100,
                             random_state=0, **p)
    model.fit(tr[F.FEATURES], tr.add_min, eval_set=[(se[F.FEATURES], se.add_min)], verbose=False)
    return {"model": model, "best_iteration": int(model.best_iteration), "n_train": int(len(tr)),
            "selection": evaluate(se, model, hour_mean, train_mean)}


def fit_final(arr, fit_days, test_days, n_trees: int, p: dict | None = None) -> dict:
    """Final model: refit on TRAIN + SELECT with the tree count chosen on SELECT; score on REPORT."""
    p = p or params("per_flight")
    ref, typical, X = _prepare(arr, fit_days, test_days)
    tr, te = X[X.day.isin(fit_days)], X[X.day.isin(test_days)]
    hour_mean, train_mean = tr.groupby("hour").add_min.mean(), float(tr.add_min.mean())
    model = xgb.XGBRegressor(n_estimators=n_trees, objective="reg:absoluteerror", random_state=0, **p)
    model.fit(tr[F.FEATURES], tr.add_min, verbose=False)
    return {"model": model, "ref": ref, "typical": typical, "tr": tr, "te": te, "hour_mean": hour_mean,
            "train_mean": train_mean, "test": evaluate(te, model, hour_mean, train_mean)}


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
    """One model-history line from a per-flight bundle meta (selection + report scores)."""
    t, s = meta["test"], meta.get("selection", {})
    return {"model": "per_flight", "run_id": meta["run_id"], "note": note, "train_range": meta["train_range"],
            "train_days": meta.get("train_days"), "n_train": meta.get("n_train"),
            "mae_select": round(s["mae_model"], 3) if s else None, "mae_model": round(t["mae_model"], 3),
            "mae_best_baseline": round(min(t["mae_persistence"], t["mae_hour_mean"]), 3),
            "mae_hour_mean": round(t["mae_hour_mean"], 3), "mae_persistence": round(t["mae_persistence"], 3), **extra}


def append_history(row: dict, path: Path = HISTORY) -> None:
    """One line per production training run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "benchmark": list(BENCH),
           "select": list(SELECT), **row}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550, help="min DXB landings/day to count as full coverage")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bundle-dir", default="data/models/latest")
    ap.add_argument("--note", default="", help="what changed in this run (shown in the model history)")
    ap.add_argument("--no-history", action="store_true", help="do not append to the model history")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)

    arr, days = full_coverage_arrivals(args.arrivals, data_dir, args.min_coverage)
    train_days, sel_days, test_days = split_days(days)
    p = params("per_flight")
    s = fit_select(arr, train_days, sel_days, p)
    fit_days = train_days + sel_days
    r = fit_final(arr, fit_days, test_days, s["best_iteration"] + 1, p)
    model, ref, typical, tr, te = r["model"], r["ref"], r["typical"], r["tr"], r["te"]
    hour_mean, train_mean = r["hour_mean"], r["train_mean"]
    res = {"selection": s["selection"], "test": r["test"]}

    mlflow.set_experiment("dxb-additional-asma")
    with mlflow.start_run():
        mlflow.log_params({
            "min_coverage": args.min_coverage, "min_valid_share": MIN_VALID_SHARE,
            "train_days": len(train_days), "select_days": len(sel_days), "test_days": len(test_days),
            "train_range": f"{train_days[0]}..{train_days[-1]}", "select": f"{SELECT[0]}..{SELECT[1]}",
            "report": f"{BENCH[0]}..{BENCH[1]}", "n_fit": len(tr), "n_test": len(te),
            "best_iteration": s["best_iteration"], "features": ",".join(F.FEATURES), **p,
            "references_min": json.dumps({k: round(v / 60, 2) for k, v in ref.items()}),
        })
        for split, m in res.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in m.items()})

        # coverage degradation on the report days (features rebuilt from the visible arrivals only)
        others, test_arr = arr[arr.day.isin(fit_days)], arr[arr.day.isin(test_days)]
        degr = {}
        for q in (1.0, 0.75, 0.5, 0.25):
            ms = []
            for seed in range(args.seeds if q < 1 else 1):
                keep = np.random.default_rng(seed).random(len(test_arr)) < q
                Xd = F.build(pd.concat([others, test_arr[keep]]), ref, typical)
                Xd["day"] = pd.to_datetime(Xd.landing_t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
                ms.append(evaluate(Xd[Xd.day.isin(test_days)], model, hour_mean, train_mean))
            degr[q] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            mlflow.log_metrics({f"cov{int(q * 100)}_{k}": v for k, v in degr[q].items()})

        imp = pd.Series(model.feature_importances_, index=F.FEATURES).sort_values(ascending=False)
        mlflow.log_dict(imp.round(4).to_dict(), "feature_importance.json")
        logged = mlflow.xgboost.log_model(model, name="model", input_example=te[F.FEATURES].head(5))

        # serving bundle: everything the API needs to reproduce features + predictions
        run_id = mlflow.active_run().info.run_id
        bundle = Path(args.bundle_dir)
        bundle.mkdir(parents=True, exist_ok=True)
        model.save_model(bundle / "model.json")
        (bundle / "meta.json").write_text(json.dumps({
            "run_id": run_id, "model_uri": logged.model_uri, "features": F.FEATURES, "params": p,
            "references_s": {k: float(v) for k, v in ref.items()},
            "typical_hourly": {int(k): float(v) for k, v in typical.items()},
            "hour_mean_min": {int(k): float(v) for k, v in hour_mean.items()},
            "train_mean_min": train_mean,
            "train_range": [fit_days[0], fit_days[-1]], "select_range": list(SELECT),
            "test_range": [test_days[0], test_days[-1]], "benchmark": list(BENCH),
            "train_days": len(fit_days), "n_train": int(len(tr)), "train_day_list": list(fit_days),
            "best_iteration": s["best_iteration"], "feature_profile": feature_profile(tr, F.FEATURES),
            "selection": s["selection"], "test": r["test"], "degradation": {str(q): m for q, m in degr.items()},
            "min_coverage_for_model": min_coverage_for_model(degr),
        }, indent=1))
        mlflow.log_artifacts(str(bundle), "bundle")

    if not args.no_history:
        append_history(history_row(json.loads((bundle / "meta.json").read_text()), args.note))

    print(f"days: train {len(train_days)} ({train_days[0]}..{train_days[-1]}), selection {len(sel_days)}, "
          f"report {len(test_days)} ({test_days[0]}..{test_days[-1]}); trees {s['best_iteration'] + 1}")
    for split, m in res.items():
        print(f"{split:9s} MAE  zero {m['mae_zero']:.2f}  hour-mean {m['mae_hour_mean']:.2f}  "
              f"persistence {m['mae_persistence']:.2f}  MODEL {m['mae_model']:.2f}  (n={m['n']})")
    print("coverage degradation on report days (MAE, min):")
    for q, m in degr.items():
        print(f"  keep {q:.0%}: model {m['mae_model']:.2f}  persistence {m['mae_persistence']:.2f}  "
              f"hour-mean {m['mae_hour_mean']:.2f}  (n={m['n']:.0f})")
    print("feature importance:", imp.round(3).head(8).to_dict())


if __name__ == "__main__":
    main()
