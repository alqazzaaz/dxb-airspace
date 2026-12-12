"""Walk-forward backtest by month: does the model hold up outside late December?

  python -m airspace.backtest [--min-train-days 30] [--out data/models/backtest.json]

For every usable month before the selection period (train.SELECT), train on ALL usable days before that
month (expanding window), early-stop on the last VAL_DAYS of them, and score the whole month. Reference
times come from the training days only, exactly as in production. The selection and report periods are
never used, so the backtest cannot leak into the final, reported number.

Reported per month (per-flight model and the 30-min forecast):
- MAE of the model and of the simple rules (persistence, hour-of-day mean)
- 95 % bootstrap confidence intervals, resampling whole DAYS (flights on one day are not independent)
- the model's gain over the best simple rule, with its own interval
Plus, pooled over all months: error by hour of day, error by coverage level, and the worst days.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import features as F
from airspace import forecast as FC
from airspace.train import SELECT, _prepare, day_coverage, full_coverage_arrivals, params

VAL_DAYS = 7
N_BOOT = 1000


def boot_ci(df: pd.DataFrame, col_err: str, n: int = N_BOOT, seed: int = 0) -> list[float]:
    """95 % CI of the mean absolute error, resampling days (cluster bootstrap)."""
    g = df.groupby("day")[col_err].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    vals = s[idx].sum(1) / c[idx].sum(1)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def score(df: pd.DataFrame, y: str, preds: dict[str, str]) -> dict:
    """MAE + day-bootstrap CI per predictor, and the gain of the model over the best simple rule."""
    out = {"n": int(len(df)), "days": int(df.day.nunique()), "label_mean": round(float(df[y].mean()), 3)}
    for name, col in preds.items():
        df[f"err_{name}"] = (df[y] - df[col]).abs()
        out[f"mae_{name}"] = round(float(df[f"err_{name}"].mean()), 3)
        out[f"ci_{name}"] = boot_ci(df, f"err_{name}")
    best = min(("persistence", "hour_mean"), key=lambda k: out[f"mae_{k}"])
    df["gain"] = df[f"err_{best}"] - df["err_model"]
    out["best_rule"] = best
    out["gain_vs_best"] = round(float(df.gain.mean()), 3)
    out["ci_gain"] = boot_ci(df, "gain")
    return out


def per_flight_fold(arr, fit_days, val_days, test_days, p):
    ref, typical, X = _prepare(arr, fit_days + val_days, test_days)
    tr, va, te = (X[X.day.isin(d)].copy() for d in (fit_days, val_days, test_days))
    m = xgb.XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", early_stopping_rounds=100,
                         random_state=0, **p)
    m.fit(tr[F.FEATURES], tr.add_min, eval_set=[(va[F.FEATURES], va.add_min)], verbose=False)
    fit = pd.concat([tr, va])
    hour_mean, mean = fit.groupby("hour").add_min.mean(), float(fit.add_min.mean())
    te["p_model"] = m.predict(te[F.FEATURES])
    te["p_persistence"] = te.recent_add_mean_60.fillna(mean)
    te["p_hour_mean"] = te.hour.map(hour_mean).fillna(mean)
    return te


def forecast_fold(arr, fit_days, val_days, test_days, p):
    P_sel = FC.prepare(arr, fit_days, val_days)
    s = FC.fit_select(P_sel, 30, p)
    P = FC.prepare(arr, fit_days, test_days)
    tr, te = FC.horizon_splits(P, 30)
    te = te.copy()
    hour_mean, mean = tr.groupby("whour").y.mean(), float(tr.y.mean())
    te["day"] = pd.to_datetime(te.t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    te["p_model"] = s["model"].predict(te[FC.FEATURES])
    te["p_persistence"] = te.recent_add_mean_60.fillna(mean)
    te["p_hour_mean"] = te.whour.map(hour_mean).fillna(mean)
    return te


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550)
    ap.add_argument("--min-train-days", type=int, default=30)
    ap.add_argument("--no-forecast", action="store_true")
    ap.add_argument("--out", default="data/models/backtest.json")
    args = ap.parse_args(argv)

    arr, days = full_coverage_arrivals(args.arrivals, Path(args.data_dir), args.min_coverage)
    days = [d for d in days if d < SELECT[0]]             # selection + report periods never touched
    cov = day_coverage(Path(args.data_dir))
    pp, pf = params("per_flight"), params("forecast")
    preds = {k: f"p_{k}" for k in ("model", "persistence", "hour_mean")}

    months, all_pf, all_fc = [], [], []
    for month in sorted({d[:7] for d in days}):
        test_days = [d for d in days if d.startswith(month)]
        before = [d for d in days if d < test_days[0]]
        if len(before) < args.min_train_days or len(test_days) < 5:
            continue
        fit_days, val_days = before[:-VAL_DAYS], before[-VAL_DAYS:]
        te = per_flight_fold(arr, fit_days, val_days, test_days, pp)
        row = {"month": month, "train_days": len(before), "per_flight": score(te, "add_min", preds)}
        all_pf.append(te.assign(month=month))
        if not args.no_forecast:
            tf = forecast_fold(arr, fit_days, val_days, test_days, pf)
            row["forecast_30"] = score(tf, "y", preds)
            all_fc.append(tf.assign(month=month))
        months.append(row)
        r = row["per_flight"]
        fc = row.get("forecast_30")
        print(f"{month}: train {len(before):3d} d | per-flight MAE {r['mae_model']:.2f} {r['ci_model']} | "
              f"best rule ({r['best_rule']}) {r['mae_' + r['best_rule']]:.2f} | gain {r['gain_vs_best']:.2f} {r['ci_gain']}"
              + (f" | forecast {fc['mae_model']:.2f} vs hour-mean {fc['mae_hour_mean']:.2f}" if fc else ""), flush=True)

    P = pd.concat(all_pf)
    P["coverage"] = P.day.map(cov)
    by_hour = P.groupby("hour")[["err_model", "err_persistence", "err_hour_mean"]].mean().round(3)
    P["cov_bin"] = pd.cut(P.coverage, [0, 600, 650, 700, 2000], labels=["550-600", "600-650", "650-700", "700+"])
    by_cov = P.groupby("cov_bin", observed=True)[["err_model", "err_hour_mean"]].mean().round(3)
    worst = (P.groupby("day").agg(mae_model=("err_model", "mean"), mae_hour_mean=("err_hour_mean", "mean"),
                                  label_mean=("add_min", "mean"), n=("add_min", "size"))
             .sort_values("mae_model", ascending=False).head(5).round(2))
    pooled = {"per_flight": score(P, "add_min", preds)}
    if all_fc:
        pooled["forecast_30"] = score(pd.concat(all_fc), "y", preds)

    out = {"generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "select_excluded_from": SELECT[0],
           "val_days": VAL_DAYS, "bootstrap": N_BOOT, "months": months, "pooled": pooled,
           "by_hour": {int(h): r.to_dict() for h, r in by_hour.iterrows()},
           "by_coverage": {str(c): r.to_dict() for c, r in by_cov.iterrows()},
           "worst_days": [{"day": d, **r.to_dict()} for d, r in worst.iterrows()]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    p = pooled["per_flight"]
    print(f"\nPOOLED per-flight: model {p['mae_model']:.2f} {p['ci_model']} | persistence {p['mae_persistence']:.2f} | "
          f"hour-mean {p['mae_hour_mean']:.2f} | gain vs best {p['gain_vs_best']:.2f} {p['ci_gain']}")
    if "forecast_30" in pooled:
        f = pooled["forecast_30"]
        print(f"POOLED forecast 30: model {f['mae_model']:.2f} {f['ci_model']} | hour-mean {f['mae_hour_mean']:.2f} | "
              f"gain vs best {f['gain_vs_best']:.2f} {f['ci_gain']}")
    print("by coverage:\n", by_cov, "\nworst days:\n", worst)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
