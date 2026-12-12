"""Learning curve on the frozen benchmark: how much better do the models get with more data?

  python -m airspace.benchmark [--sizes 7 14 21 28 35 45]

For each training size N, train on the first N full-coverage days before the benchmark (growing
chronologically, like the project's data did; validation = the last 15% of those N days), then score
on the frozen benchmark days (train.BENCH). Same code as the production runs (train.fit,
forecast.prepare/fit_model/evaluate), so the points are comparable with data/models/history.jsonl.
Writes data/models/learning_curve.json (served by the API, drawn on the map page).
"""

import argparse
import json
from datetime import datetime, UTC
from pathlib import Path

import mlflow
import numpy as np

from airspace import forecast as FC
from airspace.train import BENCH, fit, full_coverage_arrivals, split_days


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550)
    ap.add_argument("--sizes", type=int, nargs="+", default=[7, 14, 21, 28, 35, 45])
    ap.add_argument("--out", default="data/models/learning_curve.json")
    args = ap.parse_args(argv)

    arr, days = full_coverage_arrivals(args.arrivals, Path(args.data_dir), args.min_coverage)
    _, _, bench_days = split_days(days)
    before = [d for d in days if d < BENCH[0]]
    sizes = sorted({min(n, len(before)) for n in args.sizes})

    points = []
    mlflow.set_experiment("dxb-learning-curve")
    with mlflow.start_run():
        mlflow.log_params({"benchmark": f"{BENCH[0]}..{BENCH[1]}", "sizes": ",".join(map(str, sizes)),
                           "min_coverage": args.min_coverage})
        for n in sizes:
            sub = before[:n]
            n_val = max(1, round(n * 0.15))
            tr_days, va_days = sub[:-n_val], sub[-n_val:]

            r = fit(arr, tr_days, va_days, bench_days)
            t = r["test"]
            pf = {k: round(t[k], 3) for k in ("mae_model", "mae_hour_mean", "mae_persistence", "mae_zero")}
            pf["n_train"] = int(len(r["tr"]))

            P = FC.prepare(arr, tr_days, va_days, bench_days)
            tr, va, te = FC.horizon_splits(P, 30)
            heavy = float(np.percentile(tr.y, 75))
            hour_mean = tr.groupby("whour").y.mean()
            m = FC.fit_model(tr, va)
            e = FC.evaluate(te, m, hour_mean, float(tr.y.mean()), heavy)
            fc = {k: round(e[k], 3) for k in ("mae_model", "mae_hour_mean", "mae_persistence", "mae_zero")}
            fc["n_train"] = int(len(tr))

            pt = {"train_days": len(tr_days), "val_days": len(va_days), "train_range": [tr_days[0], tr_days[-1]],
                  "per_flight": pf, "forecast_30": fc}
            points.append(pt)
            mlflow.log_metrics({"pf_mae_model": pf["mae_model"], "fc30_mae_model": fc["mae_model"]}, step=n)
            print(f"{n:3d} days (train {len(tr_days)}): per-flight MAE {pf['mae_model']:.2f} "
                  f"(hour-mean {pf['mae_hour_mean']:.2f}, persistence {pf['mae_persistence']:.2f}) | "
                  f"forecast 30 min {fc['mae_model']:.2f} (hour-mean {fc['mae_hour_mean']:.2f})")

    out = {"generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "benchmark": list(BENCH),
           "benchmark_days": len(bench_days), "points": points}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
