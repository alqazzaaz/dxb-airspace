"""Hyperparameter tuning on the SELECTION period only (Optuna TPE).

  python -m airspace.tune per_flight|forecast [--trials 40] [--write]

Each trial trains on the training days (before train.SELECT), early-stops and is scored on the
selection days: exactly the setup the promotion gate uses. The report days (train.BENCH) are never
loaded into the objective, so tuning cannot overfit them. --write stores the best parameters in
src/airspace/data/params.json (versioned in git; part of the retrain fingerprint, so the scheduled
pipeline retrains once with them). Every trial is logged to MLflow (experiment dxb-tuning).
"""

import argparse
import json
from importlib import resources
from pathlib import Path

import mlflow
import optuna
import xgboost as xgb

from airspace import features as F
from airspace import forecast as FC
from airspace import train as T

optuna.logging.set_verbosity(optuna.logging.WARNING)


def space(trial: optuna.Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
    }


def objective_per_flight(arr, train_days, sel_days):
    _, _, X = T._prepare(arr, train_days, sel_days)          # features built once for all trials
    tr, se = X[X.day.isin(train_days)], X[X.day.isin(sel_days)]

    def obj(trial):
        p = space(trial)
        m = xgb.XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", early_stopping_rounds=100,
                             random_state=0, **p)
        m.fit(tr[F.FEATURES], tr.add_min, eval_set=[(se[F.FEATURES], se.add_min)], verbose=False)
        trial.set_user_attr("trees", int(m.best_iteration) + 1)
        return T.mae(se.add_min, m.predict(se[F.FEATURES]))
    return obj


def objective_forecast(arr, train_days, sel_days):
    P = FC.prepare(arr, train_days, sel_days)

    def obj(trial):
        s = FC.fit_select(P, 30, space(trial))
        trial.set_user_attr("trees", s["best_iteration"] + 1)
        return s["selection"]["mae_model"]
    return obj


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["per_flight", "forecast"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--write", action="store_true", help="store the best parameters in params.json")
    args = ap.parse_args(argv)

    arr, days = T.full_coverage_arrivals(args.arrivals, Path(args.data_dir), args.min_coverage)
    train_days, sel_days, _ = T.split_days(days)            # report days are dropped here on purpose
    obj = (objective_per_flight if args.model == "per_flight" else objective_forecast)(arr, train_days, sel_days)

    current = T.params(args.model)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial({"reg_lambda": 1.0, **current})     # trial 0 = current parameters (the bar to beat)
    mlflow.set_experiment("dxb-tuning")
    with mlflow.start_run(run_name=f"tune-{args.model}"):
        mlflow.log_params({"model": args.model, "trials": args.trials, "train_days": len(train_days),
                           "select": f"{T.SELECT[0]}..{T.SELECT[1]}"})

        def log_trial(study, t):
            mlflow.log_metric("selection_mae", t.value, step=t.number)
            print(f"trial {t.number:3d}  MAE {t.value:.3f}  best {study.best_value:.3f}  {t.params}", flush=True)
        study.optimize(obj, n_trials=args.trials, callbacks=[log_trial])
        base = study.trials[0].value
        best = study.best_trial
        mlflow.log_metrics({"selection_mae_current": base, "selection_mae_best": best.value})
        mlflow.log_dict({"best": best.params, "current": current}, "params.json")

    print(f"\ncurrent params: selection MAE {base:.3f}\nbest params:    selection MAE {best.value:.3f} "
          f"({best.user_attrs['trees']} trees) {best.params}")
    if args.write and best.number != 0:
        f = resources.files("airspace.data").joinpath("params.json")
        allp = json.loads(f.read_text("utf-8"))
        allp[args.model] = {k: round(v, 4) if isinstance(v, float) else v for k, v in best.params.items()}
        Path(str(f)).write_text(json.dumps(allp, indent=1) + "\n", encoding="utf-8")
        print("wrote", f)


if __name__ == "__main__":
    main()
