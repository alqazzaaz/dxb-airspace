"""Train the LIVE model: same label, inputs from the coarse live feed (airspace.livetrack).

  python -m airspace.train_live [--poll-s 180] [--bundle-dir data/models/live]

The archive is thinned to the live poll rate, and the live engine computes the inputs exactly as it does
live (only what is known at that moment). The label is still the precise one from the full archive, so the
model learns to predict the true extra time from coarse inputs. Same days and rules as the main model:
train < SELECT, early stopping on SELECT, refit on train + select, report days scored once. 2026 days with
complete tracks are an extra test (never trained on).
"""

import argparse
import gc
import json
from datetime import timedelta, date
from pathlib import Path

import mlflow
import pandas as pd
import pyarrow as pa
import xgboost as xgb

from airspace import features as F
from airspace import livetrack as LT
from airspace.train import (BENCH, SELECT, day_coverage, full_coverage_arrivals, mae, params,
                            split_days, append_history)

DEST_THRESHOLD = 0.5   # show a live prediction only if the aircraft is more likely than not a DXB arrival
MATCH_S = 300          # a crossing belongs to a DXB arrival if its entry is within 5 min of the true entry


def load_points(data_dir: Path, day: str, poll_s: int, since: float | None = None) -> pd.DataFrame | None:
    """One archive day, thinned to the live poll rate right away (keeps memory low on the small server).
    Poll slots never cross midnight, so thinning day by day gives the same result as thinning both together."""
    f = data_dir / "adsblol" / "traces" / f"date={day}" / "part-0.parquet"
    if not f.exists():
        return None
    p = pd.read_parquet(f, columns=LT.POINT_COLS, filters=[("t", ">=", since)] if since is not None else None)
    return LT.thin(p, poll_s)


def simulate_day(data_dir: Path, day: str, poll_s: int):
    """(crossings detected on `day`, landings) from the thinned archive, incl. the previous evening."""
    q = load_points(data_dir, day, poll_s)
    if q is None:
        return None
    d0 = pd.Timestamp(day, tz="UTC").timestamp()
    prev = load_points(data_dir, str(date.fromisoformat(day) - timedelta(days=1)), poll_s, since=d0 - 3 * 3600)
    if prev is not None:
        q = pd.concat([prev, q]).sort_values("t", kind="stable")
    cr, ld = LT.crossings(q, poll_s), LT.landings(q, poll_s)
    return cr, ld, cr[(cr.detect_t >= d0) & (cr.detect_t < d0 + 86400) & cr.valid_entry]


def build(sims: dict, days: list[str], truth: pd.DataFrame, ref, typical, dxb_all: pd.DataFrame) -> pd.DataFrame:
    """Inputs for every detected crossing on `days`, with
    y: the true extra minutes where it is a labelled DXB arrival, and
    is_dxb: whether the aircraft landed at DXB within 2 h (any DXB arrival, labelled or not)."""
    out = []
    for d in days:
        if sims.get(d) is None:
            continue
        cr, ld, tg = sims[d]
        X = LT.features(tg, cr, ld, ref, typical)
        X = X.merge(tg[["hex", "entry_t", "entry_bearing", "alt_ft", "gs_kt", "airline"]], on=["hex", "entry_t"])
        X["day"] = d
        out.append(X)
    X = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if X.empty:
        return X
    # nearest true entry of the same aircraft within MATCH_S (a time-sorted join: joining on the aircraft id
    # alone pairs every crossing with every flight of that aircraft on every day and needs GBs of memory)
    X = X.sort_values("entry_t").reset_index(drop=True)
    t = truth[["hex", "entry_t", "y", "landing_t"]].rename(columns={"entry_t": "true_entry"})
    t = t.astype({"true_entry": float}).sort_values("true_entry")
    X = pd.merge_asof(X.astype({"entry_t": float}), t, left_on="entry_t", right_on="true_entry", by="hex",
                      direction="nearest", tolerance=float(MATCH_S)).drop(columns="true_entry")
    # is_dxb: the same aircraft lands at DXB within 2 h after the crossing was detected
    d = dxb_all[["hex", "landing_t"]].rename(columns={"landing_t": "dxb_t"}).astype({"dxb_t": float})
    o = X[["hex", "detect_t"]].assign(detect_t=X.detect_t.astype(float), i=range(len(X))).sort_values("detect_t")
    o = pd.merge_asof(o, d.sort_values("dxb_t"), left_on="detect_t", right_on="dxb_t", by="hex",
                      direction="forward", allow_exact_matches=False)
    ok = (o.dxb_t - o.detect_t) < 7200
    X["is_dxb"] = False
    X.loc[o.i[ok.to_numpy()].to_numpy(), "is_dxb"] = True
    return X


def history_row(meta: dict, note: str = "", **extra) -> dict:
    t, s = meta["test"], meta["selection"]
    return {"model": "live", "run_id": meta["run_id"], "note": note, "poll_s": meta["poll_s"],
            "train_range": meta["train_range"], "train_days": meta["train_days"],
            "mae_select": round(s["mae_model"], 3), "mae_model": round(t["mae_model"], 3),
            "mae_best_baseline": round(min(t["mae_persistence"], t["mae_hour_mean"]), 3), **extra}


def score(X: pd.DataFrame, model, hour_mean: pd.Series, mean: float, n_true: int, show=None) -> dict:
    """Error on labelled DXB arrivals; with `show` (bool mask = predictions shown on the map): how many shown
    predictions are DXB arrivals and how many DXB arrivals are shown."""
    extra = {}
    if show is not None:
        extra = {"shown_that_are_dxb": round(float(X.is_dxb[show].mean()), 3) if show.any() else None,
                 "dxb_crossings_shown": round(float(show[X.is_dxb].mean()), 3) if X.is_dxb.any() else None}
        X = X[show]
    lab = X[X.y.notna()]
    return {**extra, "mae_model": mae(lab.y, model.predict(lab[F.FEATURES])),
            "mae_persistence": mae(lab.y, lab.recent_add_mean_60.fillna(mean)),
            "mae_hour_mean": mae(lab.y, lab.hour.map(hour_mean).fillna(mean)),
            "n": int(len(lab)),
            "share_of_dxb_arrivals_predicted": round(len(lab) / n_true, 3) if n_true else None,
            "share_of_predictions_that_are_dxb_arrivals": round(len(lab) / len(X), 3) if len(X) else None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--arrivals", default="data/derived/arrivals_dxb.parquet")
    ap.add_argument("--min-coverage", type=int, default=550)
    ap.add_argument("--poll-s", type=int, default=180)
    ap.add_argument("--bundle-dir", default="data/models/live")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-history", action="store_true")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)
    # Arrow's default pool keeps freed memory; over ~300 archive days that grew past 600 MB and the server
    # ran out of memory. The system allocator gives it back (flat ~300 MB in a 40-day test).
    pa.set_memory_pool(pa.system_memory_pool())

    arr, days_all = full_coverage_arrivals(args.arrivals, data_dir, 0)
    cov = day_coverage(data_dir)
    usable = [d for d in days_all if cov.get(d, 0) >= args.min_coverage]
    train_days, sel_days, test_days = split_days(usable)
    extra_days = [d for d in days_all if d >= "2026-01-01"]
    fit_days = train_days + sel_days

    ref = F.reference_times(arr[arr.day.isin(train_days)])
    typical = (pd.to_datetime(arr[arr.day.isin(train_days)].landing_t, unit="s", utc=True)
               .dt.tz_convert(F.DUBAI_TZ).dt.hour.value_counts().sort_index() / len(train_days))
    truth = arr[arr.valid & arr.combo.isin(ref.index)].copy()
    truth["y"] = (truth.transit_s - truth.combo.map(ref)) / 60

    dxb_all = (arr[arr.airport == "DXB"] if "airport" in arr else arr)[["hex", "landing_t"]].copy()
    truth = truth[["hex", "entry_t", "y", "landing_t", "day"]]
    del arr   # the full arrivals table is big; free it before simulating ~300 days (small server)
    gc.collect()
    sims = {}
    for d in train_days + sel_days + test_days + extra_days:
        sims[d] = simulate_day(data_dir, d, args.poll_s)
        gc.collect()
    have = {d for d, s in sims.items() if s is not None}
    Xtr, Xse = (build(sims, ds, truth, ref, typical, dxb_all) for ds in (train_days, sel_days))

    # destination model: which detected crossings are DXB arrivals (only those get a prediction on the map)
    g = Xtr.groupby("airline").is_dxb.agg(["sum", "count"])
    prior = float(Xtr.is_dxb.mean())
    airline_rate = ((g["sum"] + 20 * prior) / (g["count"] + 20)).round(4).to_dict()
    D = lambda X: LT.dest_features(X, airline_rate, prior)  # noqa: E731
    dest = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4, early_stopping_rounds=100,
                             random_state=0, eval_metric="logloss")
    dest.fit(D(Xtr), Xtr.is_dxb, eval_set=[(D(Xse), Xse.is_dxb)], verbose=False)
    dest_trees = int(dest.best_iteration) + 1
    show_se = dest.predict_proba(D(Xse))[:, 1] >= DEST_THRESHOLD
    tr, se = Xtr[Xtr.y.notna()], Xse[Xse.y.notna()]
    p = params("per_flight")
    m_sel = xgb.XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", early_stopping_rounds=100,
                             random_state=0, **p)
    m_sel.fit(tr[F.FEATURES], tr.y, eval_set=[(se[F.FEATURES], se.y)], verbose=False)
    hm_tr, mean_tr = tr.groupby("hour").y.mean(), float(tr.y.mean())
    n_true = lambda ds: int(truth.day.isin([d for d in ds if d in have]).sum())  # noqa: E731
    selection = score(Xse, m_sel, hm_tr, mean_tr, n_true(sel_days), show_se)

    # refit on train + selection (references stay from train, as in the main model's selection step)
    fit = pd.concat([tr, se])
    n_trees = int(m_sel.best_iteration) + 1
    model = xgb.XGBRegressor(n_estimators=n_trees, objective="reg:absoluteerror", random_state=0, **p)
    model.fit(fit[F.FEATURES], fit.y, verbose=False)
    hour_mean, train_mean = fit.groupby("hour").y.mean(), float(fit.y.mean())
    both = pd.concat([Xtr, Xse])
    dest = xgb.XGBClassifier(n_estimators=dest_trees, learning_rate=0.05, max_depth=4, random_state=0)
    dest.fit(D(both), both.is_dxb, verbose=False)
    Xte, Xex = (build(sims, ds, truth, ref, typical, dxb_all) for ds in (test_days, extra_days))
    show = lambda X: dest.predict_proba(D(X))[:, 1] >= DEST_THRESHOLD  # noqa: E731
    test = score(Xte, model, hour_mean, train_mean, n_true(test_days), show(Xte))
    extra = score(Xex, model, hour_mean, train_mean, n_true(extra_days), show(Xex)) if len(Xex) else None

    mlflow.set_experiment("dxb-live")
    with mlflow.start_run():
        mlflow.log_params({"poll_s": args.poll_s, "train_days": len(train_days), "select_days": len(sel_days),
                           "report": f"{BENCH[0]}..{BENCH[1]}", "trees": n_trees, **p})
        for split, m in (("selection", selection), ("test", test), ("extra_2026", extra or {})):
            mlflow.log_metrics({f"{split}_{k}": v for k, v in m.items() if v is not None})
        logged = mlflow.xgboost.log_model(model, name="model", input_example=fit[F.FEATURES].head(5))
        run_id = mlflow.active_run().info.run_id
        bundle = Path(args.bundle_dir)
        bundle.mkdir(parents=True, exist_ok=True)
        model.save_model(bundle / "model.json")
        dest.save_model(bundle / "dest.json")
        (bundle / "meta.json").write_text(json.dumps({
            "run_id": run_id, "model_uri": logged.model_uri, "kind": "live", "poll_s": args.poll_s,
            "features": F.FEATURES, "params": p,
            "dest_features": LT.DEST_FEATURES, "dest_threshold": DEST_THRESHOLD, "airline_rate": airline_rate,
            "airline_prior": prior,
            "references_s": {k: float(v) for k, v in ref.items()},
            "typical_hourly": {int(k): float(v) for k, v in typical.items()},
            "hour_mean_min": {int(k): float(v) for k, v in hour_mean.items()}, "train_mean_min": train_mean,
            "train_range": [fit_days[0], fit_days[-1]], "select_range": list(SELECT),
            "test_range": [test_days[0], test_days[-1]], "train_days": len(fit_days), "n_train": int(len(fit)),
            "best_iteration": n_trees - 1, "selection": selection, "test": test, "extra_2026": extra,
            "livetrack_version": LT.VERSION,
        }, indent=1))
        mlflow.log_artifacts(str(bundle), "bundle")
    if not args.no_history:
        append_history(history_row(json.loads((bundle / "meta.json").read_text()), args.note))

    print(f"live model, poll {args.poll_s}s: train {len(train_days)} days, selection {len(sel_days)}, "
          f"report {len(test_days)}, trees {n_trees}")
    for name, m in (("selection", selection), ("report", test), ("2026 extra", extra)):
        if m:
            print(f"  {name:10s} MAE model {m['mae_model']:.2f}  persistence {m['mae_persistence']:.2f}  "
                  f"hour-mean {m['mae_hour_mean']:.2f}  (n={m['n']}; shown on map: {m['shown_that_are_dxb']:.0%} are "
                  f"DXB arrivals, {m['dxb_crossings_shown']:.0%} of DXB arrivals shown)")


if __name__ == "__main__":
    main()
