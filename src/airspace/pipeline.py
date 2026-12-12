"""Scheduled ML pipeline: refresh features, retrain when there is new data, promote only if better.

  python -m airspace.pipeline daily            # refresh + monitor yesterday + retrain-if-needed (systemd timer)
  python -m airspace.pipeline refresh          # update the per-day arrivals cache (airspace.arrivals)
  python -m airspace.pipeline retrain [--force]
  python -m airspace.pipeline monitor [DAY]

Retraining trigger: the set of ELIGIBLE days changed (full-coverage days before the frozen benchmark),
or the feature/label code version changed. Retraining on a calendar alone would just refit the same
data: live days rarely reach full coverage, so most days add nothing to train on.

Promotion gate (champion / challenger), both scored on the same frozen benchmark (train.BENCH):
  promote if  challenger per-flight MAE <= champion per-flight MAE
         and  challenger forecast MAE (30 min) <= champion forecast MAE * (1 + FORECAST_TOLERANCE)
         and  the challenger still beats the best simple baseline.
Every challenger is recorded in data/models/history.jsonl with promoted true/false, and registered in
the MLflow Model Registry; the promoted version gets the alias "champion".
Live bundles: data/models/latest (per-flight) + data/models/forecast. Replaced champions are kept in
data/models/archive/<timestamp>/.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airspace import arrivals as A
from airspace import features as F
from airspace import forecast as FC
from airspace import train as T

DATA = Path(os.environ.get("DATA_DIR", "data"))
MODELS = DATA / "models"
MIN_COVERAGE = 550              # DXB landings/day counted as full coverage (see CLAUDE.md coverage scans)
FORECAST_TOLERANCE = 0.02
REGISTRY = {"per_flight": "dxb-per-flight", "forecast": "dxb-forecast-h30"}


def log(msg: str, **kv) -> None:
    print(json.dumps({"ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "msg": msg, **kv}), flush=True)


def eligible_days(base: Path = DATA) -> list[str]:
    cov = T.day_coverage(base)
    return sorted(d for d in cov[cov >= MIN_COVERAGE].index if d < T.BENCH[0])


def benchmark_days(base: Path = DATA) -> list[str]:
    cov = T.day_coverage(base)
    return sorted(d for d in cov[cov >= MIN_COVERAGE].index if T.BENCH[0] <= d <= T.BENCH[1])


def fingerprint(days: list[str]) -> str:
    """What a model was trained from: eligible days + code versions that change features/labels."""
    key = json.dumps({"days": days, "arrivals_version": A.VERSION, "features": F.FEATURES,
                      "forecast_features": FC.FEATURES, "benchmark": T.BENCH})
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _meta(d: Path) -> dict | None:
    f = d / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def refresh(base: Path = DATA) -> None:
    rebuilt = A.refresh(base, log=lambda m: log(m))
    hex_days = eligible_days(base)
    if rebuilt or not (base / "derived" / "arrivals_dxb.parquet").exists():
        log("consolidated", **A.consolidate(base, hex_days), rebuilt=len(rebuilt))


def gate(champ_pf: dict | None, champ_fc: dict | None, cand_pf: dict, cand_fc: dict) -> tuple[bool, str]:
    c, f = cand_pf["test"], cand_fc["horizons"]["30"]["test"]
    if c["mae_model"] >= min(c["mae_hour_mean"], c["mae_persistence"]):
        return False, "challenger does not beat the best simple baseline"
    if champ_pf is None or champ_fc is None:
        return True, "no champion yet"
    if champ_pf.get("benchmark") != list(T.BENCH) or champ_fc.get("benchmark") != list(T.BENCH):
        return True, "champion was scored on a different benchmark; replacing it"
    cp, cf = champ_pf["test"]["mae_model"], champ_fc["horizons"]["30"]["test"]["mae_model"]
    if c["mae_model"] > cp:
        return False, f"per-flight MAE {c['mae_model']:.3f} worse than champion {cp:.3f}"
    if f["mae_model"] > cf * (1 + FORECAST_TOLERANCE):
        return False, f"forecast MAE {f['mae_model']:.3f} worse than champion {cf:.3f} (+{FORECAST_TOLERANCE:.0%})"
    return True, f"per-flight {c['mae_model']:.3f} <= {cp:.3f}, forecast {f['mae_model']:.3f} vs {cf:.3f}"


def _register(pf: dict, fc: dict, promote: bool) -> None:
    """MLflow Model Registry: every challenger becomes a version; the promoted one gets alias 'champion'."""
    try:
        import mlflow
        client = mlflow.MlflowClient()
        for key, uri in (("per_flight", pf.get("model_uri")), ("forecast", fc.get("model_uris", {}).get("30"))):
            if not uri:
                continue
            mv = mlflow.register_model(uri, REGISTRY[key])
            if promote:
                client.set_registered_model_alias(REGISTRY[key], "champion", mv.version)
            log("registered", model=REGISTRY[key], version=mv.version, champion=promote)
    except Exception as e:  # the registry is bookkeeping; never block a promotion on it
        log("registry failed", error=repr(e))


def retrain(base: Path = DATA, force: bool = False, note: str = "") -> bool:
    days = eligible_days(base)
    fp = fingerprint(days)
    champ_pf, champ_fc = _meta(MODELS / "latest"), _meta(MODELS / "forecast")
    if not force and champ_pf and champ_pf.get("evaluated_fingerprint") == fp:
        log("retrain skipped: no new eligible data and no code change", eligible_days=len(days), fingerprint=fp)
        return False
    if not benchmark_days(base):
        log("retrain skipped: benchmark days not available", benchmark=T.BENCH)
        return False
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    cand = MODELS / "candidates" / stamp
    common = ["--data-dir", str(base), "--arrivals", str(base / "derived" / "arrivals_dxb.parquet"),
              "--min-coverage", str(MIN_COVERAGE), "--no-history"]
    log("retrain started", eligible_days=len(days), fingerprint=fp, candidate=str(cand))
    T.main(common + ["--bundle-dir", str(cand / "latest")])
    FC.main(common + ["--bundle-dir", str(cand / "forecast")])
    pf, fc = _meta(cand / "latest"), _meta(cand / "forecast")
    ok, why = gate(champ_pf, champ_fc, pf, fc)
    note = note or ("scheduled retrain: new eligible data" if champ_pf else "first model")
    T.append_history(T.history_row(pf, note, promoted=ok, gate=why, eligible_days=len(days)))
    T.append_history(FC.history_row(fc, note, promoted=ok, gate=why, eligible_days=len(days)))
    _register(pf, fc, ok)
    if ok:
        for m in (pf, fc):
            m["data_fingerprint"] = m["evaluated_fingerprint"] = fp   # trained on / last evaluated
            m["promoted_at"] = stamp
        (cand / "latest" / "meta.json").write_text(json.dumps(pf, indent=1))
        (cand / "forecast" / "meta.json").write_text(json.dumps(fc, indent=1))
        archive = MODELS / "archive" / stamp
        archive.mkdir(parents=True, exist_ok=True)
        for name in ("latest", "forecast"):
            if (MODELS / name).exists():
                (MODELS / name).rename(archive / name)
            (cand / name).rename(MODELS / name)
        shutil.rmtree(cand, ignore_errors=True)
        log("PROMOTED", reason=why, per_flight_mae=pf["test"]["mae_model"],
            forecast_mae=fc["horizons"]["30"]["test"]["mae_model"])
    else:
        # remember that this data was evaluated, so the same challenger is not retrained every day
        if champ_pf:
            champ_pf["evaluated_fingerprint"] = fp
            champ_pf.setdefault("rejected", []).append({"at": stamp, "reason": why})
            (MODELS / "latest" / "meta.json").write_text(json.dumps(champ_pf, indent=1))
        shutil.rmtree(cand, ignore_errors=True)
        log("not promoted", reason=why)
    return ok


def post_promotion(base: Path = DATA) -> None:
    """After a new champion: learning curve on the benchmark + replay files with the new models."""
    from airspace import benchmark, replay
    from airspace import bundle as B
    n = len(eligible_days(base))
    sizes = sorted({s for s in (7, 14, 30, 60, 120, 240, n) if s <= n})
    benchmark.main(["--data-dir", str(base), "--arrivals", str(base / "derived" / "arrivals_dxb.parquet"),
                    "--min-coverage", str(MIN_COVERAGE), "--out", str(MODELS / "learning_curve.json"),
                    "--sizes", *map(str, sizes)])
    pf, fb = B.load(MODELS / "latest"), B.load_forecast(MODELS / "forecast")
    out = base / "derived" / "replay"
    for f in sorted(out.glob("*.json.gz")):
        day = f.name.removesuffix(".json.gz")
        replay.write(replay.build_replay(base, day, pf, fb), out, day)
        log("replay rebuilt", day=day)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("refresh")
    r = sub.add_parser("retrain")
    r.add_argument("--force", action="store_true")
    r.add_argument("--note", default="")
    m = sub.add_parser("monitor")
    m.add_argument("day", nargs="?")
    sub.add_parser("daily")
    args = ap.parse_args(argv)

    from airspace import monitor as M     # lazy: monitor pulls in the serving bundle
    yesterday = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")
    if args.cmd == "refresh":
        refresh()
    elif args.cmd == "retrain":
        refresh()
        retrain(force=args.force, note=args.note)
    elif args.cmd == "monitor":
        refresh()
        M.run(DATA, args.day or yesterday)
    elif args.cmd == "daily":
        refresh()
        M.run(DATA, yesterday)
        if retrain():
            post_promotion()


def _sentry() -> None:
    dsn = os.environ.get("SENTRY_DSN")
    if dsn:
        import sentry_sdk
        sentry_sdk.init(dsn=dsn, environment=os.environ.get("SENTRY_ENVIRONMENT", "production"),
                        release="airspace-pipeline@0.1.0", in_app_include=["airspace"])


if __name__ == "__main__":
    _sentry()          # an unhandled exception (e.g. a failed retrain) is reported with its stack trace
    try:
        main(sys.argv[1:])
    except Exception:
        if os.environ.get("SENTRY_DSN"):
            import sentry_sdk
            sentry_sdk.capture_exception()
            sentry_sdk.flush(5)
        raise
