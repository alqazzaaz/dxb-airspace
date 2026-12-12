"""Scheduled ML pipeline: refresh features, retrain when there is new data, promote only if better.

  python -m airspace.pipeline daily            # refresh + monitor yesterday + retrain-if-needed (systemd timer)
  python -m airspace.pipeline refresh          # update the per-day arrivals cache (airspace.arrivals)
  python -m airspace.pipeline retrain [--force]
  python -m airspace.pipeline monitor [DAY]

Retraining trigger: the set of ELIGIBLE days changed (full-coverage days before the frozen benchmark),
or the feature/label code version changed. Retraining on a calendar alone would just refit the same
data: live days rarely reach full coverage, so most days add nothing to train on.

Promotion gate (champion / challenger), per model, scored on the same frozen benchmark (train.BENCH):
  per-flight: promote if challenger MAE <= champion MAE
  forecast:   promote if challenger MAE (30 min) <= champion MAE * (1 + FORECAST_TOLERANCE)
  both: the challenger must also beat the best simple baseline.
The two models are gated independently (first server run, 2026-12-12: a clearly better per-flight model
was blocked by a slightly worse forecast when they were gated together).
Every challenger is recorded in data/models/history.jsonl with promoted true/false, and registered in
the MLflow Model Registry; a promoted version gets the alias "champion".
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


KINDS = {  # kind -> (live bundle dir, MAE on the benchmark, tolerance vs champion, best simple baseline)
    "per_flight": ("latest", lambda m: m["test"]["mae_model"], 0.0,
                   lambda m: min(m["test"]["mae_hour_mean"], m["test"]["mae_persistence"])),
    "forecast": ("forecast", lambda m: m["horizons"]["30"]["test"]["mae_model"], FORECAST_TOLERANCE,
                 lambda m: min(m["horizons"]["30"]["test"]["mae_hour_mean"], m["horizons"]["30"]["test"]["mae_persistence"])),
}


def gate(kind: str, champ: dict | None, cand: dict) -> tuple[bool, str]:
    """Each model is gated on its own: one model getting worse must not block the other one."""
    _, mae, tol, baseline = KINDS[kind]
    if mae(cand) >= baseline(cand):
        return False, f"does not beat the best simple baseline ({mae(cand):.3f} vs {baseline(cand):.3f})"
    if champ is None:
        return True, "no champion yet"
    if champ.get("benchmark") != list(T.BENCH):
        return True, "champion was scored on a different benchmark; replacing it"
    if mae(cand) > mae(champ) * (1 + tol):
        return False, f"MAE {mae(cand):.3f} worse than champion {mae(champ):.3f}" + (f" (+{tol:.0%} allowed)" if tol else "")
    return True, f"MAE {mae(cand):.3f} vs champion {mae(champ):.3f}"


def _register(kind: str, meta: dict, promote: bool) -> None:
    """MLflow Model Registry: every challenger becomes a version; a promoted one gets alias 'champion'."""
    uri = meta.get("model_uri") if kind == "per_flight" else meta.get("model_uris", {}).get("30")
    if not uri:
        return
    try:
        import mlflow
        mv = mlflow.register_model(uri, REGISTRY[kind])
        if promote:
            mlflow.MlflowClient().set_registered_model_alias(REGISTRY[kind], "champion", mv.version)
        log("registered", model=REGISTRY[kind], version=mv.version, champion=promote)
    except Exception as e:  # the registry is bookkeeping; never block a promotion on it
        log("registry failed", error=repr(e))


def retrain(base: Path = DATA, force: bool = False, note: str = "") -> bool:
    """Train both challengers, gate each against its champion, promote independently.
    Returns True if anything was promoted."""
    days = eligible_days(base)
    fp = fingerprint(days)
    champs = {k: _meta(MODELS / d) for k, (d, *_) in KINDS.items()}
    if not force and all(c and c.get("evaluated_fingerprint") == fp for c in champs.values()):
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
    note = note or ("scheduled retrain: new eligible data" if champs["per_flight"] else "first model")
    promoted = []
    for kind, (dirname, *_) in KINDS.items():
        meta, champ = _meta(cand / dirname), champs[kind]
        ok, why = gate(kind, champ, meta)
        row = (T.history_row if kind == "per_flight" else FC.history_row)(
            meta, note, promoted=ok, gate=why, eligible_days=len(days))
        T.append_history(row)
        _register(kind, meta, ok)
        if ok:
            meta["data_fingerprint"] = meta["evaluated_fingerprint"] = fp   # trained on / last evaluated
            meta["promoted_at"] = stamp
            (cand / dirname / "meta.json").write_text(json.dumps(meta, indent=1))
            archive = MODELS / "archive" / stamp
            archive.mkdir(parents=True, exist_ok=True)
            if (MODELS / dirname).exists():
                (MODELS / dirname).rename(archive / dirname)
            (cand / dirname).rename(MODELS / dirname)
            promoted.append(kind)
            log("PROMOTED", model=kind, reason=why)
        else:
            if champ:   # remember that this data was evaluated, so it is not retrained every day
                champ["evaluated_fingerprint"] = fp
                champ.setdefault("rejected", []).append({"at": stamp, "reason": why})
                (MODELS / dirname / "meta.json").write_text(json.dumps(champ, indent=1))
            log("not promoted", model=kind, reason=why)
    shutil.rmtree(cand, ignore_errors=True)
    return bool(promoted)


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
        if retrain(force=args.force, note=args.note):
            post_promotion()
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
