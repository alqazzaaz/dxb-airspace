"""Scheduled ML pipeline: refresh features, retrain when there is new data, promote only if better.

  python -m airspace.pipeline daily            # refresh + monitor yesterday + retrain-if-needed (systemd timer)
  python -m airspace.pipeline refresh          # update the per-day arrivals cache (airspace.arrivals)
  python -m airspace.pipeline retrain [--force]
  python -m airspace.pipeline monitor [DAY]

Retraining trigger: the set of ELIGIBLE days changed (full-coverage days before the frozen benchmark),
or the feature/label code version changed. Retraining on a calendar alone would just refit the same
data: live days rarely reach full coverage, so most days add nothing to train on.

Promotion gate (champion / challenger), per model, strict, on the SELECTION period (train.SELECT) only:
  promote if challenger selection MAE <= champion selection MAE (forecast: the 30-min horizon), and the
  challenger beats the best simple baseline there. The report days (train.BENCH) never decide anything;
  they are scored for the record only, so the reported number stays an honest held-out estimate.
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
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airspace import arrivals as A
from airspace import features as F
from airspace import forecast as FC
from airspace import livetrack as LT
from airspace import traffic as TR
from airspace import train as T
from airspace import train_live as TL
from airspace.coverage import day_quality

DATA = Path(os.environ.get("DATA_DIR", "data"))
MODELS = DATA / "models"
MIN_COVERAGE = 550              # DXB landings/day counted as full coverage (see CLAUDE.md coverage scans)
REGISTRY = {"per_flight": "dxb-per-flight", "forecast": "dxb-forecast-h30", "live": "dxb-live"}
LIVE_POLL_S = 90 if os.environ.get("ADSBLOL_API_KEY") else 180   # same rate as the live poller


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
                      "forecast_features": FC.FEATURES, "benchmark": T.BENCH, "select": T.SELECT,
                      "min_valid_share": T.MIN_VALID_SHARE, "livetrack": LT.VERSION, "live_poll_s": LIVE_POLL_S,
                      "params": {k: T.params(k) for k in ("per_flight", "forecast")}})
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _meta(d: Path) -> dict | None:
    f = d / "meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def refresh(base: Path = DATA) -> None:
    rebuilt = A.refresh(base, log=lambda m: log(m))
    hex_days = eligible_days(base)
    if rebuilt or not (base / "derived" / "arrivals_dxb.parquet").exists():
        log("consolidated", **A.consolidate(base, hex_days), rebuilt=len(rebuilt))
    try:   # usual number of visible aircraft per hour, for the live map's note; never blocks the pipeline
        n = len(TR.refresh(base, datetime.now(UTC).date())["days"])
        log("usual traffic updated", days=n)
    except Exception as e:
        log("usual traffic failed", error=repr(e)[:300])


def _sel(kind: str, m: dict) -> dict:
    """Selection-period metrics of a bundle (the gate never looks at the report days)."""
    return m.get("selection", {}) if kind != "forecast" else m["horizons"]["30"].get("selection", {})


KINDS = {  # kind -> live bundle dir
    "per_flight": "latest",
    "forecast": "forecast",
    "live": "live",
}


def gate(kind: str, champ: dict | None, cand: dict) -> tuple[bool, str]:
    """Each model is gated on its own (one model getting worse must not block the other), strictly,
    on the SELECTION period only. The report days never decide anything."""
    c = _sel(kind, cand)
    base = min(c["mae_hour_mean"], c["mae_persistence"])
    if c["mae_model"] >= base:
        return False, f"does not beat the best simple baseline on selection ({c['mae_model']:.3f} vs {base:.3f})"
    if champ is None:
        return True, "no champion yet"
    if champ.get("select_range") != list(T.SELECT) or not _sel(kind, champ):
        return True, "champion was scored on a different selection period; replacing it"
    old = _sel(kind, champ)["mae_model"]
    if c["mae_model"] > old:
        return False, f"selection MAE {c['mae_model']:.3f} worse than champion {old:.3f}"
    return True, f"selection MAE {c['mae_model']:.3f} vs champion {old:.3f}"


def _register(kind: str, meta: dict, promote: bool) -> None:
    """MLflow Model Registry: every challenger becomes a version; a promoted one gets alias 'champion'."""
    uri = meta.get("model_uri") if kind != "forecast" else meta.get("model_uris", {}).get("30")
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
    champs = {k: _meta(MODELS / d) for k, d in KINDS.items()}
    # a missing live champion (never trained, or never good enough) does not force a daily retrain
    if not force and all(c.get("evaluated_fingerprint") == fp if c else k == "live" for k, c in champs.items()):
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
    # the live model must never block the other two: own process (and first, while this one is still small),
    # so even an out-of-memory kill only loses the live model
    rc = subprocess.run([sys.executable, "-m", "airspace.train_live", *common,
                         "--bundle-dir", str(cand / "live"), "--poll-s", str(LIVE_POLL_S)]).returncode
    if rc != 0:
        log("live model training failed", exit_code=rc)   # -9 / 137 = killed (memory)
        shutil.rmtree(cand / "live", ignore_errors=True)
    T.main(common + ["--bundle-dir", str(cand / "latest")])
    FC.main(common + ["--bundle-dir", str(cand / "forecast")])
    note = note or ("scheduled retrain: new eligible data" if champs["per_flight"] else "first model")
    promoted = []
    for kind, dirname in KINDS.items():
        meta, champ = _meta(cand / dirname), champs[kind]
        if meta is None:
            continue
        ok, why = gate(kind, champ, meta)
        row = {"per_flight": T.history_row, "forecast": FC.history_row, "live": TL.history_row}[kind](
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
    """After a new champion: learning curve (selection period) + replay files with the new models."""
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


def late_days(base: Path, yesterday: str, back: int = 3) -> list[str]:
    """Earlier days whose daily check ran before their archive data existed (the archive is sometimes
    published late) and whose data has arrived since: their check is run again."""
    out = []
    for i in range(back, 0, -1):
        day = (datetime.fromisoformat(yesterday) - timedelta(days=i)).strftime("%Y-%m-%d")
        f = base / "monitoring" / f"{day}.json"
        if f.exists() and json.loads(f.read_text()).get("quality") is None and day_quality(base, day):
            out.append(day)
    return out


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
        for day in late_days(DATA, yesterday):
            log("daily check rerun: data arrived late", day=day)
            M.run(DATA, day)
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
