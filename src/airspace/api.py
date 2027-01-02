"""Map API + static web page.

  uvicorn airspace.api:app --port 8000        (DATA_DIR=data, BUNDLE_DIR=data/models/latest)

Endpoints (no aircraft identifiers anywhere):
  GET /api/meta            model card, replay days, map geometry (ring, sectors, runways)
  GET /api/replay/{day}    precomputed replay file (airspace.replay), gzip JSON
  GET /api/live            delayed anonymous positions + coverage estimate + time-of-day baseline
  GET /                    the Leaflet map (src/airspace/web)
"""

import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, UTC
from importlib import resources
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from airspace.coverage import day_quality
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from airspace.labels import ASMA_RADIUS_KM, SECTORS, airport_reference, load_runways
from airspace.live import DELAY_S, LivePoller
from airspace.visits import Counter

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
BUNDLE_DIR = Path(os.environ.get("BUNDLE_DIR", DATA_DIR / "models" / "latest"))
FORECAST_DIR = Path(os.environ.get("FORECAST_DIR", DATA_DIR / "models" / "forecast"))
REPLAY_DIR = DATA_DIR / "derived" / "replay"
LIVE_DIR = Path(os.environ.get("LIVE_DIR", DATA_DIR / "live"))
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DUBAI = ZoneInfo("Asia/Dubai")

poller: LivePoller | None = None
visits: Counter | None = None


def meta() -> dict:
    return json.loads((BUNDLE_DIR / "meta.json").read_text())


def live_paused() -> bool:
    """Owner switch: the file LIVE_DIR/PAUSED hides live mode on the page (`touch ~/airspace/live/PAUSED`,
    remove it to undo; no restart needed). Polling and the private prediction log keep running, so the
    daily check of live predictions continues."""
    return (LIVE_DIR / "PAUSED").exists()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global poller, visits
    if os.environ.get("VISIT_COUNTER", "1") == "1":
        visits = Counter()
    if os.environ.get("LIVE_POLLING", "1") == "1":
        poller = LivePoller()
        poller.start()
    yield
    if poller:
        poller.stop.set()


# no /docs, /redoc, /openapi.json on the public site
app = FastAPI(title="DXB arrival congestion (experimental student project)", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)

# Everything is served from this origin (Leaflet and fonts are bundled); only map tiles come from OSM.
# Referrer-Policy keeps the origin in the Referer header, which the OSM tile policy asks for.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: https://tile.openstreetmap.org; font-src 'self'; connect-src 'self'; "
        "object-src 'none'; base-uri 'self'; form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


@app.middleware("http")
async def revalidate(request: Request, call_next):
    """Every response revalidates (ETag/Last-Modified -> cheap 304s) so a deploy is visible at once."""
    resp = await call_next(request)
    resp.headers.setdefault("Cache-Control", "no-cache")
    for k, v in SECURITY_HEADERS.items():
        resp.headers.setdefault(k, v)
    return resp


@app.get("/api/meta")
def api_meta() -> dict:
    m = meta()
    fc = json.loads((FORECAST_DIR / "meta.json").read_text())
    h30 = fc["horizons"]["30"]
    days = sorted(p.name.removesuffix(".json.gz") for p in REPLAY_DIR.glob("*.json.gz"))
    return {
        "model": {k: m[k] for k in ("run_id", "train_range", "test_range", "test", "degradation",
                                    "min_coverage_for_model", "hour_mean_min", "train_mean_min")},
        "levels": fc["levels"], "thresholds_min": [fc["thresholds_min"][k] for k in ("p50", "p75", "p90")],
        "forecast": {"run_id": fc["run_id"], "test_range": fc["test_range"],
                     "mae_model": h30["test"]["mae_model"], "mae_hour_mean": h30["test"]["mae_hour_mean"],
                     "mae_persistence": h30["test"]["mae_persistence"],
                     "warn": {k: h30["test"]["warn_heavy"][k] for k in ("model", "hour_mean")}},
        "replay_days": [d for d in days if not (m["train_range"][0] <= d <= m["train_range"][1])],
        "center": airport_reference()["DXB"], "ring_radius_m": ASMA_RADIUS_KM * 1000,
        "sectors": SECTORS["DXB"],
        "runways": [r["ends"] for r in load_runways()["DXB"]["runways"]],
        "live_delay_s": DELAY_S,
        "live_paused": live_paused(),
    }


@app.get("/api/accuracy")
def api_accuracy() -> dict:
    """Learning curve (benchmark.py, scored on the selection period) + training history
    (train.py/forecast.py, scored on the held-out report days)."""
    models = DATA_DIR / "models"
    lc = models / "learning_curve.json"
    hist = models / "history.jsonl"
    return {
        "learning_curve": json.loads(lc.read_text()) if lc.exists() else None,
        "history": [json.loads(l) for l in hist.read_text().splitlines() if l.strip()] if hist.exists() else [],
    }


@app.get("/api/monitoring")
def api_monitoring(days: int = 30) -> dict:
    """Daily monitoring reports (airspace.monitor): coverage, model vs baselines on real outcomes, drift."""
    files = sorted((DATA_DIR / "monitoring").glob("*.json"))[-max(1, min(days, 120)):]
    return {"reports": [json.loads(f.read_text()) for f in reversed(files)]}


@app.get("/api/holding-areas")
def api_holding_areas():
    """H3 hexagons with holding minutes per day (airspace.trajectory): anonymous aggregate over many days."""
    f = DATA_DIR / "derived" / "hex_dxb.json"
    if not f.exists():
        raise HTTPException(404, "no holding layer")
    return FileResponse(f, media_type="application/json")


@app.get("/api/replay/{day}")
def api_replay(day: str, request: Request) -> Response:
    if not DAY_RE.match(day):
        raise HTTPException(400, "day must be YYYY-MM-DD")
    f = REPLAY_DIR / f"{day}.json.gz"
    if not f.exists():
        raise HTTPException(404, "no replay for this day")
    # Revalidate on every load (no-cache + ETag from file version): a rebuilt replay file must never
    # be served stale from the browser cache, but an unchanged one costs only a 304.
    st = f.stat()
    etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(f.read_bytes(), media_type="application/json", headers={**headers, "Content-Encoding": "gzip"})


class Hit(BaseModel):
    mode: str = Field("", max_length=10)
    ref: str = Field("", max_length=100)     # referrer host only (the page sends no path)
    lang: str = Field("", max_length=20)
    view: bool = True


@app.post("/api/hit", status_code=204)
def api_hit(h: Hit, request: Request) -> Response:
    """Anonymous visit counter (airspace.visits). Write-only: there is no endpoint to read the counts."""
    if visits:
        # behind the reverse proxy the client address is in X-Forwarded-For (only used for the daily hash)
        ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")
        try:
            visits.hit(ip, request.headers.get("user-agent", "")[:300], h.mode, h.ref, h.lang, h.view)
        except OSError:
            pass   # counting must never break the page
    return Response(status_code=204)


def coverage_estimate() -> dict | None:
    """Data quality of the most recent processed day (see airspace.coverage)."""
    today = datetime.now(UTC).date()
    for back in range(1, 4):
        q = day_quality(DATA_DIR, (today - timedelta(days=back)).isoformat())
        if q:
            return q
    return None


def baseline_period(m: dict) -> str | None:
    """Months the typical hourly values come from, e.g. "Jul–Dec 2025"."""
    if not m.get("train_range"):
        return None
    a, b = (datetime.fromisoformat(d) for d in m["train_range"])
    return f"{a:%b}–{b:%b %Y}" if a.year == b.year else f"{a:%b %Y}–{b:%b %Y}"


def live_model_test() -> dict | None:
    """Report-day error of the live model (from its bundle), shown next to live predictions."""
    f = DATA_DIR / "models" / "live" / "meta.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text())["test"]
    return {k: round(t[k], 2) for k in ("mae_model", "mae_persistence", "mae_hour_mean")}


@app.get("/api/live")
def api_live() -> dict:
    if live_paused():
        return {"paused": True}
    m = meta()
    snaps = poller.delayed() if poller else []
    q = coverage_estimate()
    hour = datetime.now(DUBAI).hour
    baseline = m["hour_mean_min"].get(str(hour), m["train_mean_min"])
    return {
        # [{t, dots: [[anon id, lat, lon, track, predicted min | null]]}], older first, each >= delay_s old
        "snapshots": [{"t": sn[0], "dots": sn[1]} for sn in snaps],
        # live model summary of the newest delayed snapshot (None without a live model)
        "live_model": (snaps[-1][2] if snaps else None),
        "live_model_test": live_model_test(),
        # aircraft visible now vs usual for this hour; "low" -> the page shows a note
        "traffic": (snaps[-1][3] if snaps else None),
        "delay_s": DELAY_S, "poll_s": poller.poll_s if poller else None,
        "last_error": poller.last_error if poller else "live polling disabled",
        "quality": q,
        "model_usable": bool(q and q["enough"]),
        "baseline_min": round(baseline, 1), "baseline_period": baseline_period(m), "hour": hour,
    }


app.mount("/", StaticFiles(directory=str(resources.files("airspace") / "web"), html=True), name="web")
