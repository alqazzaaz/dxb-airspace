"""Are fewer aircraft visible RIGHT NOW than usual? (The daily data check only judges the last finished day.)

The live feed sometimes shows very few aircraft for hours. The live map compares the airline aircraft seen
inside the 40 NM ring (average over the last WINDOW_S) with the usual number for that hour: the median of
the last KEEP_DAYS days that passed the daily data check. Below LOW_RATIO of it, the page shows a note.

It is only a note, predictions stay visible: on Jul - Dec 2026 archive days simulated at the live poll rate,
the model was still clearly better than the simple rules below half of the usual number (663 arrivals on
95 days; error 0.8 - 1.2 min lower, 95 % interval; tested with a 30-min average). Limit of that test: only
completely tracked arrivals
have a known result. A low count can also simply mean fewer flights; the check cannot tell the two apart.

The usual numbers are built from the archive by the daily pipeline (`refresh`) and written to
derived/usual_traffic.json, counted the same way as live (one look per poll, fresh positions only).
"""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from airspace import labels as L
from airspace import livetrack as LT
from airspace.coverage import day_quality

KEEP_DAYS = 28
MIN_DAYS = 7          # fewer good days than this: no usual value, so no check
WINDOW_S = 600        # short, so the note appears soon after a sudden drop
LOW_RATIO = 0.5
COUNT_POLL_S = 180
_REF = L.airport_reference()["DXB"]


def in_ring(lat, lon):
    return L.dist_km(*_REF, lat, lon) <= L.ASMA_RADIUS_KM


def day_profile(data_dir: Path, day: str) -> list[float] | None:
    """Average number of airborne aircraft inside the ring per poll, for each UTC hour of one archive day."""
    f = data_dir / "adsblol" / "traces" / f"date={day}" / "part-0.parquet"
    if not f.exists():
        return None
    p = LT.thin(pd.read_parquet(f, columns=["hex", "t", "lat", "lon", "on_ground"]), COUNT_POLL_S)
    p = p[~p.on_ground.astype(bool).to_numpy()]
    p = p[in_ring(p.lat.to_numpy(float), p.lon.to_numpy(float))]
    slot = ((p.t - pd.Timestamp(day, tz="UTC").timestamp()) // COUNT_POLL_S).astype(int)
    per_poll = slot.value_counts().reindex(range(86400 // COUNT_POLL_S), fill_value=0).sort_index()
    return [round(float(x), 2) for x in per_poll.to_numpy().reshape(24, -1).mean(axis=1)]


def load_usual(data_dir: Path) -> list[float] | None:
    f = data_dir / "derived" / "usual_traffic.json"
    return json.loads(f.read_text())["usual_by_utc_hour"] if f.exists() else None


def refresh(data_dir: Path, today: date) -> dict:
    """Update derived/usual_traffic.json; only days not counted yet are read."""
    out = data_dir / "derived" / "usual_traffic.json"
    old = json.loads(out.read_text())["days"] if out.exists() else {}
    days = {}
    for back in range(KEEP_DAYS, 0, -1):
        d = (today - timedelta(days=back)).isoformat()
        q = day_quality(data_dir, d)
        if q and q["enough"]:
            prof = old.get(d) or day_profile(data_dir, d)
            if prof:
                days[d] = prof
    usual = [round(float(x), 2) for x in np.median(list(days.values()), axis=0)] if len(days) >= MIN_DAYS else None
    res = {"usual_by_utc_hour": usual, "days": days}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out)
    return res


def check(counts: list[tuple[float, int]], usual: list[float] | None, now: float) -> dict | None:
    """counts: (poll time, aircraft in the ring). None if there is nothing to compare with."""
    recent = [n for t, n in counts if now - WINDOW_S < t <= now]
    if not usual or not recent:
        return None
    expected = usual[int(now % 86400 // 3600)]
    seen = float(np.mean(recent))
    ratio = seen / expected if expected > 0 else 1.0
    return {"seen": round(seen, 1), "usual": round(expected, 1), "ratio": round(ratio, 2), "low": ratio < LOW_RATIO}
