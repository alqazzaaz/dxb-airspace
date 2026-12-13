"""Live positions from the adsb.lol API (ODbL), for the map only.

- Polls /v2/point around DXB every POLL_S (180 s without a key = 480 req/day, under the 500/day
  keyless limit; 90 s with ADSBLOL_API_KEY = 960/day, under the 1,000/day key limit).
- Keeps only aircraft with an allowlisted airline callsign (same rule as everywhere).
- Snapshots for the map hold ONLY rounded positions of airborne aircraft, no identifiers, and the newest
  snapshot served is at least DELAY_S old, so the public map never shows aircraft in real time.
- If a live model bundle exists (airspace.train_live), the last 3 h of positions are kept IN MEMORY to
  compute live predictions (airspace.liveserve); dots of predicted aircraft carry the predicted minutes.
"""

import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path

import pandas as pd
import requests

from airspace import traffic
from airspace.airlines import AirlineFilter

log = logging.getLogger("live")

URL = "https://api.adsb.lol/v2/point/{lat}/{lon}/{radius}"
DXB = (25.2528, 55.3644)
RADIUS_NM = 70           # a bit beyond the 40 NM ring
DELAY_S = 300
MAX_POS_AGE_S = 60       # ignore positions older than this (seen_pos)
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
LIVE_BUNDLE = DATA_DIR / "models" / "live"
TRACK_S = 3 * 3600       # positions kept in memory for the live engine


class LivePoller:
    def __init__(self, session: requests.Session | None = None, airline_filter: AirlineFilter | None = None):
        self.key = os.environ.get("ADSBLOL_API_KEY") or None
        self.poll_s = 90 if self.key else 180
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "dubai-airspace-congestion-map/0.1 (student project)"
        if self.key:
            self.session.headers["x-api-key"] = self.key
        self.filter = airline_filter or AirlineFilter()
        self.snapshots: deque[tuple[float, list[list[float]]]] = deque(maxlen=60)
        self.last_error: str | None = None
        self._anon: dict[str, int] = {}
        self._anon_day: str | None = None
        self.stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.track: dict[str, deque] = {}       # hex -> recent positions (memory only)
        self.predictor = None
        self._bundle_mtime: float | None = None
        self.summary: dict | None = None
        self.counts: deque[tuple[float, int]] = deque(maxlen=60)   # (poll time, aircraft in the 40 NM ring)

    def _load_predictor(self) -> None:
        """(Re)load the live model when its bundle appears or changes (after a promoted retrain)."""
        f = LIVE_BUNDLE / "meta.json"
        try:
            m = f.stat().st_mtime if f.exists() else None
            if m != self._bundle_mtime:
                from airspace.liveserve import LivePredictor
                self.predictor = LivePredictor(LIVE_BUNDLE) if m else None
                self._bundle_mtime = m
        except Exception as e:   # no model -> map without predictions, never a broken poller
            self.predictor, self._bundle_mtime = None, None
            log.warning("live model not loaded", extra={"fields": {"error": repr(e)[:200]}})

    def _remember(self, hx: str, ac: dict, now: float) -> None:
        """Keep the position for the live engine, at most one per model poll interval (so a faster key
        poll still gives the model the spacing it was trained on)."""
        step = self.predictor.poll_s if self.predictor else self.poll_s
        q = self.track.setdefault(hx, deque())
        t = now - float(ac.get("seen_pos") or 0)
        if q and t - q[-1][2] < step - 30:
            return
        ground = ac.get("alt_baro") == "ground"
        q.append((hx, (ac.get("flight") or "").strip(), t, ac["lat"], ac["lon"],
                  None if ground else ac.get("alt_baro"), ground, ac.get("gs"), ac.get("track")))
        while q and q[0][2] < now - TRACK_S:
            q.popleft()

    def _predict(self, now: float) -> dict[str, float]:
        for hx in [h for h, q in self.track.items() if not q or q[-1][2] < now - TRACK_S]:
            del self.track[hx]
        if not self.predictor:
            self.summary = None
            return {}
        try:
            pts = pd.DataFrame([p for q in self.track.values() for p in q], columns=_POINT_COLS)
            pts[["alt_baro_ft", "gs_kt", "track_deg"]] = pts[["alt_baro_ft", "gs_kt", "track_deg"]].astype(float)
            preds, self.summary = self.predictor.predict(pts, now)
            return preds
        except Exception as e:
            self.summary = None
            log.warning("live prediction failed", extra={"fields": {"error": repr(e)[:200]}})
            return {}

    def _traffic(self, now: float, seen: list) -> dict | None:
        """Aircraft visible in the ring now vs the usual number for this hour (airspace.traffic)."""
        self.counts.append((now, sum(bool(traffic.in_ring(ac["lat"], ac["lon"])) for _, ac in seen)))
        try:
            return traffic.check(list(self.counts), traffic.load_usual(DATA_DIR), now)
        except (OSError, ValueError, KeyError) as e:   # never break the map over a note
            log.warning("traffic check failed", extra={"fields": {"error": repr(e)[:200]}})
            return None

    def poll_once(self) -> None:
        r = self.session.get(URL.format(lat=DXB[0], lon=DXB[1], radius=RADIUS_NM), timeout=20)
        if r.status_code == 429:
            raise RateLimited(int(r.headers.get("Retry-After", "600")))
        r.raise_for_status()
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if day != self._anon_day:  # fresh random ids every UTC day
            self._anon, self._anon_day = {}, day
        self._load_predictor()
        seen = []
        for ac in r.json().get("ac", []):
            if ac.get("lat") is None or (ac.get("seen_pos") or 0) > MAX_POS_AGE_S:
                continue
            keep, _ = self.filter.classify((ac.get("flight") or "").strip())
            if keep:
                hx = ac.get("hex", "")
                self._remember(hx, ac, now)
                if ac.get("alt_baro") != "ground":
                    seen.append((hx, ac))
        preds = self._predict(now)
        dots = []
        for hx, ac in seen:
            # random id (kept in memory only) so the map can glide a plane between snapshots
            aid = self._anon.setdefault(hx, secrets.randbelow(10**9))
            track = ac.get("track")
            dots.append([aid, round(ac["lat"], 3), round(ac["lon"], 3),
                         None if track is None else int(round(track)), preds.get(hx)])
        # the engine keeps an aircraft "in the ring" for a while after it drops out of the feed;
        # the page counts only predicted aircraft it can actually draw
        summary = self.summary and {**self.summary, "n_visible": sum(d[4] is not None for d in dots)}
        self.snapshots.append((now, dots, summary, self._traffic(now, seen)))
        self.last_error = None

    def delayed(self, now: float | None = None) -> list[tuple]:
        """The last two snapshots that are at least DELAY_S old (older first), so the map can
        animate from one to the other while staying >= DELAY_S behind real time."""
        cutoff = (now or time.time()) - DELAY_S
        return [s for s in self.snapshots if s[0] <= cutoff][-2:]

    def run(self) -> None:
        while not self.stop.is_set():
            wait = self.poll_s
            try:
                self.poll_once()
            except RateLimited as e:
                self.last_error = f"rate limited, retry in {e.retry_after_s} s"
                wait = max(wait, e.retry_after_s)
                log.warning("adsb.lol rate limited", extra={"fields": {"retry_after_s": e.retry_after_s}})
            except (requests.RequestException, ValueError) as e:
                self.last_error = type(e).__name__
                log.warning("adsb.lol poll failed", extra={"fields": {"error": repr(e)[:200]}})
            self.stop.wait(wait)

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, daemon=True, name="live-poller")
        self._thread.start()


class RateLimited(Exception):
    def __init__(self, retry_after_s: int):
        super().__init__(retry_after_s)
        self.retry_after_s = retry_after_s


_POINT_COLS = ["hex", "callsign", "t", "lat", "lon", "alt_baro_ft", "on_ground", "gs_kt", "track_deg"]
