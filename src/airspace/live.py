"""Live positions from the adsb.lol API (ODbL), for the map only.

- Polls /v2/point around DXB every POLL_S (180 s without a key = 480 req/day, under the 500/day
  keyless limit; 90 s with ADSBLOL_API_KEY = 960/day, under the 1,000/day key limit).
- Keeps only airborne aircraft with an allowlisted airline callsign (same rule as everywhere).
- Stores ONLY rounded positions, no identifiers, and serves the newest snapshot that is at least
  DELAY_S old, so the public map never shows aircraft in real time.
"""

import logging
import os
import secrets
import threading
import time
from collections import deque

import requests

from airspace.airlines import AirlineFilter

log = logging.getLogger("live")

URL = "https://api.adsb.lol/v2/point/{lat}/{lon}/{radius}"
DXB = (25.2528, 55.3644)
RADIUS_NM = 70           # a bit beyond the 40 NM ring
DELAY_S = 300
MAX_POS_AGE_S = 60       # ignore positions older than this (seen_pos)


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

    def poll_once(self) -> None:
        r = self.session.get(URL.format(lat=DXB[0], lon=DXB[1], radius=RADIUS_NM), timeout=20)
        if r.status_code == 429:
            raise RateLimited(int(r.headers.get("Retry-After", "600")))
        r.raise_for_status()
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if day != self._anon_day:  # fresh random ids every UTC day
            self._anon, self._anon_day = {}, day
        dots = []
        for ac in r.json().get("ac", []):
            if ac.get("lat") is None or ac.get("alt_baro") == "ground":
                continue
            if (ac.get("seen_pos") or 0) > MAX_POS_AGE_S:
                continue
            keep, _ = self.filter.classify((ac.get("flight") or "").strip())
            if keep:
                # random id (kept in memory only) so the map can glide a plane between snapshots
                aid = self._anon.setdefault(ac.get("hex", ""), secrets.randbelow(10**9))
                track = ac.get("track")
                dots.append([aid, round(ac["lat"], 3), round(ac["lon"], 3),
                             None if track is None else int(round(track))])
        self.snapshots.append((now, dots))
        self.last_error = None

    def delayed(self, now: float | None = None) -> list[tuple[float, list]]:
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
