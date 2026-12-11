"""Minimal OpenSky REST client (OAuth2 client credentials, /states/all).

Docs: https://openskynetwork.github.io/opensky-api/rest.html (read 2026-12-06)
- Token expires after 30 min; 401 = expired/invalid token.
- 429 = credits exhausted; X-Rate-Limit-Retry-After-Seconds says how long to wait.
- X-Rate-Limit-Remaining = remaining credits.
- Authenticated users may request `time` up to 1 hour in the past.
"""

import time
from dataclasses import dataclass, field

import requests

TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network"
    "/protocol/openid-connect/token"
)
STATES_URL = "https://opensky-network.org/api/states/all"

# State vector fields in documented order. Index 12 (sensors) is null unless sensor
# filtering is used, so we drop it. Index 17 (category) only comes with extended=1.
FIELDS = [
    "icao24", "callsign", "origin_country", "time_position", "last_contact",
    "longitude", "latitude", "baro_altitude", "on_ground", "velocity",
    "true_track", "vertical_rate", "sensors", "geo_altitude", "squawk",
    "spi", "position_source", "category",
]


class RateLimited(Exception):
    def __init__(self, retry_after_s: int):
        super().__init__(f"rate limited, retry after {retry_after_s}s")
        self.retry_after_s = retry_after_s


@dataclass
class Bbox:
    lamin: float
    lomin: float
    lamax: float
    lomax: float

    def params(self) -> dict:
        return {"lamin": self.lamin, "lomin": self.lomin, "lamax": self.lamax, "lomax": self.lomax}


@dataclass
class StatesResponse:
    time: int
    states: list[dict]
    credits_remaining: int | None
    status: int
    latency_ms: int
    raw_count: int = field(default=0)


class TokenManager:
    def __init__(self, session: requests.Session, client_id: str, client_secret: str,
                 refresh_margin_s: int = 60):
        self._session = session
        self._client_id = client_id
        self._client_secret = client_secret
        self._margin = refresh_margin_s
        self._token: str | None = None
        self._expires_at = 0.0

    def get(self) -> str:
        if self._token is None or time.monotonic() >= self._expires_at - self._margin:
            self._fetch()
        return self._token  # type: ignore[return-value]

    def invalidate(self) -> None:
        self._token = None

    def _fetch(self) -> None:
        resp = self._session.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        self._token = payload["access_token"]
        self._expires_at = time.monotonic() + int(payload.get("expires_in", 1800))


def parse_states(raw_states: list[list] | None) -> list[dict]:
    rows = []
    for s in raw_states or []:
        row = {name: (s[i] if i < len(s) else None) for i, name in enumerate(FIELDS)}
        row.pop("sensors")
        if isinstance(row["callsign"], str):
            row["callsign"] = row["callsign"].strip() or None
        rows.append(row)
    return rows


class OpenSkyClient:
    def __init__(self, session: requests.Session, tokens: TokenManager):
        self._session = session
        self._tokens = tokens

    def fetch_states(self, bbox: Bbox, at: int | None = None, extended: bool = False) -> StatesResponse:
        params = bbox.params()
        if at is not None:
            params["time"] = at
        if extended:
            params["extended"] = 1

        for attempt in range(2):
            t0 = time.monotonic()
            resp = self._session.get(
                STATES_URL,
                params=params,
                headers={"Authorization": f"Bearer {self._tokens.get()}"},
                timeout=30,
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            if resp.status_code == 401 and attempt == 0:
                self._tokens.invalidate()
                continue
            break

        if resp.status_code == 429:
            retry = resp.headers.get("X-Rate-Limit-Retry-After-Seconds")
            raise RateLimited(int(retry) if retry and retry.isdigit() else 300)
        resp.raise_for_status()

        data = resp.json()
        remaining = resp.headers.get("X-Rate-Limit-Remaining")
        raw = data.get("states") or []
        return StatesResponse(
            time=int(data["time"]),
            states=parse_states(raw),
            credits_remaining=int(remaining) if remaining and remaining.isdigit() else None,
            status=resp.status_code,
            latency_ms=latency_ms,
            raw_count=len(raw),
        )
