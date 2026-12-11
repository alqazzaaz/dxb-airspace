"""Reachability check for the OpenSky REST API (OAuth2 client credentials).

Gets a token, makes ONE /states/all request for the Dubai bbox (costs 1 credit),
and prints status, remaining credits and an anonymous aircraft count.
Prints no callsigns/ICAO24 and stores nothing.

Usage (stdlib only, no installs needed):
    export OPENSKY_CLIENT_ID=...      # PowerShell: $env:OPENSKY_CLIENT_ID="..."
    export OPENSKY_CLIENT_SECRET=...
    python scripts/check_opensky.py
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network"
    "/protocol/openid-connect/token"
)
STATES_URL = "https://opensky-network.org/api/states/all"
# DXB, DWC, Sharjah. 1.0 x 1.2 deg = 1.2 sq deg -> 1 credit per request (docs: <=25 sq deg)
BBOX = {"lamin": 24.6, "lomin": 54.8, "lamax": 25.6, "lomax": 56.0}


def get_token(client_id: str, client_secret: str) -> str:
    body = urllib.parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
    ).encode()
    req = urllib.request.Request(TOKEN_URL, data=body, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.load(resp)
    print(f"token: OK (expires_in={payload.get('expires_in')} s)")
    return payload["access_token"]


def main() -> int:
    client_id = os.environ.get("OPENSKY_CLIENT_ID")
    client_secret = os.environ.get("OPENSKY_CLIENT_SECRET")
    if not client_id or not client_secret:
        print("Set OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET first.")
        return 2

    try:
        token = get_token(client_id, client_secret)
    except urllib.error.HTTPError as e:
        print(f"token request failed: HTTP {e.code} {e.reason}")
        return 1
    except urllib.error.URLError as e:
        print(f"token endpoint unreachable: {e.reason}")
        return 1

    url = f"{STATES_URL}?{urllib.parse.urlencode(BBOX)}"
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            remaining = resp.headers.get("X-Rate-Limit-Remaining")
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        print(f"states request failed: HTTP {e.code} {e.reason}")
        retry = e.headers.get("X-Rate-Limit-Retry-After-Seconds") if e.headers else None
        if retry:
            print(f"retry after: {retry} s")
        return 1
    except urllib.error.URLError as e:
        print(f"API unreachable: {e.reason}")
        return 1

    states = data.get("states") or []
    # index 8 = on_ground, index 1 = callsign (only checked for blank, never printed)
    on_ground = sum(1 for s in states if s[8])
    blank_callsign = sum(1 for s in states if not (s[1] or "").strip())
    print(f"states: HTTP {status}, data time={data.get('time')}")
    print(f"credits remaining: {remaining}")
    print(
        f"aircraft in bbox: {len(states)} "
        f"(on ground: {on_ground}, blank callsign: {blank_callsign})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
