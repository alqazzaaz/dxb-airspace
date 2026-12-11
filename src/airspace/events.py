"""Landing / takeoff detection from a single aircraft's track. Shared by the importer (daily
coverage stats) and, later, the label pipeline.

Rule (simple, deliberately transparent):
- landing: the aircraft gets low (< LOW_FT or on ground) within NEAR_KM of an airport reference
  point after having been above HIGH_FT since its previous landing.
- takeoff: low/ground near an airport, then above HIGH_FT.
Airport reference points are approximate (~1 km); confirm with OSM before modelling.
"""

import math
from collections.abc import Iterable, Iterator

AIRPORTS = {"DXB": (25.2528, 55.3644), "DWC": (24.8964, 55.1614), "SHJ": (25.3286, 55.5172)}
NEAR_KM, LOW_FT, HIGH_FT = 8.0, 1000, 5000

# (t, lat, lon, alt_ft or None, on_ground)
Point = tuple[float, float, float, float | None, bool]


def km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 12742.0 * math.asin(math.sqrt(a))


def _near_airport(lat: float, lon: float) -> str | None:
    for code, (la, lo) in AIRPORTS.items():
        if km(lat, lon, la, lo) < NEAR_KM:
            return code
    return None


def _low(alt: float | None, ground: bool) -> bool:
    return ground or (alt is not None and alt < LOW_FT)


def landings(points: Iterable[Point]) -> Iterator[tuple[float, str]]:
    armed = False
    for t, lat, lon, alt, ground in points:
        if not ground and alt is not None and alt > HIGH_FT:
            armed = True
        elif armed and _low(alt, ground) and (code := _near_airport(lat, lon)):
            yield t, code
            armed = False


def takeoffs(points: Iterable[Point]) -> Iterator[tuple[float, str]]:
    last = None
    for t, lat, lon, alt, ground in points:
        if _low(alt, ground):
            if code := _near_airport(lat, lon):
                last = (t, code)
        elif alt is not None and alt > HIGH_FT and last:
            yield last
            last = None
