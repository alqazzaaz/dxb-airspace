"""ASMA labels from ADS-B tracks (adsb.lol archive points, see adsblol_archive.TRACE_SCHEMA).

Follows EUROCONTROL "Additional ASMA time performance indicator document" Ed. 01.00 (2023-03-16)
where possible, adapted to ADS-B-only data (see CLAUDE.md, "Our adaptations"):
- landing time and runway are derived from the track + OSM runway geometry (no airport data);
- entry time ET = FIRST crossing into the 40 NM cylinder (p.9), linearly interpolated between the
  last point outside and the first point inside (p.14 mentions interpolation);
- a flight is only labelled if it was tracked continuously from outside the ring to touchdown,
  otherwise coverage gaps would make transit times too short.
"""

import json
import math
from dataclasses import asdict, dataclass
from importlib import resources

import numpy as np
import pandas as pd

NM_KM = 1.852
ASMA_RADIUS_KM = 40 * NM_KM
EARTH_KM = 6371.0
MAX_TRANSIT_S = 120 * 60          # EUROCONTROL filter: transit > 120 min is excluded (p.12)
LOOKBACK_S = 3 * 3600             # search window for the entry before touchdown
MAX_ENTRY_GAP_S = 60              # last-outside -> first-inside points at most this far apart
MAX_INSIDE_GAP_S = 180            # no hole longer than this between entry and touchdown
ALIGN_DEG = 20                    # track vs runway heading on final
CENTERLINE_M = 150                # lateral distance to the runway centerline (line, not segment)
FINAL_KM = 8                      # aligned points this close to the threshold count as "on final"
TOUCHDOWN_KM = 1.0                # airborne touchdown estimate allowed this far before the threshold

# ASMA sectors for DXB from the entry-bearing histogram (EUROCONTROL p.10). 2026-12-11, 27,626
# continuously tracked arrivals (Dec 2025 full coverage + Nov/Dec 2026): four flows, peaks at
# ~110 deg (ESE), ~300 deg (WNW), ~30-40 deg (NNE, ~5%), ~240 deg (WSW, ~3%). NNE/WSW were barely
# visible in the Nov 2026 data alone (lower coverage). Bearings outside all four -> "other".
SECTORS = {"DXB": {"NNE": (10, 80), "ESE": (90, 150), "WSW": (200, 260), "WNW": (270, 340)}}


def sector_of(airport: str, bearing: float | None) -> str | None:
    if bearing is None or bearing != bearing:
        return None
    for name, (lo, hi) in SECTORS.get(airport, {}).items():
        if lo <= bearing < hi:
            return name
    return "other"


def load_runways() -> dict:
    return json.loads(resources.files("airspace.data").joinpath("runways.json").read_text("utf-8"))["airports"]


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(np.asarray(lon2) - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2)
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


@dataclass(frozen=True)
class RunwayEnd:
    airport: str
    name: str            # landing direction, e.g. "12L"
    lat: float           # threshold (start of this landing direction)
    lon: float
    heading: float       # true course from this threshold to the opposite end
    length_km: float


def runway_ends(runways: dict | None = None) -> list[RunwayEnd]:
    out = []
    for apt, info in (runways or load_runways()).items():
        for rwy in info["runways"]:
            (n1, e1), (n2, e2) = rwy["ends"].items()
            for (name, a), (_, b) in (((n1, e1), (n2, e2)), ((n2, e2), (n1, e1))):
                out.append(RunwayEnd(apt, name, a[0], a[1], float(bearing_deg(a[0], a[1], b[0], b[1])),
                                     float(dist_km(a[0], a[1], b[0], b[1]))))
    return out


def airport_reference(runways: dict | None = None) -> dict[str, tuple[float, float]]:
    """Mean of runway end coordinates: a stand-in for the official ARP (within a few hundred m)."""
    ref = {}
    for apt, info in (runways or load_runways()).items():
        pts = [p for r in info["runways"] for p in r["ends"].values()]
        ref[apt] = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
    return ref


def _angle_diff(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def match_final(lat, lon, track, end: RunwayEnd):
    """Boolean mask: point is on the extended centerline of `end`, flying its direction,
    between FINAL_KM before the threshold and the far end of the runway."""
    d = dist_km(end.lat, end.lon, lat, lon)
    brg = bearing_deg(end.lat, end.lon, lat, lon)
    rel = np.radians(brg - end.heading)
    along = d * np.cos(rel)                  # + = past the threshold, along the landing direction
    cross_m = np.abs(d * np.sin(rel)) * 1000
    return ((cross_m < CENTERLINE_M) & (along > -FINAL_KM) & (along < end.length_km)
            & (_angle_diff(track, end.heading) < ALIGN_DEG))


@dataclass
class Arrival:
    hex: str
    callsign: str | None
    airport: str
    runway: str
    landing_t: float
    landing_from_ground_flag: bool | None  # True: first on_ground point; False: last aligned airborne
                                           # point near threshold; None: no usable touchdown
    entry_t: float | None
    entry_lat: float | None
    entry_lon: float | None
    entry_bearing: float | None      # from the airport reference point to the entry point
    transit_s: float | None
    valid: bool
    reason: str                      # why not valid ("" if valid)


def find_arrivals(g: pd.DataFrame, airport: str, ends: list[RunwayEnd], ref: tuple[float, float]) -> list[Arrival]:
    """g: points of ONE aircraft (hex), sorted by t."""
    t = g.t.to_numpy()
    lat, lon = g.lat.to_numpy(), g.lon.to_numpy()
    track = g.track_deg.to_numpy(dtype=float)
    ground = g.on_ground.to_numpy(dtype=bool)
    d_ref = dist_km(ref[0], ref[1], lat, lon)
    out = []
    for end in (e for e in ends if e.airport == airport):
        on_final = match_final(lat, lon, track, end) & ~ground
        if not on_final.any():
            continue
        idx = np.flatnonzero(on_final)
        # one approach = a run of final points without a > 5 min break (go-arounds create a new run)
        runs = np.split(idx, np.flatnonzero(np.diff(t[idx]) > 300) + 1)
        for run in runs:
            last_final = run[-1]
            # touchdown: first ground point within 3 min after the last final point, near the runway
            nxt = np.flatnonzero(ground[last_final:] & (t[last_final:] - t[last_final] < 180)
                                 & (dist_km(end.lat, end.lon, lat[last_final:], lon[last_final:]) < end.length_km + 0.5))
            from_ground = nxt.size > 0
            ti = last_final + nxt[0] if from_ground else last_final
            if not from_ground:
                # No ground point (receivers often lose aircraft below a few hundred ft). Accept the
                # last aligned airborne point as touchdown estimate if it is at most TOUCHDOWN_KM
                # before the threshold (at ~140 kt that is < ~15 s early); otherwise skip.
                if dist_km(end.lat, end.lon, lat[ti], lon[ti]) > 3:
                    continue  # approach lost well before the runway: not a usable landing
                d = dist_km(end.lat, end.lon, lat[ti], lon[ti])
                along = d * math.cos(math.radians(float(bearing_deg(end.lat, end.lon, lat[ti], lon[ti])) - end.heading))
                from_ground = None if along < -TOUCHDOWN_KM else False
            landing_t = float(t[ti])
            out.append(_with_entry(g, ti, landing_t, from_ground, end, ref, t, lat, lon, d_ref))
    # the same landing can match both directions' masks only in odd cases; keep earliest per 10 min
    out.sort(key=lambda a: a.landing_t)
    dedup = []
    for a in out:
        if not dedup or a.landing_t - dedup[-1].landing_t > 600:
            dedup.append(a)
    return dedup


def _with_entry(g, ti, landing_t, from_ground, end, ref, t, lat, lon, d_ref) -> Arrival:
    base = dict(hex=str(g.hex.iloc[ti]), callsign=g.callsign.iloc[ti], airport=end.airport, runway=end.name,
                landing_t=landing_t, landing_from_ground_flag=from_ground)
    lo = np.searchsorted(t, landing_t - LOOKBACK_S)
    # start after the last ground point before this approach (= departure of this flight)
    prev_ground = np.flatnonzero(g.on_ground.to_numpy(dtype=bool)[lo:ti] & (t[lo:ti] < landing_t - 600))
    if prev_ground.size:
        lo = lo + prev_ground[-1] + 1
    inside = d_ref[lo:ti + 1] <= ASMA_RADIUS_KM
    none = dict(entry_t=None, entry_lat=None, entry_lon=None, entry_bearing=None, transit_s=None)
    if not inside.any():
        return Arrival(**base, **none, valid=False, reason="never inside ring")
    first_in = lo + int(np.argmax(inside))
    if first_in == lo:
        return Arrival(**base, **none, valid=False, reason="first seen inside ring")
    out_i = first_in - 1
    gap_entry = t[first_in] - t[out_i]
    # interpolate the crossing linearly in distance
    f = (d_ref[out_i] - ASMA_RADIUS_KM) / max(d_ref[out_i] - d_ref[first_in], 1e-9)
    entry_t = float(t[out_i] + f * gap_entry)
    e_lat = float(lat[out_i] + f * (lat[first_in] - lat[out_i]))
    e_lon = float(lon[out_i] + f * (lon[first_in] - lon[out_i]))
    transit = landing_t - entry_t
    max_gap = float(np.max(np.diff(t[first_in:ti + 1]), initial=0))
    reason = ("entry gap" if gap_entry > MAX_ENTRY_GAP_S else
              "gap inside ring" if max_gap > MAX_INSIDE_GAP_S else
              "transit > 120 min" if transit > MAX_TRANSIT_S else
              "no touchdown point" if from_ground is None else "")
    return Arrival(**base, entry_t=entry_t, entry_lat=e_lat, entry_lon=e_lon,
                   entry_bearing=float(bearing_deg(ref[0], ref[1], e_lat, e_lon)), transit_s=transit,
                   valid=reason == "", reason=reason)


def arrivals_from_points(points: pd.DataFrame, airport: str = "DXB") -> pd.DataFrame:
    ends, ref = runway_ends(), airport_reference()[airport]
    rows = []
    for _, g in points.sort_values(["hex", "t"]).groupby("hex", sort=False):
        rows += [asdict(a) for a in find_arrivals(g.reset_index(drop=True), airport, ends, ref)]
    return pd.DataFrame(rows)
