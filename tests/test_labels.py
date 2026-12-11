import math

import numpy as np
import pandas as pd

from airspace.labels import (ASMA_RADIUS_KM, airport_reference, arrivals_from_points, bearing_deg,
                             dist_km, runway_ends, sector_of)

END_30L = next(e for e in runway_ends() if e.airport == "DXB" and e.name == "30L")
REF = airport_reference()["DXB"]


def offset(lat, lon, brg_deg, km):
    """Point km away from (lat, lon) along brg_deg (small-distance approximation is fine here)."""
    dlat = km * math.cos(math.radians(brg_deg)) / 111.2
    dlon = km * math.sin(math.radians(brg_deg)) / (111.2 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def straight_in(gap_at_km=None, ground=True, speed_kms=0.08, step_s=4):
    """Approach to 30L from 100 km out on the extended centerline, then roll-out on the runway."""
    rows, t = [], 1_800_000_000.0
    back = (END_30L.heading + 180) % 360
    for km in np.arange(100, 0, -speed_kms * step_s):
        if gap_at_km and gap_at_km[0] > km > gap_at_km[1]:
            t += step_s
            continue
        lat, lon = offset(END_30L.lat, END_30L.lon, back, km)
        rows.append(dict(hex="abc123", callsign="UAE5", t=t, lat=lat, lon=lon, on_ground=False,
                         track_deg=END_30L.heading, alt_baro_ft=int(km * 300)))
        t += step_s
    landing_t = t
    for km in np.arange(0.3, 2.0, 0.2) if ground else []:
        lat, lon = offset(END_30L.lat, END_30L.lon, END_30L.heading, km)
        rows.append(dict(hex="abc123", callsign="UAE5", t=t, lat=lat, lon=lon, on_ground=True,
                         track_deg=END_30L.heading, alt_baro_ft=None))
        t += step_s
    return pd.DataFrame(rows), landing_t


def test_straight_in_is_valid_with_expected_transit_and_runway():
    pts, landing_t = straight_in()
    (a,) = arrivals_from_points(pts).itertuples()
    assert a.valid and a.runway == "30L" and a.landing_from_ground_flag
    assert abs(a.landing_t - landing_t) < 10
    # entry point lies on the ring; transit ~ distance along the path / speed
    assert abs(dist_km(REF[0], REF[1], a.entry_lat, a.entry_lon) - ASMA_RADIUS_KM) < 0.5
    path_km = dist_km(END_30L.lat, END_30L.lon, a.entry_lat, a.entry_lon)
    assert abs(a.transit_s - path_km / 0.08) < 30
    assert sector_of("DXB", a.entry_bearing) == "ESE"


def test_gap_inside_ring_makes_label_invalid():
    pts, _ = straight_in(gap_at_km=(45, 25))  # 20 km at 0.08 km/s = 250 s > MAX_INSIDE_GAP_S
    (a,) = arrivals_from_points(pts).itertuples()
    assert not a.valid and a.reason == "gap inside ring"


def test_first_seen_inside_ring_is_invalid():
    pts, _ = straight_in()
    pts = pts[dist_km(REF[0], REF[1], pts.lat, pts.lon) < ASMA_RADIUS_KM - 5]
    (a,) = arrivals_from_points(pts).itertuples()
    assert not a.valid and a.reason == "first seen inside ring"


def test_airborne_touchdown_estimate_when_no_ground_points():
    pts, landing_t = straight_in(ground=False)
    (a,) = arrivals_from_points(pts).itertuples()
    assert a.valid and a.landing_from_ground_flag is False
    assert abs(a.landing_t - landing_t) < 20


def test_bearing_sanity():
    assert abs(bearing_deg(25.0, 55.0, 26.0, 55.0) - 0) < 1e-6
    assert abs(bearing_deg(25.0, 55.0, 25.0, 56.0) - 90) < 1
