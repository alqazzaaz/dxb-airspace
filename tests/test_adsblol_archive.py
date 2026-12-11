import gzip
import io
import json
import tarfile
from collections import Counter

from airspace.adsblol_archive import filter_trace, iter_traces
from airspace.airlines import AirlineFilter
from airspace.events import AIRPORTS, landings, takeoffs
from airspace.opensky import Bbox

BBOX = Bbox(24.0, 54.2, 26.2, 56.4)
DXB = AIRPORTS["DXB"]


def trace(callsign_at: dict[int, str], points: list[tuple]) -> dict:
    """points: (t_offset, lat, lon, alt). callsign_at: index -> callsign in details dict."""
    tr = []
    for i, (dt, lat, lon, alt) in enumerate(points):
        details = {"flight": callsign_at[i] + "  "} if i in callsign_at else None
        tr.append([dt, lat, lon, alt, 250.0, 90.0, 0, -800, details, "adsb_icao", alt if alt != "ground" else None])
    return {"icao": "abc123", "timestamp": 1_800_000_000.0, "trace": tr}


def test_filter_keeps_airline_points_in_bbox_and_backfills_callsign():
    t = trace({1: "UAE5"}, [(0, 25.0, 55.0, 9000), (4, 25.0, 55.1, 8000), (8, 40.0, 10.0, 8000)])
    dropped = Counter()
    rows = filter_trace(t, BBOX, AirlineFilter(frozenset({"UAE"})), dropped)
    assert [r["callsign"] for r in rows] == ["UAE5", "UAE5"]  # first point backfilled, outside-bbox point gone
    assert rows[0]["t"] == 1_800_000_000.0 and rows[0]["alt_baro_ft"] == 9000
    assert not dropped


def test_filter_drops_non_airline_and_counts_prefix_only():
    t = trace({0: "EFC12"}, [(0, 25.0, 55.0, 3000), (4, 25.0, 55.0, "ground")])
    dropped = Counter()
    assert filter_trace(t, BBOX, AirlineFilter(frozenset({"UAE"})), dropped) == []
    assert dropped == Counter({"EFC": 2})


def test_ground_point_has_null_altitude():
    t = trace({0: "UAE5"}, [(0, 25.0, 55.0, "ground")])
    (row,) = filter_trace(t, BBOX, AirlineFilter(frozenset({"UAE"})), Counter())
    assert row["on_ground"] and row["alt_baro_ft"] is None


def test_iter_traces_streams_gzipped_and_plain_members():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in (("./traces/23/trace_full_abc123.json", gzip.compress(b'{"a": 1}')),
                           ("./traces/24/trace_full_abc124.json", b'{"a": 2}'),
                           ("./acas/acas.csv.gz", b"x")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    buf.seek(0)
    assert [d["a"] for d in iter_traces(buf)] == [1, 2]


def test_landing_and_takeoff_detection():
    lat, lon = DXB
    arrival = [(0, lat + 0.5, lon, 12000, False), (60, lat + 0.02, lon, 800, False), (90, lat, lon, None, True)]
    assert list(landings(arrival)) == [(60, "DXB")]
    departure = [(0, lat, lon, None, True), (60, lat + 0.02, lon, 900, False), (300, lat + 0.4, lon, 9000, False)]
    assert list(takeoffs(departure)) == [(60, "DXB")]
    assert list(landings(departure)) == []
