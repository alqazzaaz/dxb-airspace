import pyarrow.parquet as pq

from airspace.collector import missed_slots
from airspace.opensky import parse_states
from airspace.storage import ParquetBuffer

RAW = [
    # icao24, callsign, country, time_pos, last_contact, lon, lat, baro, on_ground, vel,
    # track, vrate, sensors, geo_alt, squawk, spi, pos_source  (no category: extended=0)
    ["896123", "UAE5    ", "United Arab Emirates", 1796558360, 1796558362, 55.3, 25.2,
     1200.0, False, 90.5, 120.0, -4.2, None, 1250.0, "1234", False, 0],
]


def test_parse_states_maps_fields_and_strips_callsign():
    rows = parse_states(RAW)
    assert rows[0]["callsign"] == "UAE5"
    assert rows[0]["latitude"] == 25.2
    assert rows[0]["category"] is None
    assert "sensors" not in rows[0]
    assert parse_states(None) == []


def test_parse_blank_callsign_becomes_none():
    raw = [RAW[0][:1] + ["        "] + RAW[0][2:]]
    assert parse_states(raw)[0]["callsign"] is None


def test_buffer_roundtrip_partitions_by_utc_date(tmp_path):
    buf = ParquetBuffer(tmp_path)
    row = parse_states(RAW)[0] | {"poll_time": 1796558360, "is_backfill": False}
    buf.add("states", [row])
    files = buf.flush(now=1796558400)
    assert len(files) == 1
    assert files[0].parent.name == "date=2026-12-06"
    table = pq.read_table(files[0])
    assert table.num_rows == 1
    assert table.column("callsign")[0].as_py() == "UAE5"
    assert buf.pending() == 0
    assert not list(tmp_path.rglob("*.tmp"))


def test_missed_slots_respects_backfill_window():
    assert missed_slots(last_ok=1000, now=1100, interval=30) == [1030, 1060]
    slots = missed_slots(last_ok=0, now=10_000, interval=30, max_age=100)
    assert slots and all(t >= 9_900 for t in slots)
