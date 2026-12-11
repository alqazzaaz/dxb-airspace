"""Buffered Parquet writer, partitioned by UTC date.

Layout:  <data_dir>/<table>/date=YYYY-MM-DD/part-<HHMMSS>-<rand>.parquet
Files are written to a temp name and renamed, so a crash never leaves a half-written file.
"""

import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

STATES_SCHEMA = pa.schema([
    ("poll_time", pa.int64()),        # OpenSky response `time` (unix s)
    ("is_backfill", pa.bool_()),
    ("icao24", pa.string()),
    ("callsign", pa.string()),
    ("origin_country", pa.string()),
    ("time_position", pa.int64()),
    ("last_contact", pa.int64()),
    ("longitude", pa.float64()),
    ("latitude", pa.float64()),
    ("baro_altitude", pa.float64()),
    ("on_ground", pa.bool_()),
    ("velocity", pa.float64()),
    ("true_track", pa.float64()),
    ("vertical_rate", pa.float64()),
    ("geo_altitude", pa.float64()),
    ("squawk", pa.string()),
    ("spi", pa.bool_()),
    ("position_source", pa.int32()),
    ("category", pa.int32()),
])

# One row per API request: lets us measure coverage gaps, credit use and drop rates.
POLLS_SCHEMA = pa.schema([
    ("poll_time", pa.int64()),
    ("requested_time", pa.int64()),   # null for live polls
    ("is_backfill", pa.bool_()),
    ("status", pa.int32()),
    ("latency_ms", pa.int32()),
    ("credits_remaining", pa.int32()),
    ("n_states", pa.int32()),
    ("n_kept", pa.int32()),
    ("n_dropped", pa.int32()),        # anonymous count of non-airline aircraft
])

# Counts of airline-style operator prefixes that were dropped (not on the allowlist),
# to review whether the allowlist misses real airlines. Operator codes only, no callsigns.
DROPPED_SCHEMA = pa.schema([
    ("date", pa.string()),
    ("prefix", pa.string()),
    ("count", pa.int32()),
])

SCHEMAS = {"states": STATES_SCHEMA, "polls": POLLS_SCHEMA, "dropped_prefixes": DROPPED_SCHEMA}


def utc_date(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


class ParquetBuffer:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self._rows: dict[str, list[dict]] = defaultdict(list)

    def add(self, table: str, rows: list[dict]) -> None:
        if table not in SCHEMAS:
            raise KeyError(table)
        self._rows[table].extend(rows)

    def pending(self) -> int:
        return sum(len(v) for v in self._rows.values())

    def flush(self, now: int) -> list[Path]:
        written = []
        stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%H%M%S")
        for table, rows in self._rows.items():
            if not rows:
                continue
            by_date: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                key = r["date"] if table == "dropped_prefixes" else utc_date(r["poll_time"])
                by_date[key].append(r)
            for date, date_rows in by_date.items():
                out_dir = self.data_dir / table / f"date={date}"
                out_dir.mkdir(parents=True, exist_ok=True)
                name = f"part-{stamp}-{uuid.uuid4().hex[:8]}.parquet"
                tmp = out_dir / f".{name}.tmp"
                pq.write_table(pa.Table.from_pylist(date_rows, schema=SCHEMAS[table]), tmp,
                               compression="zstd")
                os.replace(tmp, out_dir / name)
                written.append(out_dir / name)
        self._rows.clear()
        return written
