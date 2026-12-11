"""Import the adsb.lol daily archive (ODbL 1.0, https://www.adsb.lol/docs/open-data/historical).

For each UTC day, the release `v<YYYY.MM.DD>-planes-readsb-prod-0` (GitHub adsblol/globe_history_<year>)
is streamed straight from GitHub through tarfile in stream mode, so the ~3.5 GB world archive is
never written to disk. Only points inside the bbox whose callsign is on the airline allowlist are
kept (same rule as the OpenSky collector: no military/government/private/VIP traffic is stored).

Output (partitioned like the collector's data):
  <data>/adsblol/traces/date=YYYY-MM-DD/part-0.parquet   filtered points
  <data>/adsblol/manifest/YYYY-MM-DD.json                 per-day stats incl. coverage counts
A day with a manifest is skipped unless --force. Files are written to a temp name and renamed.

Trace point layout (readsb trace_full JSON, verified on real files 2026-12-08):
  [t_offset_s, lat, lon, alt_baro_ft | "ground" | None, gs_kt, track, flags, vrate_fpm,
   details dict | None (carries "flight" = callsign), source, alt_geom_ft, ...]
"""

import argparse
import gzip
import json
import logging
import os
import shutil
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import IO

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import sentry_sdk

from airspace.airlines import AirlineFilter
from airspace.collector import DEFAULT_BBOX, JsonFormatter
from airspace.events import landings, takeoffs
from airspace.opensky import Bbox

log = logging.getLogger("adsblol_import")

RELEASE_API = "https://api.github.com/repos/adsblol/{repo}/releases/tags/{tag}"
INSTANCE = "readsb-prod-0"
CHUNK_ROWS = 20_000  # rows are Python dicts until written; 100k was enough to OOM some days at 512 MB

TRACE_SCHEMA = pa.schema([
    ("hex", pa.string()),          # ICAO 24-bit address; "~" prefix = non-ICAO (TIS-B etc.)
    ("callsign", pa.string()),
    ("t", pa.float64()),           # unix seconds
    ("lat", pa.float64()),
    ("lon", pa.float64()),
    ("alt_baro_ft", pa.int32()),   # null when on ground or unknown
    ("on_ground", pa.bool_()),
    ("gs_kt", pa.float32()),
    ("track_deg", pa.float32()),
    ("vrate_fpm", pa.int32()),
    ("alt_geom_ft", pa.int32()),
    ("flags", pa.int32()),         # raw readsb flags, kept uninterpreted
    ("source", pa.string()),       # adsb_icao / mlat / tisb_* / ...
])


MIN_FREE_BYTES = 3 * 10**9


class ReleaseNotFound(Exception):
    pass


class DiskFull(Exception):
    pass


def release_urls(session: requests.Session, day: date) -> list[str]:
    tag = f"v{day:%Y.%m.%d}-planes-{INSTANCE}"
    for repo in (f"globe_history_{day.year}", "globe_history"):
        r = session.get(RELEASE_API.format(repo=repo, tag=tag), timeout=30)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        urls = sorted((a["name"], a["browser_download_url"]) for a in r.json().get("assets", [])
                      if ".tar" in a["name"])
        if urls:
            return [u for _, u in urls]
    raise ReleaseNotFound(tag)


class ConcatStream:
    """Read several HTTP responses back to back as one file object (the tar is split in parts)."""

    def __init__(self, session: requests.Session, urls: list[str]):
        self.session, self.urls, self.resp = session, list(urls), None
        self.bytes_read = 0

    def _next(self) -> bool:
        if self.resp is not None:
            self.resp.close()
        if not self.urls:
            self.resp = None
            return False
        self.resp = self.session.get(self.urls.pop(0), stream=True, timeout=120)
        self.resp.raise_for_status()
        self.resp.raw.decode_content = True
        return True

    def read(self, n: int = -1) -> bytes:
        if self.resp is None and not self._next():
            return b""
        while True:
            chunk = self.resp.raw.read(n if n and n > 0 else 1 << 20)
            if chunk:
                self.bytes_read += len(chunk)
                return chunk
            if not self._next():
                return b""


def iter_traces(fileobj: IO[bytes]) -> Iterator[dict]:
    tf = tarfile.open(fileobj=fileobj, mode="r|")
    for m in tf:
        tf.members.clear()  # stream mode would otherwise keep ~70k TarInfo objects per day in memory
        if not (m.isfile() and "/traces/" in m.name and m.name.endswith(".json")):
            continue
        raw = tf.extractfile(m).read()
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        yield json.loads(raw)


def _int(v) -> int | None:
    return None if v is None else int(v)


def filter_trace(trace: dict, bbox: Bbox, airline_filter: AirlineFilter,
                 dropped: Counter) -> list[dict]:
    """Points inside bbox with an allowlisted callsign. Callsigns appear only on some points
    (details dict), so each point gets the most recent callsign; points before the first one
    get the first one. Non-airline points are only counted (operator prefix), never stored."""
    base, hex_ = trace["timestamp"], trace.get("icao", "")
    current, rows, first_cs = None, [], None
    for p in trace.get("trace", []):
        if isinstance(p[8], dict) and p[8].get("flight"):
            current = p[8]["flight"].strip() or current
            first_cs = first_cs or current
        lat, lon = p[1], p[2]
        if lat is None or lon is None or not (bbox.lamin <= lat <= bbox.lamax and bbox.lomin <= lon <= bbox.lomax):
            continue
        ground = p[3] == "ground"
        rows.append({
            "hex": hex_, "callsign": current, "t": base + p[0], "lat": lat, "lon": lon,
            "alt_baro_ft": None if ground else _int(p[3]), "on_ground": ground,
            "gs_kt": p[4], "track_deg": p[5], "flags": _int(p[6]), "vrate_fpm": _int(p[7]),
            "source": p[9] if len(p) > 9 else None, "alt_geom_ft": _int(p[10]) if len(p) > 10 else None,
        })
    kept = []
    for r in rows:
        r["callsign"] = r["callsign"] or first_cs
        keep, prefix = airline_filter.classify(r["callsign"])
        if keep:
            kept.append(r)
        elif prefix:
            dropped[prefix] += 1
    return kept


def import_day(day: date, data_dir: Path, bbox: Bbox, airline_filter: AirlineFilter,
               session: requests.Session, force: bool = False) -> dict | None:
    manifest = data_dir / "adsblol" / "manifest" / f"{day:%Y-%m-%d}.json"
    if manifest.exists() and not force:
        log.info("skip (already imported)", extra={"fields": {"day": str(day)}})
        return None
    free = shutil.disk_usage(data_dir).free
    if free < MIN_FREE_BYTES:  # ~14 MB/day; protect the collector's disk
        raise DiskFull(f"only {free / 1e9:.1f} GB free")
    started = time.time()
    urls = release_urls(session, day)
    out_dir = data_dir / "adsblol" / "traces" / f"date={day:%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ".part-0.parquet.tmp"
    stream = ConcatStream(session, urls)
    dropped, events = Counter(), Counter()
    n_files = n_bbox = n_aircraft = n_rows = 0
    buf: list[dict] = []
    day0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()
    with pq.ParquetWriter(tmp, TRACE_SCHEMA, compression="zstd") as writer:
        for trace in iter_traces(stream):
            n_files += 1
            rows = filter_trace(trace, bbox, airline_filter, dropped)
            if not rows:
                continue
            n_aircraft += 1
            pts = [(r["t"], r["lat"], r["lon"], r["alt_baro_ft"], r["on_ground"]) for r in rows]
            for kind, fn in (("landings", landings), ("takeoffs", takeoffs)):
                for t, code in fn(pts):
                    if day0 <= t < day0 + 86400:
                        events[f"{code}_{kind}"] += 1
            buf.extend(rows)
            if len(buf) >= CHUNK_ROWS:
                writer.write_table(pa.Table.from_pylist(buf, schema=TRACE_SCHEMA))
                n_rows += len(buf)
                buf.clear()
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=TRACE_SCHEMA))
            n_rows += len(buf)
    os.replace(tmp, out_dir / "part-0.parquet")
    stats = {
        "day": f"{day:%Y-%m-%d}", "release": f"v{day:%Y.%m.%d}-planes-{INSTANCE}",
        "trace_files": n_files, "aircraft_kept": n_aircraft, "rows": n_rows,
        "bytes_downloaded": stream.bytes_read,
        "parquet_bytes": (out_dir / "part-0.parquet").stat().st_size,
        "events": dict(sorted(events.items())),
        "dropped_prefix_points": dict(dropped.most_common(30)),
        "seconds": round(time.time() - started),
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    mtmp = manifest.with_suffix(".tmp")
    mtmp.write_text(json.dumps(stats, indent=1))
    os.replace(mtmp, manifest)
    log.info("imported", extra={"fields": {k: v for k, v in stats.items() if k != "dropped_prefix_points"}})
    return stats


def parse_days(args: argparse.Namespace) -> list[date]:
    if args.recent:
        today = datetime.now(timezone.utc).date()
        return [today - timedelta(days=i) for i in range(args.recent, 0, -1)]
    if args.range:
        a, b = (date.fromisoformat(x) for x in args.range)
        return [a + timedelta(days=i) for i in range((b - a).days + 1)]
    return [date.fromisoformat(d) for d in args.days]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("days", nargs="*", default=[], help="UTC days YYYY-MM-DD")
    ap.add_argument("--range", nargs=2, metavar=("FROM", "TO"), help="inclusive UTC day range")
    ap.add_argument("--recent", type=int, metavar="N", help="the last N completed UTC days")
    ap.add_argument("--force", action="store_true", help="re-import days that already have a manifest")
    ap.add_argument("--newest-first", action="store_true")
    args = ap.parse_args()
    if sum(map(bool, (args.days, args.range, args.recent))) != 1:
        ap.error("give exactly one of: days, --range, --recent")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    if dsn := os.environ.get("SENTRY_DSN"):
        sentry_sdk.init(dsn=dsn, environment=os.environ.get("SENTRY_ENVIRONMENT", "production"),
                        release="airspace-collector@0.1.0", in_app_include=["airspace"])

    lamin, lomin, lamax, lomax = (float(x) for x in os.environ.get("BBOX", DEFAULT_BBOX).split(","))
    bbox = Bbox(lamin, lomin, lamax, lomax)
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    session = requests.Session()
    session.headers["User-Agent"] = "dubai-airspace-congestion-importer/0.1"
    airline_filter = AirlineFilter()
    days = parse_days(args)
    if args.newest_first:
        days.reverse()
    failed = 0
    for day in days:
        try:
            import_day(day, data_dir, bbox, airline_filter, session, force=args.force)
        except DiskFull as e:
            log.error("stopping: disk nearly full", extra={"fields": {"day": str(day), "error": str(e)}})
            sys.exit(1)
        except ReleaseNotFound as e:
            # The newest day is often not published yet (~03:30 UTC next day): not an error.
            log.warning("release not found", extra={"fields": {"day": str(day), "tag": str(e)}})
        except Exception as e:  # keep going with the other days
            failed += 1
            log.error("import failed", exc_info=e, extra={"fields": {"day": str(day), "error": repr(e)[:300]}})
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
