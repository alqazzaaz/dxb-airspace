"""Collector: polls OpenSky /states/all for the Dubai bbox and stores airline traffic as Parquet.

- Live poll every POLL_INTERVAL_S, aligned to wall-clock slots.
- Only allowlisted airline callsigns are stored; everything else is counted anonymously.
- Buffer is flushed every FLUSH_INTERVAL_S and on shutdown (SIGTERM/SIGINT).
- Gaps (failed polls, downtime after a restart) are backfilled with `time=` requests,
  which OpenSky allows up to 1 hour in the past for authenticated users.
"""

import json
import logging
import os
import signal
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
import sentry_sdk
from sentry_sdk.crons import capture_checkin
from sentry_sdk.crons.consts import MonitorStatus
from sentry_sdk.integrations.logging import LoggingIntegration

from airspace.airlines import AirlineFilter
from airspace.opensky import Bbox, OpenSkyClient, RateLimited, TokenManager
from airspace.storage import ParquetBuffer, utc_date

log = logging.getLogger("collector")

MAX_BACKFILL_AGE_S = 3300  # stay safely inside OpenSky's 1-hour limit
BACKFILL_PER_TICK = 2      # extra credits per tick spent on catching up
# lamin,lomin,lamax,lomax. Must contain the 40 NM (~74 km) ASMA ring around DXB and DWC plus
# margin: 2.2 x 2.2 = 4.84 sq deg, still <= 25 sq deg -> 1 credit/request. Also covers SHJ and AUH.
DEFAULT_BBOX = "24.0,54.2,26.2,56.4"


@dataclass
class Config:
    client_id: str
    client_secret: str
    bbox: Bbox
    data_dir: Path
    poll_interval_s: int = 30
    flush_interval_s: int = 600
    extended: bool = False
    sentry_dsn: str | None = None

    @classmethod
    def from_env(cls) -> "Config":
        try:
            client_id = os.environ["OPENSKY_CLIENT_ID"]
            client_secret = os.environ["OPENSKY_CLIENT_SECRET"]
        except KeyError as e:
            sys.exit(f"missing environment variable {e}")
        lamin, lomin, lamax, lomax = (float(x) for x in
                                      os.environ.get("BBOX", DEFAULT_BBOX).split(","))
        return cls(
            client_id=client_id,
            client_secret=client_secret,
            bbox=Bbox(lamin, lomin, lamax, lomax),
            data_dir=Path(os.environ.get("DATA_DIR", "data")),
            poll_interval_s=int(os.environ.get("POLL_INTERVAL_S", "30")),
            flush_interval_s=int(os.environ.get("FLUSH_INTERVAL_S", "600")),
            extended=os.environ.get("OPENSKY_EXTENDED", "0") == "1",
            sentry_dsn=os.environ.get("SENTRY_DSN") or None,
        )


MONITOR_SLUG = "airspace-collector"
# Single blips (timeouts) are backfilled automatically, so only alert on sustained failure:
# ERROR at the 3rd consecutive failure (~1.5 min without data), then every 60th (~30 min).
ERROR_AFTER_N_FAILURES = 3
ERROR_EVERY_N_FAILURES = 60
# adsb.lol publishes ~03:30 UTC; the import timer runs 06:00 and 16:00 UTC (+ up to 10 min) and
# takes ~5 min. If yesterday's manifest is still missing at 18:00 UTC, both runs failed.
IMPORT_DEADLINE_HOUR = 18


def init_sentry(cfg: Config) -> None:
    """Errors + logs (WARNING and up) + cron check-ins. No tracing: a polling loop has no
    requests worth tracing. Log records carry no aircraft identifiers (see poll())."""
    if not cfg.sentry_dsn:
        return
    sentry_sdk.init(
        dsn=cfg.sentry_dsn,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "production"),
        release="airspace-collector@0.1.0",
        in_app_include=["airspace"],  # installed as a package, so mark our frames as app code
        integrations=[LoggingIntegration(level=logging.WARNING, event_level=logging.ERROR)],
    )


def monitor_config(cfg: Config) -> dict:
    interval_min = max(1, cfg.flush_interval_s // 60)
    return {
        "schedule": {"type": "interval", "value": interval_min, "unit": "minute"},
        "checkin_margin": interval_min,   # missed if no check-in ~2 intervals after the last
        "max_runtime": interval_min,
        "failure_issue_threshold": 2,     # 2 bad check-ins in a row -> issue + alert
        "recovery_threshold": 1,
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {"ts": int(record.created), "level": record.levelname, "msg": record.getMessage()}
        entry.update(getattr(record, "fields", {}))
        return json.dumps(entry)


def missed_slots(last_ok: int, now: int, interval: int, max_age: int = MAX_BACKFILL_AGE_S) -> list[int]:
    """Slot times after last_ok that are still within the backfill window, oldest first."""
    first = last_ok + interval
    earliest = now - max_age
    return [t for t in range(first, now - interval + 1, interval) if t >= earliest]


class Collector:
    def __init__(self, cfg: Config, client: OpenSkyClient, airline_filter: AirlineFilter):
        self.cfg = cfg
        self.client = client
        self.filter = airline_filter
        self.buffer = ParquetBuffer(cfg.data_dir)
        self.checkpoint_path = cfg.data_dir / "checkpoint.json"
        self.backlog: deque[int] = deque()
        self.dropped_prefixes: Counter[tuple[str, str]] = Counter()
        self.max_poll_time = 0
        self.ok_polls_since_flush = 0
        self.consecutive_failures = 0
        self.import_alerted_for: str | None = None
        self.stop = threading.Event()

    # --- checkpoint: last poll_time that is safely on disk ---
    def load_checkpoint(self) -> int | None:
        try:
            return int(json.loads(self.checkpoint_path.read_text())["last_flushed_poll_time"])
        except (FileNotFoundError, KeyError, ValueError):
            return None

    def save_checkpoint(self, t: int) -> None:
        tmp = self.checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_flushed_poll_time": t}))
        os.replace(tmp, self.checkpoint_path)

    # --- one request ---
    def poll(self, at: int | None = None) -> None:
        resp = self.client.fetch_states(self.cfg.bbox, at=at, extended=self.cfg.extended)
        kept, dropped = [], 0
        date = utc_date(resp.time)
        for row in resp.states:
            keep, prefix = self.filter.classify(row["callsign"])
            if keep:
                row.update(poll_time=resp.time, is_backfill=at is not None)
                kept.append(row)
            else:
                dropped += 1
                if prefix:
                    self.dropped_prefixes[(date, prefix)] += 1
        self.buffer.add("states", kept)
        self.buffer.add("polls", [{
            "poll_time": resp.time, "requested_time": at, "is_backfill": at is not None,
            "status": resp.status, "latency_ms": resp.latency_ms,
            "credits_remaining": resp.credits_remaining,
            "n_states": resp.raw_count, "n_kept": len(kept), "n_dropped": dropped,
        }])
        self.max_poll_time = max(self.max_poll_time, resp.time)
        self.ok_polls_since_flush += 1
        log.info("poll", extra={"fields": {
            "poll_time": resp.time, "backfill": at is not None, "n_states": resp.raw_count,
            "n_kept": len(kept), "n_dropped": dropped, "credits": resp.credits_remaining,
            "latency_ms": resp.latency_ms}})

    def flush(self) -> None:
        if self.dropped_prefixes:
            self.buffer.add("dropped_prefixes", [
                {"date": d, "prefix": p, "count": c} for (d, p), c in self.dropped_prefixes.items()])
            self.dropped_prefixes.clear()
        files = self.buffer.flush(int(time.time()))
        if self.max_poll_time:
            self.save_checkpoint(self.max_poll_time)
        ok = self.ok_polls_since_flush > 0
        log.info("flush", extra={"fields": {"files": len(files), "checkpoint": self.max_poll_time,
                                            "ok_polls": self.ok_polls_since_flush}})
        self.ok_polls_since_flush = 0
        self.heartbeat(ok)
        self.check_import_freshness(time.time())

    def check_import_freshness(self, now: float) -> None:
        """The archive importer runs as a separate daily job and can die silently (e.g. OOM kill),
        and the free Sentry plan has only one cron monitor (used by this collector). So the
        collector watches it: after IMPORT_DEADLINE_HOUR UTC, yesterday's manifest must exist,
        else log ERROR (-> Sentry issue), at most once per day."""
        today = datetime.fromtimestamp(now, tz=timezone.utc)
        if today.hour < IMPORT_DEADLINE_HOUR:
            return
        yesterday = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        if self.import_alerted_for == yesterday:
            return
        if not (self.cfg.data_dir / "adsblol" / "manifest" / f"{yesterday}.json").exists():
            log.error("adsb.lol import missing", extra={"fields": {"day": yesterday}})
            self.import_alerted_for = yesterday

    def heartbeat(self, ok: bool) -> None:
        """Sentry Crons check-in via the SDK (docs read 2026-12-06). monitor_config is sent each
        time so the monitor's schedule lives in code. Sends ERROR if no poll succeeded since
        the last flush, so a collector that runs but can't fetch data still alerts."""
        if not self.cfg.sentry_dsn:
            return
        capture_checkin(
            monitor_slug=MONITOR_SLUG,
            status=MonitorStatus.OK if ok else MonitorStatus.ERROR,
            monitor_config=monitor_config(self.cfg),
        )

    def record_failure(self, error: Exception) -> None:
        """Log poll failures without flooding Sentry: ERROR (-> Sentry issue + email) at the
        ERROR_AFTER_N_FAILURES-th consecutive failure and every ERROR_EVERY_N_FAILURES-th after,
        WARNING otherwise."""
        self.consecutive_failures += 1
        n = self.consecutive_failures
        escalate = n == ERROR_AFTER_N_FAILURES or (n > ERROR_AFTER_N_FAILURES and n % ERROR_EVERY_N_FAILURES == 0)
        level = logging.ERROR if escalate else logging.WARNING
        log.log(level, "poll failed", exc_info=error if level == logging.ERROR else None,
                extra={"fields": {"error": repr(error)[:300], "consecutive_failures": n}})

    def run(self) -> None:
        interval = self.cfg.poll_interval_s
        now = int(time.time())
        last = self.load_checkpoint()
        if last:
            self.backlog.extend(missed_slots(last, now, interval))
            log.info("startup", extra={"fields": {"checkpoint": last, "backfill_slots": len(self.backlog)}})

        next_tick = (now // interval + 1) * interval
        last_flush = time.time()
        while not self.stop.is_set():
            if self.stop.wait(max(0.0, next_tick - time.time())):
                break
            try:
                self.poll()
                self.consecutive_failures = 0
                for _ in range(min(BACKFILL_PER_TICK, len(self.backlog))):
                    slot = self.backlog.popleft()
                    if slot >= time.time() - MAX_BACKFILL_AGE_S:
                        self.poll(at=slot)
            except RateLimited as e:
                log.warning("rate limited", extra={"fields": {"retry_after_s": e.retry_after_s}})
                self.backlog.clear()  # don't spend credits catching up when out of credits
                self.stop.wait(e.retry_after_s)
            except (requests.RequestException, ValueError, KeyError) as e:
                self.record_failure(e)
                self.backlog.append(next_tick)

            next_tick += interval
            now_f = time.time()
            if next_tick <= now_f:  # fell behind (long request / rate limit wait): skip ahead
                skipped = range(next_tick, int(now_f) + 1, interval)
                self.backlog.extend(t for t in skipped if t >= now_f - MAX_BACKFILL_AGE_S)
                next_tick = (int(now_f) // interval + 1) * interval
            if now_f - last_flush >= self.cfg.flush_interval_s:
                self.flush()
                last_flush = now_f

        self.flush()
        log.info("stopped")


def main() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])

    cfg = Config.from_env()
    init_sentry(cfg)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "dubai-airspace-congestion-collector/0.1"
    client = OpenSkyClient(session, TokenManager(session, cfg.client_id, cfg.client_secret))
    collector = Collector(cfg, client, AirlineFilter())

    def _stop(signum, _frame):
        log.info("signal", extra={"fields": {"signal": signum}})
        collector.stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("start", extra={"fields": {"interval_s": cfg.poll_interval_s, "extended": cfg.extended,
                                        "airline_codes": len(collector.filter.codes)}})
    collector.run()


if __name__ == "__main__":
    main()
