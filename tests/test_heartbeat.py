import logging
from pathlib import Path

import airspace.collector as collector_mod
from airspace.airlines import AirlineFilter
from airspace.collector import Collector, Config
from airspace.opensky import Bbox
from sentry_sdk.crons.consts import MonitorStatus


def make_collector(tmp_path: Path, dsn: str | None = "https://k@o1.ingest.sentry.io/1") -> Collector:
    cfg = Config(client_id="x", client_secret="y", bbox=Bbox(0, 0, 1, 1), data_dir=tmp_path,
                 sentry_dsn=dsn)
    return Collector(cfg, client=None, airline_filter=AirlineFilter(frozenset()))  # type: ignore[arg-type]


def capture_checkins(monkeypatch):
    calls = []
    monkeypatch.setattr(collector_mod, "capture_checkin", lambda **kw: calls.append(kw))
    return calls


def test_flush_sends_error_when_no_poll_succeeded(tmp_path, monkeypatch):
    calls = capture_checkins(monkeypatch)
    make_collector(tmp_path).flush()
    assert calls[0]["status"] == MonitorStatus.ERROR
    assert calls[0]["monitor_slug"] == "airspace-collector"
    assert calls[0]["monitor_config"]["schedule"] == {"type": "interval", "value": 10, "unit": "minute"}


def test_flush_sends_ok_after_successful_poll_and_resets(tmp_path, monkeypatch):
    calls = capture_checkins(monkeypatch)
    c = make_collector(tmp_path)
    c.ok_polls_since_flush = 3
    c.flush()
    c.flush()
    assert [kw["status"] for kw in calls] == [MonitorStatus.OK, MonitorStatus.ERROR]


def test_no_heartbeat_without_dsn(tmp_path, monkeypatch):
    calls = capture_checkins(monkeypatch)
    make_collector(tmp_path, dsn=None).flush()
    assert calls == []


def test_failures_escalate_to_error_sparingly(tmp_path, caplog):
    c = make_collector(tmp_path)
    with caplog.at_level(logging.WARNING, logger="collector"):
        for _ in range(120):
            c.record_failure(RuntimeError("boom"))
    errors = [r.fields["consecutive_failures"] for r in caplog.records if r.levelno == logging.ERROR]
    assert errors == [3, 60, 120]


def test_missing_import_alerts_once_after_deadline(tmp_path, caplog):
    from datetime import datetime, timezone
    c = make_collector(tmp_path)
    before = datetime(2026, 12, 10, 17, 0, tzinfo=timezone.utc).timestamp()
    after = datetime(2026, 12, 10, 18, 5, tzinfo=timezone.utc).timestamp()
    with caplog.at_level(logging.ERROR, logger="collector"):
        c.check_import_freshness(before)
        assert not caplog.records
        c.check_import_freshness(after)
        c.check_import_freshness(after + 600)
    assert [r.fields["day"] for r in caplog.records] == ["2026-12-09"]


def test_present_import_does_not_alert(tmp_path, caplog):
    from datetime import datetime, timezone
    (tmp_path / "adsblol" / "manifest").mkdir(parents=True)
    (tmp_path / "adsblol" / "manifest" / "2026-12-09.json").write_text("{}")
    c = make_collector(tmp_path)
    with caplog.at_level(logging.ERROR, logger="collector"):
        c.check_import_freshness(datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc).timestamp())
    assert not caplog.records


def test_single_blip_is_only_a_warning(tmp_path, caplog):
    c = make_collector(tmp_path)
    with caplog.at_level(logging.WARNING, logger="collector"):
        c.record_failure(RuntimeError("timeout"))
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
