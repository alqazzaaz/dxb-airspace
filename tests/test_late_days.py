import json

from airspace.pipeline import late_days


def _report(base, day, quality):
    m = base / "monitoring"
    m.mkdir(parents=True, exist_ok=True)
    (m / f"{day}.json").write_text(json.dumps({"day": day, "quality": quality}))


def _data(base, day):
    d = base / "derived" / "days" / "v2" / f"date={day}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"arrivals": 400, "valid": 300}))
    man = base / "adsblol" / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    (man / f"{day}.json").write_text(json.dumps({"events": {"DXB_landings": 450}}))


def test_only_checks_that_ran_before_their_data_arrived_are_rerun(tmp_path):
    _report(tmp_path, "2026-12-13", None)
    _data(tmp_path, "2026-12-13")                          # data came later -> rerun
    _report(tmp_path, "2026-12-14", None)                  # still no data -> nothing to rerun yet
    _report(tmp_path, "2026-12-15", {"enough": True})      # checked normally -> leave alone
    _data(tmp_path, "2026-12-15")
    assert late_days(tmp_path, "2026-12-16") == ["2026-12-13"]
    assert late_days(tmp_path, "2026-12-20") == []         # older than 3 days: not looked at
