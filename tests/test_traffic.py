import json
from datetime import date

import pandas as pd

from airspace import traffic as T

NOW = 1_780_000_000 // 86400 * 86400 + 6 * 3600 + 1500      # 06:25 UTC
USUAL = [10.0] * 6 + [20.0] + [10.0] * 17


def test_low_is_judged_on_the_last_30_min_against_this_hour():
    old = [(NOW - 5000, 40)]                                 # outside the window: ignored
    low = T.check(old + [(NOW - 180, 4), (NOW, 6)], USUAL, NOW)
    assert low == {"seen": 5.0, "usual": 20.0, "ratio": 0.25, "low": True}
    assert not T.check([(NOW, 10)], USUAL, NOW)["low"]       # exactly half is not "far fewer"


def test_no_usual_value_means_no_note():
    assert T.check([(NOW, 3)], None, NOW) is None
    assert T.check([], USUAL, NOW) is None


def _day(tmp, day, landings=430):
    d0 = pd.Timestamp(day, tz="UTC").timestamp()
    rows = [("in", d0 + 179 + 180 * i, 25.4, 55.5, False) for i in range(20)]            # whole hour 0, in the ring
    rows += [("far", d0 + 179, 24.1, 54.3, False), ("gnd", d0 + 179, 25.25, 55.36, True)]  # not counted
    f = tmp / "adsblol" / "traces" / f"date={day}"
    f.mkdir(parents=True)
    pd.DataFrame(rows, columns=["hex", "t", "lat", "lon", "on_ground"]).to_parquet(f / "part-0.parquet")
    m = tmp / "derived" / "days" / "v2" / f"date={day}"
    m.mkdir(parents=True)
    (m / "meta.json").write_text(json.dumps({"arrivals": 440, "valid": 380}))
    man = tmp / "adsblol" / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    (man / f"{day}.json").write_text(json.dumps({"events": {"DXB_landings": landings}}))


def test_usual_counts_airborne_in_ring_on_good_days_only(tmp_path):
    for i in range(1, 8):
        _day(tmp_path, f"2026-10-0{i}")
    _day(tmp_path, "2026-10-08", landings=50)                # failed the daily check: not used
    r = T.refresh(tmp_path, date(2026, 10, 9))
    assert len(r["days"]) == 7 and r["usual_by_utc_hour"][:2] == [1.0, 0.0]
    assert T.load_usual(tmp_path) == r["usual_by_utc_hour"]


def test_too_few_good_days_gives_no_usual(tmp_path):
    _day(tmp_path, "2026-10-01")
    assert T.refresh(tmp_path, date(2026, 10, 2))["usual_by_utc_hour"] is None
