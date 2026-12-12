import json

from airspace.coverage import day_quality


def _write(tmp, day, landings, arrivals, valid):
    m = tmp / "derived" / "days" / "v2" / f"date={day}"
    m.mkdir(parents=True)
    (m / "meta.json").write_text(json.dumps({"arrivals": arrivals, "valid": valid}))
    man = tmp / "adsblol" / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    (man / f"{day}.json").write_text(json.dumps({"events": {"DXB_landings": landings}}))


def test_fewer_flights_with_complete_tracks_is_enough(tmp_path):
    _write(tmp_path, "2026-10-01", landings=430, arrivals=440, valid=380)
    q = day_quality(tmp_path, "2026-10-01")
    assert q["enough"] and q["complete_share"] == round(380 / 440, 3)


def test_holey_tracks_or_too_few_landings_is_not_enough(tmp_path):
    _write(tmp_path, "2024-12-15", landings=590, arrivals=590, valid=150)    # tracks full of holes
    _write(tmp_path, "2026-03-07", landings=38, arrivals=40, valid=36)       # receivers saw almost nothing
    assert not day_quality(tmp_path, "2024-12-15")["enough"]
    assert not day_quality(tmp_path, "2026-03-07")["enough"]
    assert day_quality(tmp_path, "2026-03-08") is None
