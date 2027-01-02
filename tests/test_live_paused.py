from airspace import api


def test_live_pause_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LIVE_DIR", tmp_path)
    assert not api.live_paused()
    (tmp_path / "PAUSED").touch()
    assert api.live_paused()
    # no live data at all while paused
    assert api.api_live() == {"paused": True}
