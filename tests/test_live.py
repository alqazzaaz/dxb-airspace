from airspace.live import LivePoller


class FakeResp:
    status_code = 200
    headers: dict = {}

    def __init__(self, ac):
        self._ac = ac

    def raise_for_status(self):
        pass

    def json(self):
        return {"ac": self._ac}


class FakeSession:
    def __init__(self, ac):
        self.headers, self.ac = {}, ac

    def get(self, *a, **k):
        return FakeResp(self.ac)


class FakePredictor:
    poll_s = 180

    def predict(self, pts, now):
        self.seen = pts
        return {"abc123": 7.5}, {"n_in_ring": 1, "now_pred": 7.5, "now_n": 1, "run_id": "x"}


AC = [{"hex": "abc123", "flight": "UAE123 ", "lat": 25.5, "lon": 55.9, "alt_baro": 9000, "gs": 280, "track": 300,
       "seen_pos": 1.0},
      {"hex": "def456", "flight": "UAE77", "lat": 25.25, "lon": 55.36, "alt_baro": "ground", "gs": 10, "track": 120,
       "seen_pos": 1.0},
      {"hex": "zzz999", "flight": "", "lat": 25.4, "lon": 55.5, "alt_baro": 5000, "seen_pos": 1.0}]


def test_dots_are_anonymous_and_carry_predictions():
    p = LivePoller(session=FakeSession(AC))
    p.predictor = FakePredictor()
    p.poll_once()
    t, dots, summary, _ = p.snapshots[-1]
    assert len(dots) == 1                                   # airborne airline aircraft only
    aid, lat, lon, track, pred = dots[0]
    assert isinstance(aid, int) and pred == 7.5 and (lat, lon) == (25.5, 55.9)
    assert "abc123" not in str(dots) and summary["now_pred"] == 7.5
    assert summary["n_visible"] == 1
    assert set(p.predictor.seen.hex) == {"abc123", "def456"}   # ground points go to the engine, not the map


def test_without_model_dots_have_no_prediction():
    p = LivePoller(session=FakeSession(AC))
    p.poll_once()
    assert p.snapshots[-1][1][0][4] is None and p.snapshots[-1][2] is None
