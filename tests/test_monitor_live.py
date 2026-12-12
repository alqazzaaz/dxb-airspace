import json

import pandas as pd

from airspace.monitor import evaluate_live


def test_live_predictions_are_checked_against_archive_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_DIR", str(tmp_path / "live"))
    (tmp_path / "models" / "live").mkdir(parents=True)
    (tmp_path / "models" / "live" / "meta.json").write_text(json.dumps(
        {"references_s": {"ESE-30L": 600.0}, "train_mean_min": 3.0, "hour_mean_min": {"5": 6.0}}))
    (tmp_path / "live").mkdir()
    rows = [{"hex": "a", "entry_t": 1000.0, "pred": 5.0, "hour": 5, "persistence": None},
            {"hex": "b", "entry_t": 2000.0, "pred": 1.0, "hour": 5, "persistence": 2.0},
            {"hex": "c", "entry_t": 3000.0, "pred": 9.0, "hour": 5, "persistence": 2.0}]   # not a DXB arrival
    (tmp_path / "live" / "predictions-2026-12-13.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    arr = pd.DataFrame({"hex": ["a", "b"], "entry_t": [1100.0, 2050.0], "transit_s": [600 + 360, 600 + 120],
                        "combo": ["ESE-30L"] * 2, "valid": [True, True]})
    r = evaluate_live(tmp_path, "2026-12-13", arr)
    assert r["n_predictions"] == 3 and r["n_checked"] == 2
    assert r["mae_model"] == 1.0                   # |6-5| and |2-1|
    assert r["mae_hour_mean"] == 2.0               # |6-6| and |2-6|
