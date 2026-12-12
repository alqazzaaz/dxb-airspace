import pandas as pd
import pytest

from airspace.train import BENCH, SELECT, min_coverage_for_model, split_days


def days(a, b):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b)]


def test_split_train_selection_report():
    tr, se, te = split_days(days("2025-03-01", "2026-01-10"))
    assert te == days(*BENCH)                 # report = the fixed report days
    assert se == days(*SELECT)                # selection = the fixed selection days
    assert max(tr) < min(se) and max(se) < min(te)   # strictly chronological, no overlap
    assert all(d < BENCH[0] for d in tr + se)       # nothing at or after the report period is trained on


def test_missing_report_or_selection_fails():
    with pytest.raises(SystemExit):
        split_days(days("2025-11-01", "2025-11-30"))
    with pytest.raises(SystemExit):
        split_days(days("2025-12-01", "2026-01-10"))   # < 3 training days before the selection period


def test_min_coverage_for_model():
    d = {1.0: dict(mae_model=3, mae_persistence=5, mae_hour_mean=5),
         0.75: dict(mae_model=4, mae_persistence=5, mae_hour_mean=5),
         0.5: dict(mae_model=5.3, mae_persistence=5, mae_hour_mean=5.2),
         0.25: dict(mae_model=4, mae_persistence=5, mae_hour_mean=5)}
    assert min_coverage_for_model(d) == 0.75      # stops at the first level where the model loses
