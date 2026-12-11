import pandas as pd
import pytest

from airspace.train import BENCH, split_days


def days(a, b):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b)]


def test_benchmark_is_test_and_never_trained_on():
    all_days = days("2025-11-01", "2026-01-10")
    tr, va, te = split_days(all_days)
    assert te == days(*BENCH)
    assert max(tr + va) < BENCH[0]          # nothing at or after the benchmark is used for training
    assert max(tr) < min(va)                 # validation = the last days before the benchmark
    assert not set(tr) & set(va)


def test_missing_benchmark_fails():
    with pytest.raises(SystemExit):
        split_days(days("2025-11-01", "2025-11-30"))
