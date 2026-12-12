import numpy as np
import pandas as pd

from airspace import pipeline as P
from airspace.train import BENCH, feature_profile, psi


def pf(mae, hour=5.0, pers=5.0, bench=BENCH):
    return {"benchmark": list(bench), "test": {"mae_model": mae, "mae_hour_mean": hour, "mae_persistence": pers}}


def test_gate_per_flight_promotes_only_when_not_worse():
    assert P.gate("per_flight", pf(3.0), pf(2.9))[0]
    assert P.gate("per_flight", pf(3.0), pf(3.0))[0]                   # equal is fine
    assert not P.gate("per_flight", pf(3.0), pf(3.01))[0]


def fcm(mae, hour=4.0, pers=5.0, bench=BENCH):
    return {"benchmark": list(bench), "horizons": {"30": {"test": {"mae_model": mae, "mae_hour_mean": hour,
                                                                    "mae_persistence": pers}}}}


def test_gate_forecast_tolerance_and_independence():
    assert P.gate("forecast", fcm(3.3), fcm(3.3 * 1.01))[0]          # within tolerance
    assert not P.gate("forecast", fcm(3.3), fcm(3.3 * 1.05))[0]      # clearly worse
    # independent: a worse forecast says nothing about the per-flight decision
    assert P.gate("per_flight", pf(2.9), pf(2.7))[0] and not P.gate("forecast", fcm(3.29), fcm(3.39))[0]


def test_gate_requires_beating_the_baseline_and_handles_missing_champion():
    assert not P.gate("per_flight", None, pf(5.5, hour=5.0, pers=6.0))[0]
    assert P.gate("per_flight", None, pf(2.9))[0]
    assert P.gate("per_flight", pf(2.0, bench=("2025-01-01", "2025-01-10")), pf(2.9))[0]


def test_fingerprint_changes_with_data():
    a = P.fingerprint(["2025-11-01", "2025-11-02"])
    assert a == P.fingerprint(["2025-11-01", "2025-11-02"])
    assert a != P.fingerprint(["2025-11-01", "2025-11-02", "2025-11-03"])


def test_psi_zero_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(0, 1, 5000)})
    prof = feature_profile(X, ["x"])["x"]
    assert psi(prof, rng.normal(0, 1, 5000)) < 0.02
    assert psi(prof, rng.normal(1.5, 1, 5000)) > 0.25
