import numpy as np
import pandas as pd

from airspace import pipeline as P
from airspace.train import SELECT, feature_profile, psi


def scores(mae, hour, pers):
    return {"mae_model": mae, "mae_hour_mean": hour, "mae_persistence": pers}


def pf(mae, hour=5.0, pers=5.0, select=SELECT, test=None):
    return {"select_range": list(select), "selection": scores(mae, hour, pers),
            "test": scores(test if test is not None else mae, hour, pers)}


def fcm(mae, hour=4.0, pers=5.0, select=SELECT):
    return {"select_range": list(select), "horizons": {"30": {"selection": scores(mae, hour, pers),
                                                              "test": scores(mae, hour, pers)}}}


def test_gate_promotes_only_when_not_worse_on_selection():
    assert P.gate("per_flight", pf(3.0), pf(2.9))[0]
    assert P.gate("per_flight", pf(3.0), pf(3.0))[0]                   # equal is fine
    assert not P.gate("per_flight", pf(3.0), pf(3.01))[0]
    assert not P.gate("forecast", fcm(3.3), fcm(3.3 * 1.01))[0]      # strict: no tolerance any more


def test_gate_ignores_report_days():
    # a challenger that is better on selection but worse on the report days is still promoted:
    # the report period must never influence a decision
    assert P.gate("per_flight", pf(3.0, test=2.0), pf(2.9, test=4.0))[0]


def test_gate_is_independent_per_model():
    assert P.gate("per_flight", pf(2.9), pf(2.7))[0] and not P.gate("forecast", fcm(3.29), fcm(3.39))[0]


def test_gate_requires_beating_the_baseline_and_handles_missing_champion():
    assert not P.gate("per_flight", None, pf(5.5, hour=5.0, pers=6.0))[0]
    assert P.gate("per_flight", None, pf(2.9))[0]
    assert P.gate("per_flight", pf(2.0, select=("2025-01-01", "2025-01-10")), pf(2.9))[0]
    assert P.gate("per_flight", {"test": scores(2.0, 5, 5)}, pf(2.9))[0]   # old champion without selection scores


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
