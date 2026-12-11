import numpy as np
import pandas as pd

from airspace import features as F
from airspace.forecast import FEATURES, State
from tests.test_features import synthetic_arrivals

TYPICAL = pd.Series(np.full(24, 40.0), index=range(24))


def setup(n=1000):
    arr = F.add_combo(synthetic_arrivals(n=n))
    return arr, F.reference_times(arr)


def test_forecast_features_do_not_depend_on_the_future():
    arr, ref = setup()
    T = np.linspace(arr.entry_t.min() + 3600, arr.landing_t.max() - 3600, 50)
    cut = float(np.median(T))
    later = arr.copy()
    fut = later.entry_t >= cut                          # change only flights entering at/after `cut`
    later.loc[fut, "transit_s"] *= 1.7
    later["landing_t"] = later.entry_t + later.transit_s
    later = pd.concat([later, later[fut].assign(entry_t=lambda d: d.entry_t + 60, landing_t=lambda d: d.landing_t + 60)])
    T_early = T[T <= cut]
    X1 = State(arr, ref).features(T_early, TYPICAL)
    X2 = State(later, ref).features(T_early, TYPICAL)
    pd.testing.assert_frame_equal(X1[FEATURES], X2[FEATURES])


def test_counts_and_target_match_brute_force():
    arr, ref = setup()
    st = State(arr, ref)
    T = np.array([arr.entry_t.quantile(q) + 7.0 for q in (0.2, 0.5, 0.8)])
    X = st.features(T, TYPICAL)
    y, n = st.target(T, 30)
    add = (arr.transit_s - arr.combo.map(ref)) / 60
    for i, t in enumerate(T):
        assert X.n_in_ring[i] == ((arr.entry_t < t) & (arr.landing_t > t)).sum()
        assert X.n_entered_30[i] == ((arr.entry_t >= t - 1800) & (arr.entry_t < t)).sum()
        landed = (arr.landing_t >= t - 3600) & (arr.landing_t < t)
        assert np.isclose(X.recent_add_mean_60[i], add[landed].mean())
        win = (arr.entry_t >= t + 1800) & (arr.entry_t < t + 3600)
        assert n[i] == win.sum() and np.isclose(y[i], add[win].mean())
