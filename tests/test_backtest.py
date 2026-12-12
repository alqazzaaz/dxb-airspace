import numpy as np
import pandas as pd

from airspace.backtest import boot_ci, score


def test_bootstrap_ci_contains_mean_and_resamples_days():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"day": np.repeat([f"d{i}" for i in range(20)], 50), "e": rng.exponential(3, 1000)})
    lo, hi = boot_ci(df, "e")
    assert lo < df.e.mean() < hi
    one_day = pd.DataFrame({"day": ["d0"] * 100, "e": rng.exponential(3, 100)})
    lo1, hi1 = boot_ci(one_day, "e")
    assert lo1 == hi1          # a single day cannot be resampled: no spread (days, not flights, are the unit)


def test_score_gain_vs_best_rule():
    df = pd.DataFrame({"day": ["a", "a", "b", "b"], "y": [10.0, 4, 6, 8],
                       "p_model": [9.0, 5, 6, 7], "p_persistence": [5.0, 5, 5, 5], "p_hour_mean": [8.0, 6, 6, 6]})
    r = score(df, "y", {k: f"p_{k}" for k in ("model", "persistence", "hour_mean")})
    assert r["best_rule"] == "hour_mean" and r["mae_model"] == 0.75 and r["gain_vs_best"] == 0.75
