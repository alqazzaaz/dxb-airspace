import numpy as np
import pandas as pd

from airspace import features as F


def synthetic_arrivals(n=200, seed=0):
    rng = np.random.default_rng(seed)
    t0 = 1_800_000_000.0
    entry = t0 + np.sort(rng.uniform(0, 86400, n))
    transit = rng.uniform(600, 1500, n)
    return pd.DataFrame({
        "hex": [f"h{i}" for i in range(n)], "callsign": "UAE1", "airport": "DXB",
        "runway": "30L", "landing_t": entry + transit, "landing_from_ground_flag": True,
        "entry_t": entry, "entry_lat": 25.0, "entry_lon": 56.0,
        "entry_bearing": rng.choice([115.0, 300.0], n), "transit_s": transit,
        "valid": True, "reason": "",
    })


def test_features_do_not_depend_on_the_future():
    arr = F.add_combo(synthetic_arrivals(n=1000))
    ref = F.reference_times(arr)
    assert not ref.empty
    X1 = F.build(arr, ref).set_index("idx")
    cut = arr.landing_t.median()
    later = arr.copy()
    later.loc[later.entry_t > cut, "transit_s"] *= 1.5      # change only flights entering after `cut`
    later["landing_t"] = later.entry_t + later.transit_s
    X2 = F.build(later, ref).set_index("idx")
    # rows must be matched by flight, and the index is the landing-time order: use hex
    X1["hex"] = arr.sort_values("landing_t").reset_index(drop=True).hex.reindex(X1.index).values
    X2["hex"] = later.sort_values("landing_t").reset_index(drop=True).hex.reindex(X2.index).values
    early = X1[X1.landing_t < cut - 1].set_index("hex")
    cols = [c for c in F.FEATURES if c != "coverage_ratio_3h"]
    pd.testing.assert_frame_equal(early[cols], X2.set_index("hex").loc[early.index, cols])


def test_reference_requires_20_flights_at_or_below_p05():
    # ~100 flights per combo -> ~5 at/below P05 -> no valid reference (EUROCONTROL p.14)
    assert F.reference_times(F.add_combo(synthetic_arrivals(n=200))).empty
    # ~500 per combo -> ~25 at/below P05 -> valid
    assert set(F.reference_times(F.add_combo(synthetic_arrivals(n=1000))).index) == {"ESE-30L", "WNW-30L"}
