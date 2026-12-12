import math

import numpy as np
import pandas as pd

from airspace import labels as L
from airspace import livetrack as LT

END = next(e for e in L.runway_ends() if e.name == "30L")
KT = 1.852 / 3600          # km per second at 1 kt


def straight_in(hex_, t0, start_km=100.0, gs=250.0, step=3.0, ground_s=120):
    """Aircraft flying down runway 30L's extended centre line and landing, then rolling on the ground."""
    back = math.radians(END.heading + 180)
    rows, t, s = [], t0, start_km
    while s > 0:
        lat = END.lat + s * math.cos(back) / 111.2
        lon = END.lon + s * math.sin(back) / (111.2 * math.cos(math.radians(END.lat)))
        rows.append((hex_, "UAE1", t, lat, lon, max(s / start_km * 20000, 50), False, gs, END.heading))
        t += step
        s -= gs * KT * step
    touchdown = t
    for _ in range(int(ground_s / step)):
        rows.append((hex_, "UAE1", t, END.lat, END.lon, np.nan, True, 60.0, END.heading))
        t += step
    return pd.DataFrame(rows, columns=LT.POINT_COLS), touchdown


def true_entry_t(df):
    d = L.dist_km(*L.airport_reference()["DXB"], df.lat.to_numpy(), df.lon.to_numpy())
    i = int(np.argmax(d <= L.ASMA_RADIUS_KM))
    return df.t.iloc[i]


def test_thin_keeps_one_point_per_poll():
    df, _ = straight_in("a", 1000.0)
    q = LT.thin(df, 180)
    assert q.groupby(q.t // 180).size().max() == 1
    assert len(q) < len(df) / 30


def test_coarse_entry_and_landing_close_to_truth():
    df, touchdown = straight_in("a", 1000.0)
    q = LT.thin(df, 180)
    cr, ld = LT.crossings(q, 180), LT.landings(q, 180)
    assert len(cr) == 1 and cr.valid_entry.iloc[0]
    assert abs(cr.entry_t.iloc[0] - true_entry_t(df)) < 30            # interpolated between polls
    assert len(ld) == 1 and ld.runway.iloc[0] == "30L"
    assert abs(ld.landing_est.iloc[0] - touchdown) < 90               # extrapolated touchdown
    assert ld.known_t.iloc[0] >= ld.landing_est.iloc[0]               # known only after it happened


def test_departure_is_not_a_crossing_or_landing():
    df, _ = straight_in("a", 1000.0)
    dep = df.iloc[::-1].copy()
    dep["t"] = 1000.0 + np.arange(len(dep)) * 3.0
    dep = dep[~dep.on_ground]
    q = LT.thin(dep, 180)
    assert LT.crossings(q, 180).empty and LT.landings(q, 180).empty


def test_features_only_use_the_past():
    a, t_a = straight_in("a", 0.0)
    b, _ = straight_in("b", t_a + 600)              # enters the ring after a has landed
    c, _ = straight_in("c", t_a + 600 + 3600 * 3)   # far in the future: must not change b's inputs
    ref = pd.Series({"ESE-30L": 600.0})

    def inputs(df):
        q = LT.thin(df, 180)
        cr, ld = LT.crossings(q, 180), LT.landings(q, 180)
        return LT.features(cr[cr.hex == "b"], cr, ld, ref, None).iloc[0]

    with_c, without_c = inputs(pd.concat([a, b, c])), inputs(pd.concat([a, b]))
    cols = ["n_in_ring", "n_entered_30", "n_landed_60", "recent_add_n_60", "landing_dir_12"]
    assert with_c[cols].equals(without_c[cols])
    assert without_c.n_landed_60 == 1 and without_c.landing_dir_12 == 0.0
