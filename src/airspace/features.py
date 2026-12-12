"""Features at ASMA ring entry + train-only reference times. Input: the arrivals table from
labels.arrivals_from_points (one row per detected DXB arrival, valid or not).

Prediction moment T = entry_t of the target flight. Every feature uses only information known
at T (flights that entered/landed before T, their labels only if they had landed before T).
Reference times (P05 per sector x runway, EUROCONTROL p.12-14) are computed from the TRAINING
rows only and then applied to every split, so the label never leaks across the split.
"""

import numpy as np
import pandas as pd

from airspace.labels import sector_of

DUBAI_TZ = "Asia/Dubai"
TYPICAL_TRANSIT_S = 15 * 60       # for flights first seen inside the ring: approx. entry = landing - 15 min
MIN_FLIGHTS_AT_OR_BELOW_P05 = 20  # EUROCONTROL validity rule (p.14)

FEATURES = [
    "hour_sin", "hour_cos", "dow", "sector_wnw", "sector_nne", "sector_wsw", "landing_dir_12",
    "n_in_ring", "n_entered_15", "n_entered_30", "n_landed_15", "n_landed_30", "n_landed_60",
    "recent_add_mean_60", "recent_add_n_60", "recent_add_mean_30", "coverage_ratio_3h",
    "n_holding_15", "recent_hold_min_60",
]
HOLD_WINDOW_S = 15 * 60


def add_trajectory(arr: pd.DataFrame, traj_path) -> pd.DataFrame:
    """Join trajectory metrics (airspace.trajectory) by (hex, landing_t). Arrivals without them
    (invalid ones, or file missing) get no loops and unknown hold time."""
    from pathlib import Path
    a = arr.copy()
    if traj_path is not None and Path(traj_path).exists():
        tj = pd.read_parquet(traj_path, columns=["hex", "landing_t", "hold_n", "hold_s", "hold_done_t", "track_km"])
        a = a.merge(tj, on=["hex", "landing_t"], how="left")
    for c in ("hold_n", "hold_s", "track_km"):
        if c not in a:
            a[c] = np.nan
    if "hold_done_t" not in a:
        a["hold_done_t"] = None
    a["hold_done_t"] = [list(x) if isinstance(x, (list, np.ndarray)) else [] for x in a.hold_done_t]
    return a


class Holding:
    """Holding loops of all arrivals, for 'how many aircraft completed a loop in [T - w, T)' queries."""

    def __init__(self, arr: pd.DataFrame):
        done = [(t, i) for i, ts in enumerate(arr.hold_done_t) for t in ts] if "hold_done_t" in arr else []
        done.sort()
        self.t = np.array([d[0] for d in done], float)
        self.who = np.array([d[1] for d in done], int)

    def n_holding(self, T, w: float = HOLD_WINDOW_S) -> np.ndarray:
        T = np.atleast_1d(np.asarray(T, float))
        lo, hi = np.searchsorted(self.t, T - w), np.searchsorted(self.t, T)
        return np.array([len(np.unique(self.who[a:b])) for a, b in zip(lo, hi)], float)


def add_combo(arr: pd.DataFrame) -> pd.DataFrame:
    a = arr.copy()
    a["sector"] = [sector_of("DXB", b) for b in a.entry_bearing]
    a["combo"] = a.sector.astype(str) + "-" + a.runway
    return a


def reference_times(train: pd.DataFrame) -> pd.Series:
    """P05 transit per combo from valid training flights; combos failing the >= 20 rule dropped."""
    v = train[train.valid]
    p05 = v.groupby("combo").transit_s.quantile(0.05)
    n_le = v.assign(r=v.combo.map(p05)).query("transit_s <= r").groupby("combo").size()
    return p05[n_le.reindex(p05.index).fillna(0) >= MIN_FLIGHTS_AT_OR_BELOW_P05]


def build(arr: pd.DataFrame, ref: pd.Series, typical_hourly: pd.Series | None = None) -> pd.DataFrame:
    """One row per VALID arrival with a reference: features at its entry time + label `add_min`.
    typical_hourly: mean arrivals per Dubai hour in a full-coverage period (for coverage_ratio_3h)."""
    a = arr.sort_values("landing_t").reset_index(drop=True)
    entry_any = a.entry_t.fillna(a.landing_t - TYPICAL_TRANSIT_S).to_numpy()
    land = a.landing_t.to_numpy()
    add_known = np.where(a.valid & a.combo.isin(ref.index),
                         (a.transit_s - a.combo.map(ref)) / 60, np.nan)

    if "hold_done_t" not in a:
        a = add_trajectory(a, None)
    hold = Holding(a)
    hold_min = (a.hold_s / 60).to_numpy(float)   # known once the flight has landed

    target = a[a.valid & a.combo.isin(ref.index)]
    rows = []
    land_sorted = land  # a is sorted by landing_t
    entry_sorted = np.sort(entry_any)
    for i, f in target.iterrows():
        T = f.entry_t

        def landed(w):
            return np.searchsorted(land_sorted, T) - np.searchsorted(land_sorted, T - w)

        def entered(w):
            return np.searchsorted(entry_sorted, T) - np.searchsorted(entry_sorted, T - w)

        in_ring = int(((entry_any < T) & (land > T)).sum())
        lo60, hi = np.searchsorted(land_sorted, T - 3600), np.searchsorted(land_sorted, T)
        lo30 = np.searchsorted(land_sorted, T - 1800)
        rec60 = add_known[lo60:hi]
        rec30 = add_known[lo30:hi]
        rows.append({
            "idx": i, "entry_t": T, "landing_t": f.landing_t, "combo": f.combo,
            "hex": f.hex, "sector": f.sector,  # internal join keys only; never published
            "n_in_ring": in_ring, "n_entered_15": entered(900), "n_entered_30": entered(1800),
            "n_landed_15": landed(900), "n_landed_30": landed(1800), "n_landed_60": landed(3600),
            "n_landed_3h": landed(3 * 3600),
            "recent_add_mean_60": np.nanmean(rec60) if np.isfinite(rec60).any() else np.nan,
            "recent_add_n_60": int(np.isfinite(rec60).sum()),
            "recent_add_mean_30": np.nanmean(rec30) if np.isfinite(rec30).any() else np.nan,
            "n_holding_15": float(hold.n_holding(T)[0]),
            "recent_hold_min_60": np.nanmean(hold_min[lo60:hi]) if np.isfinite(hold_min[lo60:hi]).any() else np.nan,
            # runway direction in use = direction of the last landing before T (not this flight's own)
            "landing_dir_12": float(a.runway.iloc[hi - 1].startswith("12")) if hi > 0 else np.nan,
            "sector_wnw": float(f.sector == "WNW"), "sector_nne": float(f.sector == "NNE"),
            "sector_wsw": float(f.sector == "WSW"),  # ESE = all three 0
            "add_min": add_known[i],
        })
    X = pd.DataFrame(rows)
    local = pd.to_datetime(X.entry_t, unit="s", utc=True).dt.tz_convert(DUBAI_TZ)
    hour = local.dt.hour + local.dt.minute / 60
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    X["dow"] = local.dt.day_of_week
    X["hour"] = local.dt.hour
    if typical_hourly is not None:
        # sum of typical arrivals over the 3 previous hours
        exp = sum(typical_hourly.reindex([(h - k) % 24 for h in X.hour]).to_numpy() for k in (1, 2, 3))
        X["coverage_ratio_3h"] = X.n_landed_3h / exp
    else:
        X["coverage_ratio_3h"] = np.nan
    return X
