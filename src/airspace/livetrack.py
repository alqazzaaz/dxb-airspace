"""Live engine: ring entries, landings and model inputs from the coarse live feed.

The live API gives one position per aircraft every POLL seconds (90 or 180 s), while the archive used for
the main model has one every ~3 s. And live, we only know what has happened so far: not which aircraft
will later land at DXB. So the live model gets its own inputs, computed here from what a live system
knows at that moment, and is trained on the archive thinned to the live poll rate (`thin`). Training and
serving run the same functions, so the inputs match.

- `landings`: DXB landings from coarse points. An aircraft low on a runway's final approach that next
  appears on the ground, or disappears, has landed. Touchdown time is extrapolated from the last airborne
  point (distance to the threshold / ground speed). `known_t` = when a live system can know it.
- `crossings`: every inbound crossing of the 40 NM ring below MAX_ENTRY_ALT_FT (all airline aircraft:
  DXB, DWC and SHJ arrivals look the same when they enter). Each is "in the ring" until it lands
  anywhere, leaves the ring or disappears.
- `features`: the main model's input names, computed at the time a crossing is detected. Holding inputs
  need dense tracks and are left empty (missing) live.
"""

import math

import numpy as np
import pandas as pd

from airspace import features as F
from airspace import labels as L

VERSION = 1                  # bump when the live engine changes (part of the retrain fingerprint)
FRESH_S = 15                 # a poll returns positions at most this old (adsb.lol seen_pos is ~1-2 s)
MAX_ENTRY_ALT_FT = 26000     # overflights cross the ring higher; arrivals are descending by then
LANDING_MAX_ALT_FT = 6000
LANDING_MAX_KM = 30          # last airborne point of a landing is within this distance of DXB
POINT_COLS = ["hex", "callsign", "t", "lat", "lon", "alt_baro_ft", "on_ground", "gs_kt", "track_deg"]

_ENDS = [e for e in L.runway_ends() if e.airport == "DXB"]
_REF = L.airport_reference()["DXB"]


def thin(points: pd.DataFrame, poll_s: int) -> pd.DataFrame:
    """What polling every poll_s seconds would return: per aircraft the newest point at each poll."""
    poll = (np.floor(points.t / poll_s) + 1) * poll_s
    fresh = (poll - points.t) <= FRESH_S
    q = points[fresh].assign(poll=poll[fresh])
    return q.sort_values("t").groupby(["hex", "poll"], sort=False).tail(1).drop(columns="poll")


def _runway_for(lat: float, lon: float, track: float):
    """Runway end the aircraft is lined up with (before its threshold, track within 30°, < 3 km off the
    centre line), as (end, distance to threshold in km); None if not on any final."""
    best = None
    for e in _ENDS:
        d = L.dist_km(e.lat, e.lon, lat, lon)
        rel = math.radians(float(L.bearing_deg(e.lat, e.lon, lat, lon)) - e.heading)
        along, cross = d * math.cos(rel), abs(d * math.sin(rel))
        if along < 0.5 and float(L._angle_diff(track, e.heading)) < 30 and cross < 3:
            if best is None or cross < best[1]:
                best = (e, cross, max(-along, 0.0))
    return None if best is None else (best[0], best[2])


def _arrays(g: pd.DataFrame):
    return (g.t.to_numpy(float), g.lat.to_numpy(float), g.lon.to_numpy(float), g.alt_baro_ft.to_numpy(float),
            g.on_ground.to_numpy(bool), g.gs_kt.to_numpy(float), g.track_deg.to_numpy(float))


def landings(points: pd.DataFrame, poll_s: int) -> pd.DataFrame:
    cols = ["hex", "runway", "landing_est", "known_t", "entry_t", "entry_bearing", "transit_s", "valid"]
    rows = []
    for hx, g in points.sort_values(["hex", "t"]).groupby("hex", sort=False):
        t, lat, lon, alt, gr, gs, trk = _arrays(g)
        d = L.dist_km(_REF[0], _REF[1], lat, lon)
        for i in range(len(t)):
            if gr[i] or d[i] > LANDING_MAX_KM or not alt[i] < LANDING_MAX_ALT_FT:
                continue
            nxt_ground = i + 1 < len(t) and gr[i + 1] and d[i + 1] < 6 and t[i + 1] - t[i] <= poll_s + 60
            vanished = i + 1 == len(t) or t[i + 1] - t[i] > 2 * poll_s + 30
            if not (nxt_ground or vanished):
                continue
            rw = _runway_for(lat[i], lon[i], trk[i])
            if rw is None:
                continue
            end, to_thr = rw
            v = min(max(gs[i] if np.isfinite(gs[i]) else 140.0, 100.0), 250.0) * 1.852 / 3600
            est = t[i] + to_thr / v
            if nxt_ground:
                est, known = min(est, t[i + 1]), t[i + 1]
            else:
                known = t[i] + 2 * poll_s + 30
            lo = np.searchsorted(t, est - L.LOOKBACK_S)
            pg = np.flatnonzero(gr[lo:i] & (t[lo:i] < est - 600))
            if pg.size:
                lo = lo + pg[-1] + 1
            inside = d[lo:i + 1] <= L.ASMA_RADIUS_KM
            row = dict(hex=hx, runway=end.name, landing_est=float(est), known_t=float(known),
                       entry_t=np.nan, entry_bearing=np.nan, transit_s=np.nan, valid=False)
            if inside.any() and int(np.argmax(inside)) > 0:
                fi = lo + int(np.argmax(inside))
                oi = fi - 1
                gap = t[fi] - t[oi]
                f = (d[oi] - L.ASMA_RADIUS_KM) / max(d[oi] - d[fi], 1e-9)
                et = float(t[oi] + f * gap)
                elat, elon = lat[oi] + f * (lat[fi] - lat[oi]), lon[oi] + f * (lon[fi] - lon[oi])
                max_in = float(np.max(np.diff(t[fi:i + 1]), initial=0))
                row.update(entry_t=et, entry_bearing=float(L.bearing_deg(_REF[0], _REF[1], elat, elon)),
                           transit_s=float(est - et),
                           valid=bool(gap <= poll_s + 30 and max_in <= 2 * poll_s + 30
                                      and est - et < L.MAX_TRANSIT_S))
            rows.append(row)
    out = pd.DataFrame(rows, columns=cols)
    out["combo"] = [f"{L.sector_of('DXB', b)}-{r}" for b, r in zip(out.entry_bearing, out.runway)]
    return out.sort_values("landing_est").reset_index(drop=True)


def crossings(points: pd.DataFrame, poll_s: int) -> pd.DataFrame:
    cols = ["hex", "entry_t", "detect_t", "end_t", "entry_bearing", "valid_entry", "alt_ft", "gs_kt", "airline"]
    rows = []
    lost = 2 * poll_s + 30
    for hx, g in points.sort_values(["hex", "t"]).groupby("hex", sort=False):
        t, lat, lon, alt, gr, gs, _ = _arrays(g)
        cs = g.callsign.to_numpy() if "callsign" in g else np.full(len(g), None)
        d = L.dist_km(_REF[0], _REF[1], lat, lon)
        for i in range(1, len(t)):
            if not (d[i] <= L.ASMA_RADIUS_KM < d[i - 1]) or gr[i] or gr[i - 1] or not alt[i] < MAX_ENTRY_ALT_FT:
                continue
            gap = t[i] - t[i - 1]
            f = (d[i - 1] - L.ASMA_RADIUS_KM) / max(d[i - 1] - d[i], 1e-9)
            elat, elon = lat[i - 1] + f * (lat[i] - lat[i - 1]), lon[i - 1] + f * (lon[i] - lon[i - 1])
            end = t[-1] + lost
            for j in range(i + 1, len(t)):
                if t[j] - t[j - 1] > lost:
                    end = t[j - 1] + lost
                    break
                if gr[j] or d[j] > L.ASMA_RADIUS_KM:
                    end = t[j]
                    break
            rows.append(dict(hex=hx, entry_t=float(t[i - 1] + f * gap), detect_t=float(t[i]), end_t=float(end),
                             entry_bearing=float(L.bearing_deg(_REF[0], _REF[1], elat, elon)),
                             valid_entry=bool(gap <= poll_s + 30), alt_ft=float(alt[i]), gs_kt=float(gs[i]),
                             airline=str(cs[i] or "")[:3]))
    return pd.DataFrame(rows, columns=cols).sort_values("detect_t").reset_index(drop=True)


def features(targets: pd.DataFrame, cross: pd.DataFrame, land: pd.DataFrame, ref: pd.Series,
             typical_hourly: pd.Series | None) -> pd.DataFrame:
    """Model inputs for each target crossing, using only what is known at its detect_t."""
    cr_det, cr_end, cr_entry = (cross[c].to_numpy(float) for c in ("detect_t", "end_t", "entry_t"))
    ld = land.sort_values("landing_est")
    l_est, l_known = ld.landing_est.to_numpy(float), ld.known_t.to_numpy(float)
    l_add = np.where(ld.valid & ld.combo.isin(ref.index), (ld.transit_s - ld.combo.map(ref)) / 60, np.nan)
    l_dir12 = ld.runway.str.startswith("12").to_numpy(float)
    rows = []
    for tg in targets.itertuples():
        T = tg.detect_t
        known = l_known <= T

        def landed(w):
            return int((known & (l_est >= T - w) & (l_est < T)).sum())

        def recent(w):
            v = l_add[known & (l_est >= T - w) & (l_est < T)]
            v = v[np.isfinite(v)]
            return (float(v.mean()) if v.size else np.nan), int(v.size)

        others = ~((cr_entry == tg.entry_t) & (cross.hex.to_numpy() == tg.hex))
        m60, n60 = recent(3600)
        m30, _ = recent(1800)
        last = np.flatnonzero(known & (l_est < T))
        sector = L.sector_of("DXB", tg.entry_bearing)
        rows.append({
            "hex": tg.hex, "entry_t": tg.entry_t, "detect_t": T,
            "n_in_ring": int(((cr_det <= T) & (cr_end > T) & others).sum()),
            "n_entered_15": int(((cr_entry >= T - 900) & (cr_entry < T) & (cr_det <= T) & others).sum()),
            "n_entered_30": int(((cr_entry >= T - 1800) & (cr_entry < T) & (cr_det <= T) & others).sum()),
            "n_landed_15": landed(900), "n_landed_30": landed(1800), "n_landed_60": landed(3600),
            "n_landed_3h": landed(3 * 3600),
            "recent_add_mean_60": m60, "recent_add_n_60": n60, "recent_add_mean_30": m30,
            "n_holding_15": np.nan, "recent_hold_min_60": np.nan,
            "landing_dir_12": float(l_dir12[last[-1]]) if last.size else np.nan,
            "sector_wnw": float(sector == "WNW"), "sector_nne": float(sector == "NNE"),
            "sector_wsw": float(sector == "WSW"),
        })
    X = pd.DataFrame(rows, columns=["hex", "entry_t", "detect_t"] + [c for c in F.FEATURES if c not in (
        "hour_sin", "hour_cos", "dow", "coverage_ratio_3h")] + ["n_landed_3h"])
    local = pd.to_datetime(X.entry_t, unit="s", utc=True).dt.tz_convert(F.DUBAI_TZ)
    hour = local.dt.hour + local.dt.minute / 60
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    X["dow"], X["hour"] = local.dt.day_of_week, local.dt.hour
    if typical_hourly is not None and len(X):
        exp = sum(typical_hourly.reindex([(h - k) % 24 for h in X.hour]).to_numpy() for k in (1, 2, 3))
        X["coverage_ratio_3h"] = X.n_landed_3h / exp
    else:
        X["coverage_ratio_3h"] = np.nan
    return X


DEST_FEATURES = ["bear_sin", "bear_cos", "alt_ft", "gs_kt", "airline_dxb_rate", "hour_sin", "hour_cos"]


def dest_features(cr: pd.DataFrame, airline_rate: dict, prior: float) -> pd.DataFrame:
    """Inputs for "will this crossing land at DXB?": entry direction, altitude, speed, and how often this
    airline's crossings went to DXB in training (the airline code is only used internally, never shown)."""
    b = np.radians(cr.entry_bearing.to_numpy(float))
    local = pd.to_datetime(cr.entry_t, unit="s", utc=True).dt.tz_convert(F.DUBAI_TZ)
    hour = (local.dt.hour + local.dt.minute / 60).to_numpy()
    return pd.DataFrame({"bear_sin": np.sin(b), "bear_cos": np.cos(b), "alt_ft": cr.alt_ft.to_numpy(float),
                         "gs_kt": cr.gs_kt.to_numpy(float),
                         "airline_dxb_rate": [airline_rate.get(a, prior) for a in cr.airline],
                         "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24)},
                        index=cr.index)


def state(points: pd.DataFrame, poll_s: int, now: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(crossings, landings) as a live system knows them at `now` (points must be <= now)."""
    land = landings(points, poll_s)
    return crossings(points, poll_s), land[land.known_t <= now]


def in_ring_now(cross: pd.DataFrame, now: float) -> pd.DataFrame:
    """Crossings that are in the ring at `now` with a usable entry time: the aircraft to predict for."""
    return cross[(cross.detect_t <= now) & (cross.end_t > now) & cross.valid_entry]
