import numpy as np
import pandas as pd

from airspace import features as F
from airspace.trajectory import find_loops, path_km


def test_path_km_geodesic():
    # 1 degree of latitude near 25N on WGS84 is ~110.7 km
    assert abs(path_km([25.0, 26.0], [55.0, 55.0]) - 110.7) < 0.3


def orbit(laps, step_s=5, lap_s=240, direction=1, start_t=0.0):
    n = int(laps * lap_s / step_s)
    t = start_t + np.arange(n + 1) * step_s
    return t, (direction * 360 * t / lap_s) % 360


def test_full_turns_are_loops():
    t, tr = orbit(2)
    assert len(find_loops(t, tr)) == 2
    t, tr = orbit(1.2, direction=-1)          # left-hand orbit counts too
    assert len(find_loops(t, tr)) == 1


def test_s_turns_and_straight_are_not_loops():
    t = np.arange(0, 1200, 5.0)
    s_turns = 300 + 80 * np.sin(2 * np.pi * t / 300)   # weaving +-80 deg, never a full turn one way
    assert find_loops(t, s_turns) == []
    assert find_loops(t, np.full_like(t, 120.0)) == []


def test_turn_not_accumulated_across_gaps():
    t, tr = orbit(1.1, step_s=90)   # 90-s gaps > TURN_GAP_S: turning cannot be measured
    assert find_loops(t, tr) == []


def test_loop_trimmed_to_the_turn():
    t1 = np.arange(0, 300, 5.0)
    straight = np.full_like(t1, 90.0)
    t2, circ = orbit(1, start_t=300)
    t, tr = np.concatenate([t1, t2]), np.concatenate([straight, (circ + 90) % 360])
    (a, b), = find_loops(t, tr)
    assert t[a] >= 290 and t[b] - t[a] <= 250


def test_holding_count_uses_only_completed_loops():
    arr = pd.DataFrame({"hold_done_t": [[100.0, 400.0], [950.0], []]})
    h = F.Holding(arr)
    assert h.n_holding([500.0])[0] == 1          # flight 0 only
    assert h.n_holding([950.0])[0] == 1          # loop completing exactly at T is not yet known
    assert h.n_holding([951.0])[0] == 2          # flight 0 (400 within 15 min) + flight 1
    assert h.n_holding([2000.0])[0] == 0


def test_open_360_is_not_a_loop_but_closed_orbit_is():
    from airspace.trajectory import GEOD
    # closed orbit: 4-min circle at ~220 kt (~4.5 km radius)
    t, tr = orbit(1.05)
    ang = np.radians(tr)
    lat = 25.6 + 0.04 * np.sin(ang)
    lon = 54.8 - 0.045 * np.cos(ang)
    assert len(find_loops(t, tr, lat, lon)) == 1
    # same turn sequence but the aircraft ends 30 km away (a wide pattern, not a loop)
    lon_open = lon + np.linspace(0, 0.3, len(t))
    assert find_loops(t, tr, lat, lon_open) == []
    assert GEOD.inv(lon_open[0], lat[0], lon_open[-1], lat[-1])[2] > 25000
