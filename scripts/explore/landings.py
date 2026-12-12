"""Shared landing detector + adsb.lol archive scanner. Prints aggregates only (no identifiers).

Landing event: aircraft gets low (< 1000 ft or on ground) within 8 km of an airport reference point
after having been above 5000 ft since its last such event.

Usage (archive, on server):  (curl aa; curl ab) | python3 landings.py archive airlines.csv DAY_START_UTC
"""
import csv
import gzip
import json
import math
import re
import sys
import tarfile
from collections import Counter

AIRPORTS = {"DXB": (25.2528, 55.3644), "DWC": (24.8964, 55.1614), "SHJ": (25.3286, 55.5172)}
NEAR_KM, LOW_FT, HIGH_FT = 8.0, 1000, 5000
RING_KM = 40 * 1.852
CALLSIGN_RE = re.compile(r"^([A-Z]{3})[0-9][A-Z0-9]{0,4}$")
BOX = (24.0, 54.2, 26.2, 56.4)


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(a))


def landings(points):
    """points: iterable of (t, lat, lon, alt_ft or None, on_ground) sorted by t. Yields (t, airport)."""
    armed = False
    for t, lat, lon, alt, ground in points:
        if alt is not None and alt > HIGH_FT and not ground:
            armed = True
            continue
        if not armed:
            continue
        if ground or (alt is not None and alt < LOW_FT):
            for code, (la, lo) in AIRPORTS.items():
                if km(lat, lon, la, lo) < NEAR_KM:
                    yield t, code
                    armed = False
                    break


def takeoffs(points):
    """Low/ground near an airport, then above HIGH_FT. Yields (t_low, airport)."""
    last = None
    for t, lat, lon, alt, ground in points:
        if ground or (alt is not None and alt < LOW_FT):
            for code, (la, lo) in AIRPORTS.items():
                if km(lat, lon, la, lo) < NEAR_KM:
                    last = (t, code)
                    break
        elif alt is not None and alt > HIGH_FT and last:
            yield last
            last = None


def is_airline(cs, codes):
    m = CALLSIGN_RE.match((cs or "").strip())
    return bool(m and m.group(1) in codes)


def scan_archive(airlines_csv, day0):
    codes = {r["icao"] for r in csv.DictReader(open(airlines_csv, encoding="utf-8"))}
    tf = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
    n_files = n_region = 0
    out = open(sys.argv[4], "w") if len(sys.argv) > 4 else None
    dep = Counter()
    ev = Counter()            # (airport, airline?) -> landings in [day0, day0+86400)
    src = Counter()           # source types of points inside 40 NM of DXB
    gaps = []                 # median spacing of points within 40 NM DXB, per arrival trace
    ring_aircraft = 0
    for m in tf:
        if not (m.isfile() and "/traces/" in m.name):
            continue
        n_files += 1
        raw = tf.extractfile(m).read()
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        d = json.loads(raw)
        base = d["timestamp"]
        pts, cs, in_ring = [], None, False
        for p in d["trace"]:
            lat, lon = p[1], p[2]
            if lat is None or not (BOX[0] <= lat <= BOX[2] and BOX[1] <= lon <= BOX[3]):
                continue
            t = base + p[0]
            ground = p[3] == "ground"
            alt = None if ground or p[3] is None else p[3]
            if isinstance(p[8], dict) and p[8].get("flight"):
                cs = p[8]["flight"]
            if km(lat, lon, *AIRPORTS["DXB"]) < RING_KM:
                in_ring = True
                src[p[9]] += 1
            pts.append((t, lat, lon, alt, ground))
        if not pts:
            continue
        n_region += 1
        ring_aircraft += in_ring
        airline = is_airline(cs, codes)
        for t, code in takeoffs(pts):
            if day0 <= t < day0 + 86400:
                dep[(code, airline)] += 1
        for t, code in landings(pts):
            if day0 <= t < day0 + 86400:
                ev[(code, airline)] += 1
                if out and code == "DXB" and airline:
                    out.write(f"{d['icao']},{int(t)}\n")
                if code == "DXB":
                    ring = [q[0] for q in pts if km(q[1], q[2], *AIRPORTS["DXB"]) < RING_KM and t - 3600 < q[0] <= t]
                    if len(ring) > 2:
                        dt = sorted(b - a for a, b in zip(ring, ring[1:]))
                        gaps.append(dt[len(dt) // 2])
    print(f"trace files: {n_files}, with points in bbox: {n_region}, touching 40 NM of DXB: {ring_aircraft}")
    for code in AIRPORTS:
        print(f"{code} landings (UTC day): all {ev[(code, True)] + ev[(code, False)]}, airline callsign {ev[(code, True)]}")
    for code in AIRPORTS:
        print(f"{code} takeoffs (UTC day): all {dep[(code, True)] + dep[(code, False)]}, airline callsign {dep[(code, True)]}")
    print("source types of points within 40 NM DXB:", dict(src.most_common()))
    if gaps:
        gaps.sort()
        print(f"DXB arrivals: median point spacing in last hour inside ring: median {gaps[len(gaps)//2]:.1f} s, p90 {gaps[int(len(gaps)*.9)]:.1f} s")


if __name__ == "__main__":
    if sys.argv[1] == "archive":
        scan_archive(sys.argv[2], int(sys.argv[3]))
