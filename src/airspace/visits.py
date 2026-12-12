"""Privacy-friendly visit counter (aggregates only, private: no public endpoint to read it).

What is stored, per UTC day, in STATS_DIR/visits.json:
  views, unique visitors, views per mode (replay/live), referrer HOST (e.g. linkedin.com), browser
  language (e.g. de). Nothing else.
What is NOT stored: IP addresses, user agents, cookies, full URLs, anything per person.
Unique visitors: sha256(daily random salt + IP + user agent), kept in memory only for the current
day. The salt is random, never written to disk and replaced every UTC day (and on restart), so a hash
cannot be linked back to an IP or across days. Same idea as Plausible/Fathom style counting.

Read it (owner only, on the server):  docker compose exec api python -m airspace.visits
"""

import hashlib
import json
import os
import re
import secrets
import threading
from datetime import UTC, datetime
from pathlib import Path

STATS_DIR = Path(os.environ.get("STATS_DIR", "stats"))
MODES = {"replay", "live"}
HOST_RE = re.compile(r"^[a-z0-9.-]{1,80}$")
LANG_RE = re.compile(r"^[a-z]{2,3}$")
MAX_KEYS = 200            # cap distinct referrers/languages per day (junk input cannot grow the file)
MAX_VIEWS_PER_VISITOR = 50


class Counter:
    def __init__(self, path: Path | None = None):
        self.path = path or STATS_DIR / "visits.json"
        self.lock = threading.Lock()
        self.day = None
        self.salt = b""
        self.seen: dict[str, int] = {}
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _rotate(self, day: str) -> None:
        if day != self.day:
            self.day, self.salt, self.seen = day, secrets.token_bytes(32), {}

    def hit(self, ip: str, user_agent: str, mode: str, ref_host: str = "", lang: str = "",
            view: bool = True) -> None:
        """view=True: a page load. view=False: the visitor switched to another mode (counted per mode only)."""
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        with self.lock:
            self._rotate(day)
            h = hashlib.sha256(self.salt + f"{ip}|{user_agent}".encode()).hexdigest()[:16]
            n = self.seen.get(h, 0)
            if n >= MAX_VIEWS_PER_VISITOR:      # one client hammering the endpoint does not inflate counts
                return
            self.seen[h] = n + 1
            d = self.data.setdefault(day, {"views": 0, "visitors": 0, "modes": {}, "referrers": {}, "langs": {}})
            if mode in MODES:
                d["modes"][mode] = d["modes"].get(mode, 0) + 1
            if not view:
                self._save()
                return
            d["views"] += 1
            d["visitors"] += n == 0
            for key, val, rx in (("referrers", ref_host.lower().removeprefix("www."), HOST_RE),
                                 ("langs", lang.lower()[:3].split("-")[0], LANG_RE)):
                if val and rx.match(val) and (val in d[key] or len(d[key]) < MAX_KEYS):
                    d[key][val] = d[key].get(val, 0) + 1
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def report(path: Path | None = None) -> str:
    path = path or STATS_DIR / "visits.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    lines = [f"{'day':10s}  views  visitors  replay  live  top referrers"]
    for day in sorted(data)[-30:]:
        d = data[day]
        refs = ", ".join(f"{k} {v}" for k, v in sorted(d["referrers"].items(), key=lambda x: -x[1])[:4])
        lines.append(f"{day}  {d['views']:5d}  {d['visitors']:8d}  {d['modes'].get('replay', 0):6d}  "
                     f"{d['modes'].get('live', 0):4d}  {refs}")
    tot_v = sum(d["views"] for d in data.values())
    tot_u = sum(d["visitors"] for d in data.values())
    lines.append(f"total: {tot_v} views, {tot_u} daily unique visitors (summed over days)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
