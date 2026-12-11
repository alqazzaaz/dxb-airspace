"""Build the airline ICAO-code allowlist from Wikidata (CC0).

Query: items that are (subclass of) airline (Q46970) with an ICAO airline designator (P230).
Keeps only 3-letter codes held by at least one airline without a dissolution date (P576),
minus the reviewed denylist (src/airspace/data/denylist.csv).

Usage:  python scripts/build_airline_list.py
Writes: src/airspace/data/airlines.csv  (icao,name)  -- reference data, safe to commit.
"""

import csv
import io
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "airspace" / "data"
ENDPOINT = "https://query.wikidata.org/sparql"
QUERY = """
SELECT ?item ?itemLabel ?icao ?dissolved WHERE {
  ?item wdt:P230 ?icao .
  ?item wdt:P31/wdt:P279* wd:Q46970 .
  OPTIONAL { ?item wdt:P576 ?dissolved }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""
CODE_RE = re.compile(r"^[A-Z]{3}$")


def load_denylist(path: Path) -> set[str]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    return {row["icao"].strip().upper() for row in csv.DictReader(lines)}


def main() -> int:
    resp = requests.get(
        ENDPOINT,
        params={"query": QUERY},
        headers={"Accept": "text/csv", "User-Agent": "airline-code-list-builder/0.1 (student project)"},
        timeout=120,
    )
    resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(resp.content.decode("utf-8"))))

    deny = load_denylist(DATA / "denylist.csv")
    active: dict[str, str] = {}
    for r in rows:
        code = r["icao"].strip().upper()
        if not CODE_RE.match(code) or r["dissolved"]:
            continue
        active.setdefault(code, r["itemLabel"])

    kept = {c: n for c, n in active.items() if c not in deny}
    out = DATA / "airlines.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["icao", "name"])
        for code in sorted(kept):
            w.writerow([code, kept[code]])

    print(f"wikidata rows: {len(rows)}, active 3-letter codes: {len(active)}, "
          f"denied: {len(active) - len(kept)}, written: {len(kept)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
