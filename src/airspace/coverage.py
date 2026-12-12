"""How much of yesterday's traffic the public receivers saw, measured without depending on the traffic level.

Counting landings alone mixes two things: receiver coverage and how many flights actually flew (2026 has
clearly fewer DXB landings than 2025, while its tracks are as complete as in 2025). So "enough data" means:
- at least MIN_LANDINGS DXB landings (rules out days where the receivers saw almost nothing), and
- at least MIN_COMPLETE of the DXB arrivals tracked without holes from the 40 NM ring to touchdown
  (the same 60 % rule that decides which days are used for training).
Reads only the small per-day meta.json written by airspace.arrivals, so the API image needs no ML deps.
"""

import json
from pathlib import Path

MIN_LANDINGS = 300
MIN_COMPLETE = 0.6          # = train.MIN_VALID_SHARE


def day_quality(data_dir: Path, day: str) -> dict | None:
    """{"day", "landings", "arrivals", "complete_share", "enough"} for one UTC day, or None if not built yet."""
    metas = sorted((data_dir / "derived" / "days").glob(f"v*/date={day}/meta.json"))
    man = data_dir / "adsblol" / "manifest" / f"{day}.json"
    if not metas or not man.exists():
        return None
    m = json.loads(metas[-1].read_text())
    landings = int(json.loads(man.read_text())["events"].get("DXB_landings", 0))
    share = m["valid"] / m["arrivals"] if m.get("arrivals") else 0.0
    return {"day": day, "landings": landings, "arrivals": m.get("arrivals", 0),
            "complete_share": round(share, 3), "enough": landings >= MIN_LANDINGS and share >= MIN_COMPLETE}
