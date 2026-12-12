"""Live predictions: run the live engine (airspace.livetrack) on the recent live positions.

Called by the live poller after every poll. Positions (incl. the aircraft address) are kept in memory only.
Each new prediction is appended to LIVE_DIR/predictions-YYYY-MM-DD.jsonl (private, on the server only, never
served; deleted after KEEP_DAYS) so the daily check can compare it with the real landing time from the
next day's archive. Nothing here is published except the predicted minutes on anonymous dots.
"""

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from airspace import livetrack as LT

log = logging.getLogger("liveserve")
LIVE_DIR = Path(os.environ.get("LIVE_DIR", "data/live"))
KEEP_DAYS = 14
WINDOW_S = 3 * 3600


class LivePredictor:
    def __init__(self, bundle_dir: str | Path, log_dir: Path = LIVE_DIR):
        from airspace import bundle as B   # xgboost only needed when a live bundle exists
        self.b = B.load_live(bundle_dir)
        self.poll_s = int(self.b.meta["poll_s"])
        self.ref, self.typical = self.b.ref, self.b.typical_hourly
        self.log_dir = log_dir
        self.logged: set[tuple[str, float]] = set()

    def predict(self, points: pd.DataFrame, now: float) -> tuple[dict[str, float], dict]:
        """points: recent positions (<= now, POINT_COLS). Returns ({hex: predicted minutes} for aircraft in
        the ring that are likely DXB arrivals, summary)."""
        points = points[points.t > now - WINDOW_S]
        cross, land = LT.state(points, self.poll_s, now)
        cur = LT.in_ring_now(cross, now)
        summary = {"n_in_ring": 0, "now_pred": None, "now_n": 0, "run_id": self.b.meta["run_id"]}
        if cur.empty:
            return {}, summary
        p_dxb = self.b.dest.predict_proba(LT.dest_features(cur, self.b.meta["airline_rate"],
                                                           self.b.meta["airline_prior"])[LT.DEST_FEATURES])[:, 1]
        cur = cur[p_dxb >= self.b.meta["dest_threshold"]].assign(p_dxb=p_dxb[p_dxb >= self.b.meta["dest_threshold"]])
        if cur.empty:
            return {}, summary
        X = LT.features(cur, cross, land, self.ref, self.typical)
        pred = self.b.model.predict(X[self.b.meta["features"]])
        X = X.assign(pred=pred, p_dxb=cur.p_dxb.to_numpy())
        recent = X[X.entry_t >= now - 1800]
        summary.update(n_in_ring=int(len(X)), now_n=int(len(recent)),
                       now_pred=round(float(np.mean(recent.pred)), 2) if len(recent) else None)
        self._log(X, now)
        return dict(zip(X.hex, np.round(X.pred.astype(float), 1))), summary

    def _log(self, X: pd.DataFrame, now: float) -> None:
        new = [r for r in X.itertuples() if (r.hex, round(r.entry_t)) not in self.logged]
        if not new:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            day = time.strftime("%Y-%m-%d", time.gmtime(now))
            with open(self.log_dir / f"predictions-{day}.jsonl", "a") as f:
                for r in new:
                    f.write(json.dumps({"hex": r.hex, "entry_t": round(r.entry_t, 1), "detect_t": round(r.detect_t, 1),
                                        "pred": round(float(r.pred), 2), "p_dxb": round(float(r.p_dxb), 3),
                                        "persistence": None if r.recent_add_mean_60 != r.recent_add_mean_60
                                        else round(float(r.recent_add_mean_60), 2),
                                        "hour": int(r.hour), "run_id": self.b.meta["run_id"]}) + "\n")
                    self.logged.add((r.hex, round(r.entry_t)))
            for old in self.log_dir.glob("predictions-*.jsonl"):
                if old.stat().st_mtime < now - KEEP_DAYS * 86400:
                    old.unlink()
        except OSError as e:   # logging must never break the map
            log.warning("could not write live prediction log", extra={"fields": {"error": repr(e)[:200]}})
        if len(self.logged) > 5000:
            self.logged = {k for k in self.logged if k[1] > now - 6 * 3600}
