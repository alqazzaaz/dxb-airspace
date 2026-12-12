"""Load the serving bundle written by airspace.train (model.json + meta.json)."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import xgboost as xgb


@dataclass
class Bundle:
    model: xgb.XGBRegressor
    meta: dict

    @property
    def ref(self) -> pd.Series:
        return pd.Series(self.meta["references_s"], dtype=float)

    @property
    def typical_hourly(self) -> pd.Series:
        return pd.Series({int(k): v for k, v in self.meta["typical_hourly"].items()}).sort_index()

    def hour_mean(self, hour: int) -> float:
        return float(self.meta["hour_mean_min"].get(str(hour), self.meta["train_mean_min"]))

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X[self.meta["features"]])


def load(path: str | Path = "data/models/latest") -> Bundle:
    path = Path(path)
    model = xgb.XGBRegressor()
    model.load_model(path / "model.json")
    return Bundle(model, json.loads((path / "meta.json").read_text()))


@dataclass
class ForecastBundle:
    """Written by airspace.forecast: one model per horizon + alert thresholds."""
    models: dict[int, xgb.XGBRegressor]
    meta: dict

    @property
    def thresholds(self) -> list[float]:
        t = self.meta["thresholds_min"]
        return [t["p50"], t["p75"], t["p90"]]

    def level(self, minutes: float | None) -> int | None:
        """0 Normal, 1 Elevated, 2 Heavy, 3 Severe (cuts at training P50/P75/P90)."""
        if minutes is None or minutes != minutes:
            return None
        return sum(minutes >= c for c in self.thresholds)

    def predict(self, X: pd.DataFrame) -> dict[int, "pd.Series"]:
        return {h: m.predict(X[self.meta["features"]]) for h, m in self.models.items()}


def load_forecast(path: str | Path = "data/models/forecast") -> ForecastBundle:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    models = {}
    for h in meta["horizons"]:
        m = xgb.XGBRegressor()
        m.load_model(path / f"model_h{h}.json")
        models[int(h)] = m
    return ForecastBundle(models, meta)


@dataclass
class LiveBundle:
    """Written by airspace.train_live: extra-time model on live-feed inputs + "is it a DXB arrival?" model."""
    model: xgb.XGBRegressor
    dest: xgb.XGBClassifier
    meta: dict

    @property
    def ref(self) -> pd.Series:
        return pd.Series(self.meta["references_s"], dtype=float)

    @property
    def typical_hourly(self) -> pd.Series:
        return pd.Series({int(k): v for k, v in self.meta["typical_hourly"].items()}).sort_index()

    def hour_mean(self, hour: int) -> float:
        return float(self.meta["hour_mean_min"].get(str(hour), self.meta["train_mean_min"]))


def load_live(path: str | Path = "data/models/live") -> LiveBundle:
    path = Path(path)
    model, dest = xgb.XGBRegressor(), xgb.XGBClassifier()
    model.load_model(path / "model.json")
    dest.load_model(path / "dest.json")
    return LiveBundle(model, dest, json.loads((path / "meta.json").read_text()))
