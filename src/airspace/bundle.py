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
