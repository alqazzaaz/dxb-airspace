import json

import numpy as np
import pandas as pd
import xgboost as xgb

from airspace import bundle as B


def test_live_bundle_loads_as_boosters_with_same_predictions(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = X.a * 2 + rng.normal(size=200)
    reg = xgb.XGBRegressor(n_estimators=20, objective="reg:absoluteerror").fit(X, y)
    clf = xgb.XGBClassifier(n_estimators=20).fit(X[["a", "b"]], (X.b > 0).astype(int))
    reg.save_model(tmp_path / "model.json")
    clf.save_model(tmp_path / "dest.json")
    (tmp_path / "meta.json").write_text(json.dumps({"features": ["a", "b", "c"], "dest_features": ["a", "b"]}))

    b = B.load_live(tmp_path)
    assert isinstance(b.model, xgb.Booster) and isinstance(b.dest, xgb.Booster)
    np.testing.assert_allclose(b.predict(X), reg.predict(X), rtol=1e-5)
    np.testing.assert_allclose(b.p_dxb(X), clf.predict_proba(X[["a", "b"]])[:, 1], rtol=1e-5)
