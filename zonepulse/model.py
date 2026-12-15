"""LightGBM demand model: one direct model per forecast horizon."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features


def _params(cfg_model: dict) -> dict:
    p = {
        "n_estimators": cfg_model["n_estimators"],
        "learning_rate": cfg_model["learning_rate"],
        "num_leaves": cfg_model["num_leaves"],
        "min_child_samples": cfg_model["min_child_samples"],
        "subsample": cfg_model["subsample"],
        "subsample_freq": cfg_model["subsample_freq"],
        "colsample_bytree": cfg_model["colsample_bytree"],
        "max_bin": cfg_model["max_bin"],
        "n_jobs": cfg_model["n_jobs"],
        "random_state": cfg_model["seed"],
        "verbose": -1,
    }
    p["objective"] = "regression" if cfg_model["objective"] == "l2_log" else cfg_model["objective"]
    return p


class DemandModel:
    """Thin wrapper that hides the target transform of the `l2_log` objective."""

    def __init__(self, cfg_model: dict):
        self.cfg = dict(cfg_model)
        self.log_target = self.cfg["objective"] == "l2_log"
        self.booster = lgb.LGBMRegressor(**_params(self.cfg))

    def fit(self, df: pd.DataFrame) -> "DemandModel":
        y = df["target"].to_numpy()
        self.booster.fit(features.as_model_input(df), np.log1p(y) if self.log_target else y,
                         categorical_feature=features.CATEGORICAL)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p = self.booster.predict(features.as_model_input(df))
        p = np.expm1(p) if self.log_target else p
        return np.clip(p, 0, None)

    def importance(self) -> pd.Series:
        imp = pd.Series(self.booster.booster_.feature_importance("gain"), index=features.FEATURES)
        return (imp / imp.sum()).sort_values(ascending=False)
