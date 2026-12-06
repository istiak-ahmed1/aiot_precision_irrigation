"""Simple equal-weight ensemble used as a robustness comparator."""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

from .base import BaseModel, PREDICTION_COLUMNS


class EnsembleModel(BaseModel):
    name = "ensemble"

    def __init__(self, factories: Dict[str, Callable[[], BaseModel]]):
        self.factories = factories
        self.models: Dict[str, BaseModel] = {}

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "EnsembleModel":
        self.feature_columns = list(feature_columns)
        self.models = {}
        for name, factory in self.factories.items():
            try:
                model = factory()
                model.fit(train, self.feature_columns)
                self.models[name] = model
            except Exception as exc:
                print(f"  ensemble member {name} failed: {exc}")
        if not self.models:
            raise RuntimeError("No ensemble member could be fitted")
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        preds = [m.predict(df) for m in self.models.values()]
        out = pd.DataFrame(index=np.arange(len(df)))
        for col in ("pred_theta_1d", "pred_nutrient_1d"):
            vals = np.column_stack([p[col].to_numpy() for p in preds])
            out[col] = vals.mean(axis=1)
        for col in ("sd_theta_1d", "sd_nutrient_1d"):
            var_col = col.replace("sd_", "pred_")
            means = np.column_stack([p[var_col].to_numpy() for p in preds])
            variances = np.column_stack([p[col].to_numpy() ** 2 for p in preds])
            out[col] = np.sqrt(variances.mean(axis=1) + means.var(axis=1))
        for col in ("q05_theta_1d", "q50_theta_1d", "q95_theta_1d",
                    "q05_nutrient_1d", "q50_nutrient_1d", "q95_nutrient_1d",
                    "prob_theta30_2d", "prob_nutrient_stress_7d"):
            out[col] = np.column_stack([p[col].to_numpy() for p in preds]).mean(axis=1)
        return out[PREDICTION_COLUMNS]
