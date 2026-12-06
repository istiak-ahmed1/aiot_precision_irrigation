"""Machine-learning comparator: histogram gradient boosting with quantile heads."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .base import BaseModel, fill_prediction_frame


class MLHGBModel(BaseModel):
    name = "ml_hgb"

    def __init__(self, max_iter: int = 250, learning_rate: float = 0.05, max_leaf_nodes: int = 31,
                 l2_regularization: float = 1.0, random_state: int = 20261129):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def _reg_quantile(self, x, y, q):
        mask = y.notna() & x.notna().all(axis=1)
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=self.l2_regularization,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=self.random_state,
        )
        model.fit(x[mask], y[mask].astype(float))
        return model

    def _classifier(self, x, y):
        mask = y.notna() & x.notna().all(axis=1)
        if mask.sum() < 30 or y[mask].nunique() < 2:
            return None
        base = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=self.l2_regularization,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=self.random_state,
        )
        try:
            model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            model.fit(x[mask], y[mask].astype(int))
            return model
        except Exception:
            base.fit(x[mask], y[mask].astype(int))
            return base

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "MLHGBModel":
        self.feature_columns = list(feature_columns)
        x = train[self.feature_columns].astype(float)
        self.q = {}
        for target in ("target_theta_1d", "target_nutrient_1d"):
            self.q[target] = {
                q: self._reg_quantile(x, train[target], q) for q in (0.05, 0.50, 0.95)
            }
        self.theta30_model = self._classifier(x, train["event_theta30_2d"])
        self.stress_model = self._classifier(x, train["event_nutrient_stress_7d"])
        self.theta30_rate = float(train["event_theta30_2d"].mean())
        self.stress_rate = float(train["event_nutrient_stress_7d"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.feature_columns].astype(float)
        theta_q = {k: self.q["target_theta_1d"][k].predict(x) for k in (0.05, 0.50, 0.95)}
        nutrient_q = {k: self.q["target_nutrient_1d"][k].predict(x) for k in (0.05, 0.50, 0.95)}
        theta_mean = theta_q[0.50]
        nutrient_mean = nutrient_q[0.50]
        # A normal approximation is used only to expose a standard deviation for CRPS.
        theta_sd = np.maximum((theta_q[0.95] - theta_q[0.05]) / 3.2897, 1e-4)
        nutrient_sd = np.maximum((nutrient_q[0.95] - nutrient_q[0.05]) / 3.2897, 1e-4)
        prob_theta30 = (
            self.theta30_model.predict_proba(x)[:, 1] if self.theta30_model is not None
            else np.full(len(df), self.theta30_rate)
        )
        prob_stress = (
            self.stress_model.predict_proba(x)[:, 1] if self.stress_model is not None
            else np.full(len(df), self.stress_rate)
        )
        return fill_prediction_frame(
            len(df),
            theta_mean, theta_sd,
            {"q05": theta_q[0.05], "q50": theta_q[0.50], "q95": theta_q[0.95]},
            nutrient_mean, nutrient_sd,
            {"q05": nutrient_q[0.05], "q50": nutrient_q[0.50], "q95": nutrient_q[0.95]},
            prob_theta30, prob_stress,
        )
