"""Traditional statistical baselines: persistence and linear ARX/logit models."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import (
    BaseModel,
    fill_prediction_frame,
    normal_event_probability,
    normal_quantiles,
    residual_quantiles,
)


class PersistenceModel(BaseModel):
    """Last-observation baseline with empirically estimated uncertainty."""

    name = "persistence"

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "PersistenceModel":
        self.feature_columns = list(feature_columns)
        self.rng = np.random.default_rng(20261129)
        self.theta_resid = (
            train["target_theta_1d"] - train["soil_moisture"]
        ).dropna().to_numpy()
        self.nutrient_resid = (
            train["target_nutrient_1d"] - train["nutrient_index"]
        ).dropna().to_numpy()
        self.theta2_resid = (
            train["future_theta_2d"] - train["soil_moisture"]
        ).dropna().to_numpy()
        if self.theta_resid.size < 20:
            self.theta_resid = np.array([-0.02, 0.0, 0.02])
        if self.nutrient_resid.size < 20:
            self.nutrient_resid = np.array([-0.05, 0.0, 0.05])
        if self.theta2_resid.size < 20:
            self.theta2_resid = np.array([-0.03, 0.0, 0.03])

        # Simple empirical nutrient-stress risk curve, fitted as a logistic model
        # on current nutrient status. This keeps the baseline transparent.
        x = train[["nutrient_index"]].copy()
        y = train["event_nutrient_stress_7d"]
        mask = x.notna().all(axis=1) & y.notna()
        if mask.sum() > 20 and y[mask].nunique() > 1:
            self.stress_model = LogisticRegression(max_iter=1000, class_weight="balanced")
            self.stress_model.fit(x[mask], y[mask].astype(int))
        else:
            self.stress_model = None
            self.stress_rate = float(y.mean()) if y.notna().any() else 0.1
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        theta_mean = df["soil_moisture"].fillna(df["soil_moisture"].median()).to_numpy(float)
        nutrient_mean = df["nutrient_index"].fillna(df["nutrient_index"].median()).to_numpy(float)
        theta_q = residual_quantiles(theta_mean, self.theta_resid, self.rng, n_boot=300)
        nutrient_q = residual_quantiles(nutrient_mean, self.nutrient_resid, self.rng, n_boot=300)

        theta2_sd = float(np.std(self.theta2_resid))
        # Persistence probability of >=30% moisture two days ahead.
        prob_theta30 = normal_event_probability(theta_mean, np.full(n, theta2_sd), 0.30, "above")

        if self.stress_model is not None:
            x = df[["nutrient_index"]].fillna(df["nutrient_index"].median())
            prob_stress = self.stress_model.predict_proba(x)[:, 1]
        else:
            prob_stress = np.full(n, self.stress_rate)

        return fill_prediction_frame(
            n, theta_mean, theta_q["sd"], theta_q,
            nutrient_mean, nutrient_q["sd"], nutrient_q,
            prob_theta30, prob_stress,
        )


class LinearARXModel(BaseModel):
    """Ridge autoregressive models with exogenous weather/management inputs.

    This is the traditional statistical comparator. It uses direct multi-horizon
    targets (1-day moisture/nutrient, 2-day threshold event, 7-day stress event)
    rather than iterated one-step forecasting, so all models are compared on the
    same information set.
    """

    name = "stats_arx"

    def __init__(self, alpha: float = 3.0, n_boot: int = 300, random_state: int = 20261129):
        self.alpha = alpha
        self.n_boot = n_boot
        self.random_state = random_state

    def _fit_regressor(self, x: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, np.ndarray]:
        mask = y.notna() & x.notna().all(axis=1)
        model = Pipeline([
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=self.alpha)),
        ])
        model.fit(x[mask], y[mask].astype(float))
        pred = model.predict(x[mask])
        resid = y[mask].to_numpy(float) - pred
        return model, resid

    def _fit_classifier(self, x: pd.DataFrame, y: pd.Series) -> LogisticRegression | None:
        mask = y.notna() & x.notna().all(axis=1)
        if mask.sum() < 30 or y[mask].nunique() < 2:
            return None
        model = Pipeline([
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)),
        ])
        model.fit(x[mask], y[mask].astype(int))
        return model

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "LinearARXModel":
        self.feature_columns = list(feature_columns)
        x = train[self.feature_columns].astype(float)
        self.rng = np.random.default_rng(self.random_state)

        self.theta_model, self.theta_resid = self._fit_regressor(x, train["target_theta_1d"])
        self.nutrient_model, self.nutrient_resid = self._fit_regressor(x, train["target_nutrient_1d"])
        self.theta2_model, self.theta2_resid = self._fit_regressor(x, train["future_theta_2d"])
        self.theta30_model = self._fit_classifier(x, train["event_theta30_2d"])
        self.stress_model = self._fit_classifier(x, train["event_nutrient_stress_7d"])
        self.theta30_rate = float(train["event_theta30_2d"].mean())
        self.stress_rate = float(train["event_nutrient_stress_7d"].mean())
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.feature_columns].astype(float)
        theta_mean = self.theta_model.predict(x)
        nutrient_mean = self.nutrient_model.predict(x)
        theta_q = residual_quantiles(theta_mean, self.theta_resid, self.rng, n_boot=self.n_boot)
        nutrient_q = residual_quantiles(nutrient_mean, self.nutrient_resid, self.rng, n_boot=self.n_boot)

        if self.theta30_model is not None:
            prob_theta30 = self.theta30_model.predict_proba(x)[:, 1]
        else:
            prob_theta30 = np.full(len(df), self.theta30_rate)
        if self.stress_model is not None:
            prob_stress = self.stress_model.predict_proba(x)[:, 1]
        else:
            prob_stress = np.full(len(df), self.stress_rate)

        return fill_prediction_frame(
            len(df), theta_mean, theta_q["sd"], theta_q,
            nutrient_mean, nutrient_q["sd"], nutrient_q,
            prob_theta30, prob_stress,
        )
