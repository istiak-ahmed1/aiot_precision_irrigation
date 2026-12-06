"""Functional data analysis (FDA) model.

Each plot's recent 7-14 day trajectory is represented in a B-spline basis; the
resulting coefficients are reduced with functional PCA. The FPCA scores are then
combined with scalar weather/management features in the same direct-horizon
regression framework used by the statistical baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from sklearn.decomposition import PCA

from ..features import GROUP_KEYS
from .base import BaseModel
from .statistical import LinearARXModel


def _bspline_design(n_points: int = 14, n_basis: int = 6, degree: int = 3) -> np.ndarray:
    x = np.linspace(0.0, 1.0, n_points)
    n_interior = n_basis - degree - 1
    interior = np.linspace(0.0, 1.0, n_interior + 2)[1:-1] if n_interior > 0 else np.array([])
    knots = np.r_[np.repeat(0.0, degree + 1), interior, np.repeat(1.0, degree + 1)]
    return BSpline.design_matrix(x, knots, degree, extrapolate=True).toarray()


@dataclass
class FunctionalFeatureBuilder:
    window: int = 14
    n_basis: int = 6
    n_components: int = 6
    series_columns: tuple = ("soil_moisture", "nutrient_index", "et0_mm", "soil_temp_c")

    def __post_init__(self):
        self.basis_ = _bspline_design(self.window, self.n_basis)
        self.pca_: PCA | None = None
        self.scalar_columns_: list[str] = []
        self.fpca_columns_: list[str] = []

    def _coefficients(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
        out = pd.DataFrame(index=df.index)
        groups = df.groupby(GROUP_KEYS, sort=False).indices
        for col in self.series_columns:
            vals = df[col].to_numpy(dtype=float)
            coefs = np.zeros((len(df), self.n_basis), dtype=float)
            for _, idx in groups.items():
                idx = np.asarray(idx)
                for j, row_idx in enumerate(idx):
                    start = max(0, j - self.window + 1)
                    y = vals[idx[start:j + 1]].copy()
                    if len(y) < self.window:
                        pad = np.repeat(y[:1], self.window - len(y))
                        y = np.r_[pad, y]
                    y = pd.Series(y).interpolate(limit_direction="both").fillna(0.0).to_numpy()
                    try:
                        coef, *_ = np.linalg.lstsq(self.basis_, y, rcond=None)
                    except np.linalg.LinAlgError:
                        coef = np.zeros(self.n_basis)
                    coefs[row_idx] = coef
            for k in range(self.n_basis):
                out[f"{col}_bs{k}"] = coefs[:, k]
        return out

    def fit(self, df: pd.DataFrame, scalar_columns: Sequence[str]) -> "FunctionalFeatureBuilder":
        self.scalar_columns_ = list(scalar_columns)
        coefs = self._coefficients(df)
        n_comp = min(self.n_components, coefs.shape[1], max(1, len(coefs) - 1))
        self.pca_ = PCA(n_components=n_comp, random_state=20261129)
        self.pca_.fit(coefs.to_numpy())
        self.fpca_columns_ = [f"fpc_{i}" for i in range(n_comp)]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.pca_ is None:
            raise RuntimeError("FunctionalFeatureBuilder must be fitted first")
        coefs = self._coefficients(df)
        scores = self.pca_.transform(coefs.to_numpy())
        out = pd.DataFrame(scores, columns=self.fpca_columns_, index=df.index)
        scalar = df[self.scalar_columns_].reset_index(drop=True)
        out = pd.concat([out.reset_index(drop=True), scalar.reset_index(drop=True)], axis=1)
        return out


class FDAModel(BaseModel):
    name = "fda"

    def __init__(self, window: int = 14, n_basis: int = 6, n_components: int = 6, alpha: float = 5.0):
        self.builder = FunctionalFeatureBuilder(window=window, n_basis=n_basis, n_components=n_components)
        self.alpha = alpha
        self.base: LinearARXModel | None = None

    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "FDAModel":
        self.feature_columns = list(feature_columns)
        self.builder.fit(train, self.feature_columns)
        x_train = self.builder.transform(train)
        x_train = x_train.copy()
        for target in ("target_theta_1d", "target_nutrient_1d", "event_theta30_2d", "event_nutrient_stress_7d", "future_theta_2d"):
            x_train[target] = train[target].to_numpy()
        target_cols = {"target_theta_1d", "target_nutrient_1d", "event_theta30_2d", "event_nutrient_stress_7d", "future_theta_2d"}
        predictor_cols = [c for c in x_train.columns if c not in target_cols]
        self.base = LinearARXModel(alpha=self.alpha)
        self.base.fit(x_train, predictor_cols)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.base is None:
            raise RuntimeError("FDAModel must be fitted first")
        x = self.builder.transform(df)
        return self.base.predict(x)
