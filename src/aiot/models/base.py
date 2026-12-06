"""Common model interface and probabilistic utilities."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

PREDICTION_COLUMNS = [
    "pred_theta_1d", "sd_theta_1d", "q05_theta_1d", "q50_theta_1d", "q95_theta_1d",
    "pred_nutrient_1d", "sd_nutrient_1d", "q05_nutrient_1d", "q50_nutrient_1d", "q95_nutrient_1d",
    "prob_theta30_2d", "prob_nutrient_stress_7d",
]


class BaseModel(ABC):
    """All models expose the same fit/predict contract and prediction columns."""

    name: str = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame, feature_columns: Sequence[str]) -> "BaseModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def _empty_prediction(self, n: int) -> pd.DataFrame:
        return pd.DataFrame(index=np.arange(n), columns=PREDICTION_COLUMNS, dtype=float)


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def normal_quantiles(mean: np.ndarray, sd: np.ndarray) -> Dict[str, np.ndarray]:
    mean = _as_array(mean)
    sd = np.maximum(_as_array(sd), 1e-6)
    return {
        "q05": mean + norm.ppf(0.05) * sd,
        "q50": mean.copy(),
        "q95": mean + norm.ppf(0.95) * sd,
    }


def residual_quantiles(
    mean: np.ndarray,
    residuals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 500,
) -> Dict[str, np.ndarray]:
    """Simulate predictive quantiles from an empirical residual distribution."""
    mean = _as_array(mean)
    resid = _as_array(residuals)
    resid = resid[np.isfinite(resid)]
    if resid.size < 10:
        resid = np.array([-0.03, 0.0, 0.03])
    draws = rng.choice(resid, size=(len(mean), n_boot), replace=True)
    samples = mean[:, None] + draws
    return {
        "q05": np.quantile(samples, 0.05, axis=1),
        "q50": np.quantile(samples, 0.50, axis=1),
        "q95": np.quantile(samples, 0.95, axis=1),
        "sd": np.std(samples, axis=1),
    }


def normal_event_probability(mean: np.ndarray, sd: np.ndarray, threshold: float, direction: str = "above") -> np.ndarray:
    mean = _as_array(mean)
    sd = np.maximum(_as_array(sd), 1e-6)
    z = (threshold - mean) / sd
    if direction == "above":
        prob = 1.0 - norm.cdf(z)
    else:
        prob = norm.cdf(z)
    return np.clip(prob, 0.001, 0.999)


def fill_prediction_frame(
    n: int,
    theta_mean: np.ndarray,
    theta_sd: np.ndarray,
    theta_q: Dict[str, np.ndarray],
    nutrient_mean: np.ndarray,
    nutrient_sd: np.ndarray,
    nutrient_q: Dict[str, np.ndarray],
    prob_theta30: np.ndarray,
    prob_nutrient_stress: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame(index=np.arange(n))
    out["pred_theta_1d"] = np.clip(_as_array(theta_mean), 0.02, 0.60)
    out["sd_theta_1d"] = np.clip(_as_array(theta_sd), 1e-3, 0.20)
    out["q05_theta_1d"] = np.clip(_as_array(theta_q["q05"]), 0.02, 0.60)
    out["q50_theta_1d"] = np.clip(_as_array(theta_q["q50"]), 0.02, 0.60)
    out["q95_theta_1d"] = np.clip(_as_array(theta_q["q95"]), 0.02, 0.60)
    out["pred_nutrient_1d"] = np.clip(_as_array(nutrient_mean), 0.0, 1.0)
    out["sd_nutrient_1d"] = np.clip(_as_array(nutrient_sd), 1e-3, 0.50)
    out["q05_nutrient_1d"] = np.clip(_as_array(nutrient_q["q05"]), 0.0, 1.0)
    out["q50_nutrient_1d"] = np.clip(_as_array(nutrient_q["q50"]), 0.0, 1.0)
    out["q95_nutrient_1d"] = np.clip(_as_array(nutrient_q["q95"]), 0.0, 1.0)
    out["prob_theta30_2d"] = np.clip(_as_array(prob_theta30), 0.001, 0.999)
    out["prob_nutrient_stress_7d"] = np.clip(_as_array(prob_nutrient_stress), 0.001, 0.999)
    return out
