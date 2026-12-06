"""Feature engineering for daily AIoT forecasts.

All features are computed from information available at the 14:00 decision time:
current and lagged sensor readings, past management, calendar terms and weather
forecasts. Future states and target columns are never used as predictors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

GROUP_KEYS = ["plot_id", "season_id"]

BASE_SENSOR_COLUMNS = [
    "soil_moisture",
    "soil_temp_c",
    "soil_ec_ds_m",
    "soil_ph",
    "nutrient_index",
    "n_index",
    "p_index",
    "k_index",
    "air_temp_c",
    "humidity_pct",
    "rain_mm",
    "et0_mm",
    "et0_forecast_1d",
    "rain_forecast_1d",
    "et0_forecast_2d",
    "rain_forecast_2d",
    "et0_forecast_7d_mean",
    "rain_forecast_7d_sum",
    "irrigation_mm",
    "fertigation_n_frac",
    "fertigation_p_frac",
    "fertigation_k_frac",
    "days_after_planting",
]

TARGET_COLUMNS = [
    "target_theta_1d",
    "target_nutrient_1d",
    "event_theta30_2d",
    "event_nutrient_stress_7d",
]

# Columns produced by build_features() that are safe to use as model inputs.
FEATURE_COLUMNS: List[str] = []


def _since_last(values: pd.Series, event_threshold: float = 0.0) -> pd.Series:
    out = []
    counter = 30
    for value in values.to_numpy():
        if pd.notna(value) and float(value) > event_threshold:
            counter = 0
        else:
            counter = min(30, counter + 1)
        out.append(counter)
    return pd.Series(out, index=values.index, dtype=float)


def build_features(
    df: pd.DataFrame,
    lags: Sequence[int] = (1, 2, 3, 7),
    windows: Sequence[int] = (3, 7, 14),
) -> pd.DataFrame:
    """Build leak-free lag, rolling, calendar and management features."""
    global FEATURE_COLUMNS
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)

    # Calendar and crop/stage indicators.
    doy = df["date"].dt.day_of_year.astype(float)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month.astype(float)
    df["crop_capsicum"] = (df["crop"] == "capsicum").astype(float)
    df["crop_tomato"] = (df["crop"] == "summer_tomato").astype(float)
    stage_order = {"seedling": 0, "vegetative": 1, "flowering_fruiting": 2, "maturity": 3}
    df["stage_ordinal"] = df["growth_stage"].map(stage_order).fillna(1).astype(float)
    for stage in stage_order:
        df[f"stage_{stage}"] = (df["growth_stage"] == stage).astype(float)

    # Past-only lags and rolling statistics.
    for col in ("soil_moisture", "nutrient_index", "soil_temp_c", "et0_mm", "rain_mm",
                "irrigation_mm", "fertigation_n_frac"):
        if col not in df.columns:
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby(GROUP_KEYS, group_keys=False)[col].shift(lag)
        for win in windows:
            df[f"{col}_roll{win}_mean"] = (
                df.groupby(GROUP_KEYS, group_keys=False)[col]
                .transform(lambda s, w=win: s.shift(1).rolling(w, min_periods=2).mean())
            )
            df[f"{col}_roll{win}_std"] = (
                df.groupby(GROUP_KEYS, group_keys=False)[col]
                .transform(lambda s, w=win: s.shift(1).rolling(w, min_periods=2).std())
            )

    df["moisture_delta1"] = df["soil_moisture"] - df["soil_moisture_lag1"]
    if "soil_moisture_lag3" in df.columns:
        df["moisture_delta3"] = df["soil_moisture"] - df["soil_moisture_lag3"]
    df["nutrient_delta1"] = df["nutrient_index"] - df["nutrient_index_lag1"]
    nutrient_lag = "nutrient_index_lag7" if "nutrient_index_lag7" in df.columns else "nutrient_index_lag3"
    if nutrient_lag in df.columns:
        df["nutrient_delta7"] = df["nutrient_index"] - df[nutrient_lag]
    df["water_balance_7d"] = (
        df["rain_forecast_7d_sum"] - 7.0 * df["et0_forecast_7d_mean"]
    )
    # Anomalies always use a seven-day reference, even if the caller requested
    # a shorter window set; these helper columns are not added as predictors
    # unless 7 is itself a requested window.
    for _col in ("soil_moisture", "nutrient_index"):
        _name = f"{_col}_roll7_mean"
        if _name not in df.columns:
            df[_name] = (
                df.groupby(GROUP_KEYS, group_keys=False)[_col]
                .transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
            )
    df["moisture_anomaly_7d"] = df["soil_moisture"] - df["soil_moisture_roll7_mean"]
    df["nutrient_anomaly_7d"] = df["nutrient_index"] - df["nutrient_index_roll7_mean"]

    irr = df["irrigation_mm"].fillna(0.0)
    fer = df["fertigation_n_frac"].fillna(0.0)
    df["days_since_irrigation"] = (
        df.assign(_irr=irr).groupby(GROUP_KEYS, group_keys=False)["_irr"]
        .transform(lambda s: _since_last(s, 0.0))
    )
    df["days_since_fertigation"] = (
        df.assign(_fer=fer).groupby(GROUP_KEYS, group_keys=False)["_fer"]
        .transform(lambda s: _since_last(s, 0.0))
    )

    feature_cols = []
    for col in BASE_SENSOR_COLUMNS + [
        "doy_sin", "doy_cos", "month", "crop_capsicum", "crop_tomato",
        "stage_ordinal", "stage_seedling", "stage_vegetative",
        "stage_flowering_fruiting", "stage_maturity",
        "moisture_delta1", "moisture_delta3", "nutrient_delta1", "nutrient_delta7",
        "water_balance_7d", "moisture_anomaly_7d", "nutrient_anomaly_7d",
        "days_since_irrigation", "days_since_fertigation",
    ]:
        if col in df.columns:
            feature_cols.append(col)
    for col in ("soil_moisture", "nutrient_index", "soil_temp_c", "et0_mm", "rain_mm",
                "irrigation_mm", "fertigation_n_frac"):
        for lag in lags:
            name = f"{col}_lag{lag}"
            if name in df.columns:
                feature_cols.append(name)
        for win in windows:
            for stat in ("mean", "std"):
                name = f"{col}_roll{win}_{stat}"
                if name in df.columns:
                    feature_cols.append(name)

    # Preserve order, remove duplicates.
    FEATURE_COLUMNS[:] = list(dict.fromkeys(feature_cols))
    return df


@dataclass
class FeaturePreprocessor:
    """Median imputation and missingness indicators fitted on training data."""

    feature_columns: Sequence[str]
    medians: Dict[str, float] | None = None
    lower: Dict[str, float] | None = None
    upper: Dict[str, float] | None = None

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        cols = list(self.feature_columns)
        self.medians = {c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in cols}
        self.lower = {c: float(df[c].quantile(0.001)) for c in cols}
        self.upper = {c: float(df[c].quantile(0.999)) for c in cols}
        # Guard against identical quantiles.
        for c in cols:
            if not np.isfinite(self.lower[c]):
                self.lower[c] = self.medians[c]
            if not np.isfinite(self.upper[c]) or self.upper[c] <= self.lower[c]:
                self.upper[c] = self.medians[c] + 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.medians is None:
            raise RuntimeError("FeaturePreprocessor must be fitted before transform")
        out = df.copy()
        for c in self.feature_columns:
            if c not in out.columns:
                out[c] = self.medians[c]
            out[c] = out[c].fillna(self.medians[c])
            out[c] = out[c].clip(self.lower[c], self.upper[c])
        # Missingness is informative for soil and nutrient sensors.
        for c in ("soil_moisture", "nutrient_index"):
            out[f"{c}_missing"] = df[c].isna().astype(float)
        return out


def feature_list_with_missing_flags(feature_columns: Sequence[str]) -> List[str]:
    cols = list(feature_columns)
    cols.extend(["soil_moisture_missing", "nutrient_index_missing"])
    return cols


def build_sequence_array(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    seq_len: int = 14,
) -> np.ndarray:
    """Return a (n_rows, seq_len, n_features) array using only past/current data."""
    df = df.sort_values(GROUP_KEYS + ["date"]).reset_index(drop=True)
    n, p = len(df), len(feature_columns)
    arr = np.zeros((n, seq_len, p), dtype=np.float32)
    values = df[list(feature_columns)].to_numpy(dtype=np.float32)
    groups = df.groupby(GROUP_KEYS, sort=False).indices
    for _, idx in groups.items():
        idx = np.asarray(idx)
        for j, row_idx in enumerate(idx):
            start = max(0, j - seq_len + 1)
            window = values[idx[start:j + 1]]
            if len(window) < seq_len:
                pad = np.repeat(window[:1], seq_len - len(window), axis=0)
                window = np.vstack([pad, window])
            arr[row_idx] = window[-seq_len:]
    return arr


def target_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Return the four targets as numpy arrays, preserving NaN where unavailable."""
    return {
        "theta_1d": df["target_theta_1d"].to_numpy(dtype=float),
        "nutrient_1d": df["target_nutrient_1d"].to_numpy(dtype=float),
        "theta30_2d": df["event_theta30_2d"].to_numpy(dtype=float),
        "nutrient_stress_7d": df["event_nutrient_stress_7d"].to_numpy(dtype=float),
    }
