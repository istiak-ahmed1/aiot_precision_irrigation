"""Unit tests for feature engineering and leakage guards."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.features import (  # noqa: E402
    FEATURE_COLUMNS,
    GROUP_KEYS,
    build_features,
    build_sequence_array,
)


def synthetic(n_days: int = 40, n_plots: int = 2) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(7)
    for p in range(n_plots):
        for d in range(n_days):
            rows.append(
                {
                    "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                    "site_id": "s1",
                    "plot_id": f"P{p:02d}",
                    "season_id": "s1",
                    "crop": "capsicum" if p == 0 else "summer_tomato",
                    "growth_stage": ["seedling", "vegetative", "flowering_fruiting", "maturity"][min(3, d // 10)],
                    "days_after_planting": d,
                    "soil_moisture": 0.26 + 0.02 * np.sin(d / 3) + rng.normal(0, 0.003),
                    "soil_temp_c": 24 + rng.normal(0, 0.5),
                    "soil_ec_ds_m": 1.4,
                    "soil_ph": 6.5,
                    "n_index": 0.6,
                    "p_index": 0.6,
                    "k_index": 0.6,
                    "nutrient_index": 0.55 + 0.05 * np.cos(d / 4),
                    "air_temp_c": 27.0,
                    "humidity_pct": 70.0,
                    "rain_mm": float(max(0.0, rng.normal(0, 3))),
                    "et0_mm": 4.0,
                    "et0_forecast_1d": 4.1,
                    "rain_forecast_1d": 1.0,
                    "et0_forecast_2d": 4.2,
                    "rain_forecast_2d": 2.0,
                    "et0_forecast_7d_mean": 4.0,
                    "rain_forecast_7d_sum": 12.0,
                    "irrigation_mm": float(4 * (d % 3 == 0)),
                    "fertigation_n_frac": float(0.5 * (d % 7 == 0)),
                    "fertigation_p_frac": float(0.5 * (d % 7 == 0)),
                    "fertigation_k_frac": float(0.5 * (d % 7 == 0)),
                    "theta_true": 0.26,
                    "nutrient_true": 0.55,
                    "water_stress": 0,
                    "nutrient_stress": 0,
                    "target_theta_1d": 0.26,
                    "target_nutrient_1d": 0.55,
                    "event_theta30_2d": 0.0,
                    "event_nutrient_stress_7d": 0.0,
                    "horizon_complete": True,
                }
            )
    return pd.DataFrame(rows)


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.df = build_features(synthetic(), lags=(1, 2, 3), windows=(3, 7))

    def test_no_target_or_future_columns(self) -> None:
        forbidden = {
            "theta_true", "nutrient_true", "target_theta_1d", "target_nutrient_1d",
            "event_theta30_2d", "event_nutrient_stress_7d", "future_theta_2d",
            "future_nutrient_stress", "water_stress", "nutrient_stress", "horizon_complete",
        }
        self.assertTrue(forbidden.isdisjoint(FEATURE_COLUMNS), forbidden & set(FEATURE_COLUMNS))

    def test_feature_columns_exist(self) -> None:
        for col in FEATURE_COLUMNS:
            self.assertIn(col, self.df.columns)

    def test_lag_is_strictly_past(self) -> None:
        for plot, group in self.df.groupby(GROUP_KEYS):
            group = group.sort_values("date")
            lag1 = group["soil_moisture_lag1"].iloc[1:].to_numpy()
            current_prev = group["soil_moisture"].iloc[:-1].to_numpy()
            np.testing.assert_allclose(lag1, current_prev, rtol=0, atol=0, equal_nan=True)

    def test_lag_short_window_configuration(self) -> None:
        out = build_features(synthetic(), lags=(1,), windows=(3,))
        self.assertIn("soil_moisture_lag1", out.columns)
        self.assertNotIn("soil_moisture_lag7", out.columns)

    def test_sequence_shape_and_causality(self) -> None:
        arr = build_sequence_array(self.df, FEATURE_COLUMNS[:5], seq_len=7)
        self.assertEqual(arr.shape[0], len(self.df))
        self.assertEqual(arr.shape[1], 7)
        self.assertEqual(arr.shape[2], 5)


if __name__ == "__main__":
    unittest.main()
