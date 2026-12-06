"""Unit tests for metrics, folds and model contracts."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.evaluation import coverage, crps_normal, mae, rmse, rolling_origin_folds  # noqa: E402
from aiot.models import model_factories  # noqa: E402
from aiot.models.base import PREDICTION_COLUMNS  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_error_metrics(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([1.0, 2.0, 5.0])
        self.assertAlmostEqual(rmse(y, p), np.sqrt(4 / 3))
        self.assertAlmostEqual(mae(y, p), 2 / 3)

    def test_coverage(self) -> None:
        y = np.array([0.5, 0.6, 2.0])
        lo = np.array([0.4, 0.4, 0.4])
        hi = np.array([0.7, 0.7, 0.7])
        self.assertAlmostEqual(coverage(y, lo, hi), 2 / 3)

    def test_crps_zero_for_perfect_normal_limit(self) -> None:
        y = np.array([0.3, 0.3])
        value = crps_normal(y, y.copy(), np.array([1e-3, 1e-3]))
        self.assertLess(float(np.mean(value)), 0.01)


class FoldTests(unittest.TestCase):
    def test_rolling_folds_are_ordered_and_disjoint(self) -> None:
        dates = pd.date_range("2024-01-01", periods=120, freq="D")
        df = pd.DataFrame(
            {
                "date": list(dates) * 3,
                "plot_id": ["P1"] * 120 + ["P2"] * 120 + ["P3"] * 120,
                "season_id": ["s"] * 360,
            }
        )
        folds = rolling_origin_folds(df, n_folds=3, validation_days=15, gap_days=7)
        self.assertGreaterEqual(len(folds), 1)
        for fold in folds:
            self.assertTrue(set(fold["train_idx"]).isdisjoint(set(fold["test_idx"])))
            self.assertLess(df.loc[fold["train_idx"], "date"].max(), df.loc[fold["test_idx"], "date"].min())


class ModelContractTests(unittest.TestCase):
    def test_all_models_return_valid_predictions(self) -> None:
        rng = np.random.default_rng(3)
        n = 90
        df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(4)})
        df["date"] = pd.date_range("2024-01-01", periods=n, freq="D")
        df["plot_id"] = "P1"
        df["season_id"] = "s1"
        df["soil_moisture"] = 0.27 + 0.01 * df["x2"]
        df["nutrient_index"] = 0.5 + 0.02 * df["x3"]
        df["et0_mm"] = 4.0 + 0.2 * df["x0"]
        df["soil_temp_c"] = 24.0 + 0.5 * df["x1"]
        df["soil_moisture_roll7_mean"] = df["soil_moisture"].rolling(7, min_periods=1).mean()
        df["nutrient_index_roll7_mean"] = df["nutrient_index"].rolling(7, min_periods=1).mean()
        df["target_theta_1d"] = 0.28 + 0.01 * df["x0"]
        df["target_nutrient_1d"] = 0.5 + 0.02 * df["x1"]
        df["event_theta30_2d"] = (df["target_theta_1d"] > 0.28).astype(float)
        df["event_nutrient_stress_7d"] = (df["target_nutrient_1d"] < 0.48).astype(float)
        df["future_theta_2d"] = df["target_theta_1d"] + 0.001 * df["x1"]
        df["future_nutrient_stress"] = df["event_nutrient_stress_7d"]
        feats = [f"x{i}" for i in range(4)]
        for name, factory in model_factories().items():
            with self.subTest(model=name):
                model = factory().fit(df, feats)
                pred = model.predict(df)
                for col in PREDICTION_COLUMNS:
                    self.assertIn(col, pred.columns)
                self.assertTrue(pred["prob_theta30_2d"].between(0, 1).all())
                self.assertTrue(pred["prob_nutrient_stress_7d"].between(0, 1).all())
                self.assertTrue(np.isfinite(pred["pred_theta_1d"]).all())


if __name__ == "__main__":
    unittest.main()
