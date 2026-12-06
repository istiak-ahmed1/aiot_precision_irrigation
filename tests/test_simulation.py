"""Unit tests for the data-generating process and target construction."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.config import load_config  # noqa: E402
from aiot.simulation import simulate_dataset  # noqa: E402


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config(ROOT / "config" / "simulation.yaml")
        cfg["simulation"]["plots_per_site"] = 1
        cfg["simulation"]["sites"] = cfg["simulation"]["sites"][:1]
        cfg["simulation"]["seasons"] = cfg["simulation"]["seasons"][:1]
        cfg["simulation"]["seasons"][0]["days"] = 45
        cls.cfg = cfg
        cls.df = simulate_dataset(cfg, seed=5, output_dir=None, verbose=False)

    def test_required_columns(self) -> None:
        for col in ("theta_true", "nutrient_true", "target_theta_1d", "event_nutrient_stress_7d", "horizon_complete"):
            self.assertIn(col, self.df.columns)

    def test_physical_ranges(self) -> None:
        self.assertTrue(self.df["theta_true"].between(0.05, 0.50).all())
        self.assertTrue(self.df["nutrient_true"].between(0.0, 1.0).all())
        self.assertTrue(self.df["soil_ph"].between(4.0, 9.0).all())

    def test_event_is_forward_looking(self) -> None:
        df = self.df.sort_values("date").reset_index(drop=True)
        for i in range(len(df) - 8):
            expected = float(max(df.loc[i + 1 : i + 7, "nutrient_stress"].to_numpy()))
            self.assertEqual(df.loc[i, "event_nutrient_stress_7d"], expected, msg=f"row {i}")

    def test_targets_match_next_day(self) -> None:
        df = self.df.sort_values("date").reset_index(drop=True)
        for i in range(len(df) - 8):
            self.assertAlmostEqual(df.loc[i, "target_theta_1d"], df.loc[i + 1, "theta_true"], places=10)

    def test_horizon_mask(self) -> None:
        tail = self.df.sort_values("date").tail(7)
        self.assertTrue((tail["horizon_complete"] == False).all())  # noqa: E712
        self.assertTrue(self.df["event_theta30_2d"].dropna().isin([0.0, 1.0]).all())

    def test_reproducibility(self) -> None:
        again = simulate_dataset(self.cfg, seed=5, output_dir=None, verbose=False)
        pd.testing.assert_series_equal(self.df["theta_true"], again["theta_true"])


if __name__ == "__main__":
    unittest.main()
