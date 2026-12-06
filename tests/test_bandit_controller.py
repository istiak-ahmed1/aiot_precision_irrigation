"""Unit tests for the bandit, shield and controller."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.bandit import (  # noqa: E402
    CONTEXT_NAMES,
    LinUCBPolicy,
    SafetyShield,
    build_action_space,
    build_context,
    make_episode_specs,
    run_episode,
)
from aiot.config import load_config  # noqa: E402
from aiot.controller import HydraulicConfig, IrrigationController  # noqa: E402
from aiot.simulation import SiteParams  # noqa: E402


class BanditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(ROOT / "config" / "simulation.yaml")
        cls.site = SiteParams(**cls.cfg["simulation"]["sites"][0])
        cls.arms = build_action_space(cls.cfg)
        cls.ctx = build_context(
            {"soil_moisture": 0.26, "nutrient_index": 0.45, "rain_forecast_1d": 0.0, "et0_forecast_1d": 4.2},
            cls.site,
            (0.4, 0.3),
            stage_ordinal=2.0,
            season_progress=0.5,
            days_since_irrigation=3,
            weekly_water=20.0,
        )

    def test_action_space(self) -> None:
        self.assertEqual(len(self.arms), 12)
        self.assertEqual(len({(a.water_mm, a.nutrient_frac) for a in self.arms}), 12)

    def test_context_dimension(self) -> None:
        self.assertEqual(len(self.ctx), len(CONTEXT_NAMES))
        self.assertTrue(np.isfinite(self.ctx).all())

    def test_linucb_update_changes_preference(self) -> None:
        policy = LinUCBPolicy(12, len(CONTEXT_NAMES), alpha=0.0)
        before = policy.scores(self.ctx)[3]
        for _ in range(8):
            policy.update(3, self.ctx, 1.0)
        after = policy.scores(self.ctx)[3]
        self.assertGreater(after, before)
        self.assertEqual(policy.select(self.ctx), 3)

    def test_shield_skips_saturated_and_rain(self) -> None:
        shield = SafetyShield(self.site, self.cfg, self.arms)
        wet = {"soil_moisture": self.site.field_capacity + 0.01, "nutrient_index": 0.5, "rain_forecast_1d": 0.0}
        result = shield.apply(wet, self.arms[-1], 0.1, 0.1, 0.0, 0.0)
        self.assertEqual(result.arm.water_mm, 0.0)

        rainy = {"soil_moisture": 0.22, "nutrient_index": 0.5, "rain_forecast_1d": 20.0}
        result = shield.apply(rainy, self.arms[-1], 0.1, 0.1, 0.0, 0.0)
        self.assertEqual(result.arm.water_mm, 0.0)

    def test_shield_rescues_severe_dryness(self) -> None:
        shield = SafetyShield(self.site, self.cfg, self.arms)
        dry = {"soil_moisture": self.site.wilting_point + 0.01, "nutrient_index": 0.5, "rain_forecast_1d": 0.0}
        result = shield.apply(dry, self.arms[0], 0.95, 0.1, 0.0, 0.0)
        self.assertGreaterEqual(result.arm.water_mm, 8.0)
        self.assertIn("rescue_water", result.flags)

    def test_shield_weekly_cap(self) -> None:
        shield = SafetyShield(self.site, self.cfg, self.arms)
        obs = {"soil_moisture": 0.24, "nutrient_index": 0.5, "rain_forecast_1d": 0.0}
        result = shield.apply(obs, self.arms[-1], 0.2, 0.2, 68.0, 4.9)
        self.assertLessEqual(result.arm.water_mm + 68.0, 70.0 + 1e-9)
        self.assertLessEqual(result.arm.nutrient_frac + 4.9, 5.0 + 1e-9)

    def test_episode_runs(self) -> None:
        specs = make_episode_specs(self.cfg, n_sites=1, n_plots=1, season_ids=[self.cfg["simulation"]["seasons"][0]["id"]])
        specs[0].days = 20
        policy = LinUCBPolicy(12, len(CONTEXT_NAMES), alpha=0.3)
        steps, summary = run_episode(policy, specs[0], self.cfg, oracle=True)
        self.assertEqual(len(steps), 20)
        self.assertTrue(np.isfinite(summary["mean_reward"]))
        self.assertGreaterEqual(summary["mean_regret"], -1e-9)


class ControllerTests(unittest.TestCase):
    def test_hydraulics(self) -> None:
        h = HydraulicConfig(plot_area_m2=100, drip_flow_lph_per_m2=2.2, application_efficiency=0.9, max_valve_minutes=200)
        # 2 mm * 100 m2 = 200 L; 2.2*100*0.9 = 198 L/h -> 60.6 min
        self.assertAlmostEqual(h.water_to_minutes(2.0), 200 / 198 * 60, places=3)
        self.assertEqual(h.water_to_minutes(0.0), 0.0)
        self.assertEqual(h.stock_ml(1.0), 12.0 * 100)

    def test_controller_decision(self) -> None:
        cfg = load_config(ROOT / "config" / "simulation.yaml")
        site = SiteParams(**cfg["simulation"]["sites"][0])
        policy = LinUCBPolicy(12, len(CONTEXT_NAMES), alpha=0.3)
        controller = IrrigationController(site, policy, cfg)
        decision = controller.decide(
            {"plot_id": "t", "crop": "capsicum", "day": 3, "soil_moisture": 0.24, "nutrient_index": 0.4,
             "growth_stage": "vegetative", "rain_forecast_1d": 0.0, "et0_forecast_1d": 4.0,
             "rain_forecast_7d_sum": 5.0, "et0_forecast_7d_mean": 4.0},
            day=3,
        )
        self.assertIn(decision.action_arm, range(12))
        payload = controller.mqtt_payload(decision)
        self.assertIn("valve", payload)
        self.assertLessEqual(decision.valve_minutes, controller.hydraulics.max_valve_minutes)


if __name__ == "__main__":
    unittest.main()
