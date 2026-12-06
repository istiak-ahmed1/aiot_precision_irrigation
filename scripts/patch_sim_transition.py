"""Refactor PlotSimulator.step into a pure _transition + preview_action pair."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "simulation.py"
text = p.read_text(encoding="utf-8")

start = text.index("    def step(self, water_mm: float")
end = text.index("\n\ndef _behavior_action")

new_block = '''    def _transition(
        self, water_mm: float, n_frac: float, p_frac: float, k_frac: float
    ) -> Dict[str, Any]:
        """Pure one-day transition used by both step() and preview_action()."""
        row = self._weather_row()
        fc = self.site.field_capacity
        wp = self.site.wilting_point
        sat = self.site.saturation
        kc = _kc_for_day(self.crop, self.day)
        ks = float(np.clip((self.theta - wp) / max(fc - wp, 1e-6), 0.0, 1.0))
        et_a = float(row["et0_mm"]) * kc * ks
        root_mm = self.crop.root_depth_m * 1000.0

        # Water balance, all terms in mm over the root zone.
        infiltration = min(float(row["rain_mm"]) + water_mm, 80.0)
        runoff = max(0.0, float(row["rain_mm"]) - 40.0) * 0.25
        theta_after = self.theta + (infiltration - runoff - et_a) / root_mm
        drainage = max(0.0, theta_after - fc) * root_mm * 0.80
        theta_after -= drainage / root_mm
        theta_new = float(np.clip(theta_after, wp * 0.85, sat))

        # Nutrient pools: mineralisation, crop uptake, leaching, fertigation.
        demand = _nutrient_demand(self.crop, self.day)
        uptake_scale = 0.0400 * demand * (0.45 + 0.55 * ks)
        leach = max(0.0, drainage - 2.0) * 0.0018
        n_new = float(np.clip(self.n_idx + 0.0018 - uptake_scale * self.n_idx - leach * self.n_idx + 0.025 * n_frac, 0, 1))
        p_new = float(np.clip(self.p_idx + 0.0010 - 0.0120 * demand * self.p_idx - leach * 0.6 * self.p_idx + 0.018 * p_frac, 0, 1))
        k_new = float(np.clip(self.k_idx + 0.0014 - 0.0150 * demand * self.k_idx - leach * 0.8 * self.k_idx + 0.022 * k_frac, 0, 1))
        nutrient_new = float(min(n_new, p_new, k_new))

        water_stress = int(theta_new <= wp + 0.05)
        nutrient_stress = int(nutrient_new < 0.35)
        adequacy = 1.0 - 0.5 * (water_stress + nutrient_stress)
        water_saving = max(0.0, (8.0 - water_mm) / 8.0)
        nutrient_saving = max(0.0, 1.0 - n_frac)
        cost = 0.15 * (water_mm / 12.0) + 0.10 * n_frac
        reward = (
            self.reward_cfg["adequacy_weight"] * adequacy
            + self.reward_cfg["water_saving_weight"] * water_saving
            + self.reward_cfg["nutrient_saving_weight"] * nutrient_saving
            - self.reward_cfg["cost_weight"] * cost
            - self.reward_cfg["stress_penalty"] * float(water_stress or nutrient_stress)
        )
        return {
            "theta": theta_new,
            "n_idx": n_new,
            "p_idx": p_new,
            "k_idx": k_new,
            "nutrient_index": nutrient_new,
            "water_stress": water_stress,
            "nutrient_stress": nutrient_stress,
            "ks": ks,
            "drainage_mm": drainage,
            "reward": float(reward),
        }

    def preview_action(
        self,
        water_mm: float,
        n_frac: float,
        p_frac: float | None = None,
        k_frac: float | None = None,
    ) -> float:
        """Return the immediate reward of an action without changing state."""
        p_frac = n_frac if p_frac is None else p_frac
        k_frac = n_frac if k_frac is None else k_frac
        return float(self._transition(water_mm, n_frac, p_frac, k_frac)["reward"])

    def step(self, water_mm: float, n_frac: float, p_frac: float, k_frac: float) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply one day's irrigation/fertigation and advance the state."""
        tr = self._transition(water_mm, n_frac, p_frac, k_frac)
        self.theta = tr["theta"]
        self.n_idx = tr["n_idx"]
        self.p_idx = tr["p_idx"]
        self.k_idx = tr["k_idx"]

        self.weekly_water = max(0.0, self.weekly_water + water_mm)
        self.weekly_nutrient = max(0.0, self.weekly_nutrient + n_frac)
        if self.day % 7 == 6:
            self.weekly_water = 0.0
            self.weekly_nutrient = 0.0

        self.day += 1
        done = self.day >= len(self.weather)
        obs = self.observe() if not done else {}
        info = {
            "water_stress": tr["water_stress"],
            "nutrient_stress": tr["nutrient_stress"],
            "ks": tr["ks"],
            "drainage_mm": tr["drainage_mm"],
            "nutrient_index_true": tr["nutrient_index"],
            "theta_true": self.theta,
        }
        return obs, tr["reward"], done, info'''

p.write_text(text[:start] + new_block + text[end:], encoding="utf-8")
print("patched", p)
