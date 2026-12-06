"""Patch controller: cache predictions and fix days-since-irrigation."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "controller.py"
t = p.read_text(encoding="utf-8")

old_init = "        self.weekly_water = 0.0\n        self.weekly_nutrient = 0.0\n        self._last_week = -1"
new_init = (
    "        self.weekly_water = 0.0\n"
    "        self.weekly_nutrient = 0.0\n"
    "        self._last_week = -1\n"
    "        self._last_prediction: Dict[str, float] | None = None"
)
assert old_init in t
t = t.replace(old_init, new_init)

old_risk = '''    def _risk(self, obs: Dict[str, Any]) -> Tuple[float, float]:
        if self.forecast is not None:
            self.forecast.append(obs)
            try:
                pred = self.forecast.predict_latest()
                return float(pred["prob_theta30_2d"]), float(pred["prob_nutrient_stress_7d"])
            except Exception:
                pass
        return self.risk_fn(obs, self.site)'''
new_risk = '''    def _risk(self, obs: Dict[str, Any]) -> Tuple[float, float]:
        self._last_prediction = None
        if self.forecast is not None:
            self.forecast.append(obs)
            try:
                pred = self.forecast.predict_latest()
                self._last_prediction = pred
                return float(pred["prob_theta30_2d"]), float(pred["prob_nutrient_stress_7d"])
            except Exception:
                pass
        return self.risk_fn(obs, self.site)'''
assert old_risk in t
t = t.replace(old_risk, new_risk)

old_pred = '''        pred_theta = float("nan")
        pred_nutrient = float("nan")
        if self.forecast is not None:
            try:
                latest = self.forecast.predict_latest()
                pred_theta = latest["pred_theta_1d"]
                pred_nutrient = latest["pred_nutrient_1d"]
            except Exception:
                pass'''
new_pred = '''        pred_theta = float("nan")
        pred_nutrient = float("nan")
        if self._last_prediction is not None:
            pred_theta = float(self._last_prediction["pred_theta_1d"])
            pred_nutrient = float(self._last_prediction["pred_nutrient_1d"])'''
assert old_pred in t
t = t.replace(old_pred, new_pred)

old_dsi = '        obs["days_since_irrigation"] = rows[-1]["days_since_irrigation"] if rows else 0'
new_dsi = '''        if rows:
            obs["days_since_irrigation"] = (
                0 if rows[-1]["water_mm"] > 0 else rows[-1]["days_since_irrigation"] + 1
            )
        else:
            obs["days_since_irrigation"] = 0'''
assert old_dsi in t
t = t.replace(old_dsi, new_dsi)

p.write_text(t, encoding="utf-8")
print("patched", p)
