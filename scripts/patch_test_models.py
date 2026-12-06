"""Add required columns to the model-contract test frame."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "tests" / "test_models.py"
t = p.read_text(encoding="utf-8")

old = '''        df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(4)})
        df["target_theta_1d"] = 0.28 + 0.01 * df["x0"]'''
new = '''        df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(4)})
        df["date"] = pd.date_range("2024-01-01", periods=n, freq="D")
        df["plot_id"] = "P1"
        df["season_id"] = "s1"
        df["soil_moisture"] = 0.27 + 0.01 * df["x2"]
        df["nutrient_index"] = 0.5 + 0.02 * df["x3"]
        df["target_theta_1d"] = 0.28 + 0.01 * df["x0"]'''
assert old in t
t = t.replace(old, new)

old2 = '''        df["event_nutrient_stress_7d"] = (df["target_nutrient_1d"] < 0.48).astype(float)'''
new2 = '''        df["event_nutrient_stress_7d"] = (df["target_nutrient_1d"] < 0.48).astype(float)
        df["future_theta_2d"] = df["target_theta_1d"] + 0.001 * df["x1"]
        df["future_nutrient_stress"] = df["event_nutrient_stress_7d"]'''
assert old2 in t
t = t.replace(old2, new2)
p.write_text(t, encoding="utf-8")
print("patched", p)
