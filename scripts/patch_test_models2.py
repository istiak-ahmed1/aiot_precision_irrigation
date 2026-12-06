"""Add FDA-required raw series to the model-contract test frame."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "tests" / "test_models.py"
t = p.read_text(encoding="utf-8")

old = '''        df["soil_moisture"] = 0.27 + 0.01 * df["x2"]
        df["nutrient_index"] = 0.5 + 0.02 * df["x3"]'''
new = '''        df["soil_moisture"] = 0.27 + 0.01 * df["x2"]
        df["nutrient_index"] = 0.5 + 0.02 * df["x3"]
        df["et0_mm"] = 4.0 + 0.2 * df["x0"]
        df["soil_temp_c"] = 24.0 + 0.5 * df["x1"]
        df["soil_moisture_roll7_mean"] = df["soil_moisture"].rolling(7, min_periods=1).mean()
        df["nutrient_index_roll7_mean"] = df["nutrient_index"].rolling(7, min_periods=1).mean()'''
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched", p)
