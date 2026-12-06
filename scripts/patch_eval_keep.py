"""Include model/fold identifiers in the saved predictions table."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "evaluation.py"
t = p.read_text(encoding="utf-8")

old = '''                keep = ["date", "site_id", "plot_id", "season_id", "crop",
                        "target_theta_1d", "target_nutrient_1d", "event_theta30_2d",
                        "event_nutrient_stress_7d"] + list(pred.columns)'''
new = '''                keep = ["date", "site_id", "plot_id", "season_id", "crop",
                        "target_theta_1d", "target_nutrient_1d", "event_theta30_2d",
                        "event_nutrient_stress_7d", "model", "fold"] + list(pred.columns)'''
assert old in t, "target block not found"
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched", p)
