import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.config import load_config
from aiot.simulation import simulate_dataset

cfg = load_config(ROOT / "config" / "simulation.yaml")
cfg = copy.deepcopy(cfg)
cfg["simulation"]["sites"] = cfg["simulation"]["sites"][:1]
cfg["simulation"]["plots_per_site"] = 1
cfg["simulation"]["seasons"] = cfg["simulation"]["seasons"][:1]
df = simulate_dataset(cfg, seed=11, output_dir=ROOT / "data" / "smoke", verbose=True)
print(df.shape)
print(df[["date", "site_id", "plot_id", "crop", "soil_moisture", "nutrient_index", "irrigation_mm", "target_theta_1d", "target_nutrient_1d", "event_theta30_2d", "event_nutrient_stress_7d"]].head(8).to_string())
print("event rates:", df["event_theta30_2d"].mean(), df["event_nutrient_stress_7d"].mean())
print("moisture range:", df["soil_moisture"].min(), df["soil_moisture"].max())
print("nutrient range:", df["nutrient_index"].min(), df["nutrient_index"].max())
print("missing:", df[["soil_moisture", "nutrient_index"]].isna().mean().to_dict())
