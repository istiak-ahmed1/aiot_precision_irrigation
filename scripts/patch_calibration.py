"""Calibrate nutrient dynamics and make the controller season default explicit."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]

# --- simulation coefficients -------------------------------------------------
sim = root / "src" / "aiot" / "simulation.py"
t = sim.read_text(encoding="utf-8")
replacements = {
    "uptake_scale = 0.0400 * demand * (0.45 + 0.55 * ks)": "uptake_scale = 0.0320 * demand * (0.45 + 0.55 * ks)",
    "- 0.0120 * demand * self.p_idx": "- 0.0100 * demand * self.p_idx",
    "- 0.0150 * demand * self.k_idx": "- 0.0125 * demand * self.k_idx",
    "+ 0.025 * n_frac": "+ 0.038 * n_frac",
    "+ 0.018 * p_frac": "+ 0.024 * p_frac",
    "+ 0.022 * k_frac": "+ 0.028 * k_frac",
}
for old, new in replacements.items():
    assert old in t, old
    t = t.replace(old, new)
sim.write_text(t, encoding="utf-8")

# --- nutrient cap ------------------------------------------------------------
cfg = root / "config" / "simulation.yaml"
c = cfg.read_text(encoding="utf-8").replace("max_weekly_nutrient_frac: 4.5", "max_weekly_nutrient_frac: 5.0")
cfg.write_text(c, encoding="utf-8")

# --- controller season default ----------------------------------------------
pipe = root / "src" / "aiot" / "pipeline.py"
p = pipe.read_text(encoding="utf-8")
old_sig = '    season_id: str = "tomato_2025",\n) -> Dict[str, Any]:'
new_sig = '    season_id: str | None = None,\n) -> Dict[str, Any]:'
assert old_sig in p
p = p.replace(old_sig, new_sig)
old_spec = "    specs = make_episode_specs(config, n_sites=1, n_plots=1, season_ids=[season_id])"
new_spec = (
    '    season_id = season_id or str(config["simulation"]["seasons"][-1]["id"])\n'
    "    specs = make_episode_specs(config, n_sites=1, n_plots=1, season_ids=[season_id])"
)
assert old_spec in p
p = p.replace(old_spec, new_spec)
pipe.write_text(p, encoding="utf-8")
print("patched simulation coefficients, nutrient cap and controller season default")
