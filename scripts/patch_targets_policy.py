"""Fix the forward 7-day nutrient-stress target and persist trained policies."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]

# --- forward-looking event target -------------------------------------------
sim = root / "src" / "aiot" / "simulation.py"
t = sim.read_text(encoding="utf-8")
old = '''    df["future_nutrient_stress"] = df.groupby(keys, group_keys=False)["nutrient_stress"].shift(-1)
    # A 7-day stress event: any nutrient-stress day in the next seven days.
    df["event_nutrient_stress_7d"] = (
        df.groupby(keys, group_keys=False)["future_nutrient_stress"]
        .transform(lambda s: s.rolling(7, min_periods=1).max())
        .astype(float)
    )'''
new = '''    df["future_nutrient_stress"] = df.groupby(keys, group_keys=False)["nutrient_stress"].shift(-1)
    # A 7-day stress event: any nutrient-stress day in the NEXT seven days.
    stress = df.groupby(keys, group_keys=False)["nutrient_stress"]
    forward_max = None
    for step in range(1, 8):
        shifted = stress.shift(-step)
        forward_max = shifted if forward_max is None else np.maximum(forward_max, shifted)
    df["event_nutrient_stress_7d"] = pd.Series(forward_max, index=df.index).astype(float)'''
assert old in t
t = t.replace(old, new)
sim.write_text(t, encoding="utf-8")

# --- persist trained policies -----------------------------------------------
bandit = root / "src" / "aiot" / "bandit.py"
b = bandit.read_text(encoding="utf-8")
old_loop = '''            if verbose:
                print(
                    f"  [{name}/{split}] {summary['episode_id']}: reward={summary['mean_reward']:.4f} "
                    f"water={summary['water_mm']:.0f}mm stress={summary['stress_days']}d"
                )'''
new_loop = '''            if verbose:
                print(
                    f"  [{name}/{split}] {summary['episode_id']}: reward={summary['mean_reward']:.4f} "
                    f"water={summary['water_mm']:.0f}mm stress={summary['stress_days']}d"
                )
        if name in learning:
            policy_dir = ensure_dir(out / "policies")
            save_policy(policy, policy_dir / f"{name}.json", metadata={"trained_plots": train_plots, "split": "train"})'''
assert old_loop in b
b = b.replace(old_loop, new_loop)
bandit.write_text(b, encoding="utf-8")

# --- controller loads the trained policy ------------------------------------
pipe = root / "src" / "aiot" / "pipeline.py"
p = pipe.read_text(encoding="utf-8")
old_ctrl = '''    results = []
    all_steps = []
    for policy_name in ("linucb", "rule_based"):
        policy = policy_factories(config, 12, len(CONTEXT_NAMES))[policy_name]()'''
new_ctrl = '''    results = []
    all_steps = []
    from .bandit import load_policy

    for policy_name in ("linucb", "rule_based"):
        policy_path = Path(output_dir) / "bandit" / "policies" / f"{policy_name}.json"
        if policy_path.exists():
            policy = load_policy(policy_path, 12, len(CONTEXT_NAMES), config)
            policy.name = policy_name
        else:
            policy = policy_factories(config, 12, len(CONTEXT_NAMES))[policy_name]()'''
assert old_ctrl in p
p = p.replace(old_ctrl, new_ctrl)
pipe.write_text(p, encoding="utf-8")
print("patched targets, policy persistence and controller loading")
