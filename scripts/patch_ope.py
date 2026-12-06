"""Improve OPE: separate logging exploration and honest train/eval split."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "bandit.py"
t = p.read_text(encoding="utf-8")

old = '''def behavior_action_probs(obs: Dict[str, Any], site: SiteParams, config: Dict[str, Any]) -> np.ndarray:
    """Exact propensity of the stochastic behaviour policy used in the logs."""
    arms = build_action_space(config)
    rule = RuleBasedPolicy(arms, config)
    rule_idx = rule.select_obs(obs, site)
    explore = float(config["simulation"]["management"]["behavior_exploration"])
    probs = np.full(len(arms), explore / len(arms))
    probs[rule_idx] += 1.0 - explore
    return probs'''
new = '''def behavior_action_probs(
    obs: Dict[str, Any],
    site: SiteParams,
    config: Dict[str, Any],
    exploration: float | None = None,
) -> np.ndarray:
    """Exact propensity of the stochastic behaviour policy used in the logs."""
    arms = build_action_space(config)
    rule = RuleBasedPolicy(arms, config)
    rule_idx = rule.select_obs(obs, site)
    explore = float(
        config["simulation"]["management"]["behavior_exploration"] if exploration is None else exploration
    )
    probs = np.full(len(arms), explore / len(arms))
    probs[rule_idx] += 1.0 - explore
    return probs'''
assert old in t
t = t.replace(old, new)

old = '''def generate_logged_bandit_data(
    specs: Sequence[EpisodeSpec],
    config: Dict[str, Any],
    shield: bool = False,
) -> pd.DataFrame:'''
new = '''def generate_logged_bandit_data(
    specs: Sequence[EpisodeSpec],
    config: Dict[str, Any],
    shield: bool = False,
    exploration: float = 0.35,
) -> pd.DataFrame:'''
assert old in t
t = t.replace(old, new)

old = "            probs = behavior_action_probs(obs, spec.site, config)"
new = "            probs = behavior_action_probs(obs, spec.site, config, exploration=exploration)"
assert old in t
t = t.replace(old, new)

old = '''    logged = generate_logged_bandit_data(specs, config)
    logged.to_csv(out / "ope_logged_data.csv", index=False)

    # Fit LinUCB on the log, then evaluate greedily off-policy.
    dim = len(CONTEXT_NAMES)
    arms = build_action_space(config)
    policy = LinUCBPolicy(len(arms), dim, alpha=float(config["bandit"].get("alpha", 0.6)))
    xcols = [f"x_{n}" for n in CONTEXT_NAMES]
    X = logged[xcols].to_numpy(float)
    for i in range(len(logged)):
        policy.update(int(logged["arm"].iloc[i]), X[i], float(logged["reward"].iloc[i]))

    estimates = off_policy_evaluation(
        logged, lambda: policy, config
    )
    estimates["on_policy_mean_reward"] = float(logged["reward"].mean())'''
new = '''    logged = generate_logged_bandit_data(specs, config, exploration=0.35)
    logged.to_csv(out / "ope_logged_data.csv", index=False)

    # Honest split: fit the target policy on 70 % of logged rows, evaluate on 30 %.
    cut = int(0.7 * len(logged))
    fit_df, eval_df = logged.iloc[:cut].copy(), logged.iloc[cut:].copy()
    dim = len(CONTEXT_NAMES)
    arms = build_action_space(config)
    policy = LinUCBPolicy(len(arms), dim, alpha=float(config["bandit"].get("alpha", 0.35)))
    xcols = [f"x_{n}" for n in CONTEXT_NAMES]
    X = fit_df[xcols].to_numpy(float)
    for i in range(len(fit_df)):
        policy.update(int(fit_df["arm"].iloc[i]), X[i], float(fit_df["reward"].iloc[i]))

    estimates = off_policy_evaluation(eval_df, lambda: policy, config)
    estimates["on_policy_mean_reward"] = float(eval_df["reward"].mean())'''
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched OPE")
