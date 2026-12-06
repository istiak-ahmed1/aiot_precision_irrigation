"""Rewrite bandit_experiment with a train/test plot split."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "bandit.py"
t = p.read_text(encoding="utf-8")

start = t.index("def bandit_experiment(")
end = t.index("# ---------------------------------------------------------------------------\n# Off-policy evaluation")

new = '''def bandit_experiment(
    config: Dict[str, Any],
    output_dir: str | Path,
    n_sites: int | None = None,
    train_plots: int = 2,
    test_plots: int = 1,
    season_ids: Sequence[str] | None = None,
    policy_names: Sequence[str] | None = None,
    oracle: bool = True,
    n_boot: int = 2000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train policies on some plot-seasons and compare them on held-out plots.

    Learning policies are trained sequentially on the ``train`` plots (updating
    after every decision) and then frozen for the ``test`` plots.  Baselines are
    evaluated on the test plots only.  This mirrors a realistic deployment in
    which a controller is tuned on past seasons/plots and then switched on.
    """
    out = ensure_dir(output_dir)
    arms = build_action_space(config)
    dim = len(CONTEXT_NAMES)
    specs = make_episode_specs(
        config, n_sites=n_sites, n_plots=max(1, train_plots) + max(1, test_plots), season_ids=season_ids
    )

    def split_of(spec: EpisodeSpec) -> str:
        number = int(spec.plot_id.rsplit("P", 1)[-1])
        return "train" if number <= train_plots else "test"

    factories = policy_factories(config, len(arms), dim)
    names = list(policy_names or ["random", "calendar", "rule_based", "epsilon_greedy", "linucb", "thompson"])
    learning = {"epsilon_greedy", "linucb", "thompson"}

    step_frames: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    for name in names:
        if name not in factories:
            raise ValueError(f"Unknown policy {name}")
        policy = factories[name]()
        for spec in specs:
            split = split_of(spec)
            if split == "train" and name not in learning:
                continue
            learn = bool(split == "train" and name in learning)
            steps, summary = run_episode(policy, spec, config, shield=True, oracle=oracle, learn=learn)
            steps["split"] = split
            steps["policy"] = name
            summary["split"] = split
            step_frames.append(steps)
            summaries.append(summary)
            if verbose:
                print(
                    f"  [{name}/{split}] {summary['episode_id']}: reward={summary['mean_reward']:.4f} "
                    f"water={summary['water_mm']:.0f}mm stress={summary['stress_days']}d"
                )

    steps_df = pd.concat(step_frames, ignore_index=True)
    episodes_df = pd.DataFrame(summaries)
    steps_df.to_csv(out / "bandit_steps.csv", index=False)
    episodes_df.to_csv(out / "bandit_episodes.csv", index=False)

    test_df = episodes_df[episodes_df["split"] == "test"].copy()
    summary = (
        test_df.groupby("policy")
        .agg(
            episodes=("episode_id", "nunique"),
            mean_reward=("mean_reward", "mean"),
            sd_reward=("mean_reward", "std"),
            total_water_mm=("water_mm", "mean"),
            total_nutrient_frac=("nutrient_frac", "mean"),
            stress_days=("stress_days", "mean"),
            water_stress_days=("water_stress_days", "mean"),
            nutrient_stress_days=("nutrient_stress_days", "mean"),
            shield_interventions=("shield_interventions", "mean"),
            mean_regret=("mean_regret", "mean"),
        )
        .reset_index()
    )
    summary["se_reward"] = summary["sd_reward"] / np.sqrt(summary["episodes"].clip(lower=1))
    summary = summary.sort_values("mean_reward", ascending=False).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary.to_csv(out / "bandit_summary.csv", index=False)

    # Paired comparisons against the rule-based baseline on identical test plots.
    rows = []
    baseline = test_df[test_df["policy"] == "rule_based"].set_index("episode_id")
    for name in names:
        if name == "rule_based":
            continue
        treat = test_df[test_df["policy"] == name].set_index("episode_id")
        common = sorted(set(treat.index) & set(baseline.index))
        if not common:
            continue
        for metric in ("mean_reward", "water_mm", "stress_days"):
            stats_row = _paired_test(
                treat.loc[common, metric].to_numpy(), baseline.loc[common, metric].to_numpy()
            )
            rows.append({"policy": name, "baseline": "rule_based", "metric": metric, **stats_row})
    paired_df = pd.DataFrame(rows)
    paired_df.to_csv(out / "bandit_paired_tests.csv", index=False)

    # Learning curves from the training episodes.
    train_steps = steps_df[steps_df["split"] == "train"].copy()
    if not train_steps.empty:
        train_steps["day_block"] = (train_steps["day"] // 10) * 10
        curve = (
            train_steps.groupby(["policy", "day_block"])["reward"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        curve["se"] = curve["std"] / np.sqrt(curve["count"].clip(lower=1))
    else:
        curve = pd.DataFrame(columns=["policy", "day_block", "mean", "std", "count", "se"])
    curve.to_csv(out / "bandit_learning_curve.csv", index=False)

    return {
        "episodes": episodes_df,
        "test_episodes": test_df,
        "steps": steps_df,
        "summary": summary,
        "paired": paired_df,
        "curve": curve,
    }


'''

t = t[:start] + new + t[end:]
p.write_text(t, encoding="utf-8")

# Raise the weekly nutrient cap in the config.
cfg_path = Path(__file__).resolve().parents[1] / "config" / "simulation.yaml"
cfg = cfg_path.read_text(encoding="utf-8")
cfg = cfg.replace("max_weekly_nutrient_frac: 2.5", "max_weekly_nutrient_frac: 4.5")
cfg = cfg.replace("alpha: 0.6", "alpha: 0.35")
cfg_path.write_text(cfg, encoding="utf-8")
print("patched bandit_experiment and config")
