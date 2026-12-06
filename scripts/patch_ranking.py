"""Fix composite ranking to compare models against each other, not themselves."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "evaluation.py"
t = p.read_text(encoding="utf-8")

start = t.index("def rank_models(")
end = t.index("# ---------------------------------------------------------------- DM tests")

new = '''def rank_models(summary: pd.DataFrame) -> pd.DataFrame:
    """Composite rank across proper scoring rules and error metrics.

    Ranks are computed *across models* for each target-metric pair and then
    averaged per model.  Lower composite rank is better.
    """
    if summary.empty:
        return pd.DataFrame(columns=["model", "composite_rank", "n_metrics"])
    spec = {
        "theta_1d": [("crps_mean", False), ("rmse_mean", False), ("mae_mean", False), ("pinball_50_mean", False), ("coverage90_mean", "coverage")],
        "nutrient_1d": [("crps_mean", False), ("rmse_mean", False), ("mae_mean", False), ("pinball_50_mean", False), ("coverage90_mean", "coverage")],
        "theta30_2d": [("brier_mean", False), ("logloss_mean", False), ("ece_mean", False), ("auc_mean", True)],
        "nutrient_stress_7d": [("brier_mean", False), ("logloss_mean", False), ("ece_mean", False), ("auc_mean", True)],
    }
    records = []
    for target, metrics in spec.items():
        g = summary[summary["target"] == target].set_index("model")
        if g.empty:
            continue
        for metric, direction in metrics:
            if metric not in g.columns:
                continue
            vals = pd.to_numeric(g[metric], errors="coerce").astype(float)
            if vals.isna().all():
                continue
            score = vals.copy()
            if direction == "coverage":
                score = (score - 0.90).abs()
            elif direction is True:
                score = -score
            ranks = score.rank(method="average", ascending=True)
            for model, rank in ranks.items():
                records.append(
                    {
                        "model": model,
                        "target": target,
                        "metric": metric,
                        "value": float(vals.loc[model]) if np.isfinite(vals.loc[model]) else float("nan"),
                        "rank": float(rank),
                    }
                )
    if not records:
        return pd.DataFrame(columns=["model", "composite_rank", "n_metrics"])
    detail = pd.DataFrame(records)
    out = (
        detail.groupby("model")
        .agg(composite_rank=("rank", "mean"), n_metrics=("rank", "size"))
        .reset_index()
        .sort_values(["composite_rank", "model"])
        .reset_index(drop=True)
    )
    return out


'''
t = t[:start] + new + t[end:]

old_fold = '"folds": folds[0]["fold"] if folds else 0,'
new_fold = '"folds": len(folds),'
if old_fold in t:
    t = t.replace(old_fold, new_fold)

p.write_text(t, encoding="utf-8")
print("patched rank_models")
