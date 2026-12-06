"""Publication-ready figures and LaTeX tables.

All figures use a colour-blind-safe palette, embed fonts as vector text where
possible and are written at 300 dpi so they can be submitted without further
processing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ensure_dir

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666"]
MODEL_LABELS = {
    "persistence": "Persistence",
    "stats_arx": "ARX (statistical)",
    "fda": "FPCA-FDA",
    "ml_hgb": "HistGradientBoosting",
    "dl_lstm": "LSTM / MLP",
    "dl_mlp_fallback": "MLP (fallback)",
    "ensemble": "Ensemble",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.autolayout": True,
        }
    )


def _label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _save(fig, path: Path) -> Path:
    ensure_dir(path.parent)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_model_comparison(summary: pd.DataFrame, path: str | Path) -> Path:
    """Two-panel CRPS and Brier comparison with fold-level error bars."""
    _style()
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = [
        ("theta_1d", "crps", "CRPS - soil moisture (m3/m3)", axes[0]),
        ("theta30_2d", "brier", "Brier score - P(theta<30%)", axes[1]),
    ]
    for target, metric, title, ax in panels:
        sub = summary[summary["target"] == target].sort_values(f"{metric}_mean")
        if sub.empty:
            ax.set_visible(False)
            continue
        y = np.arange(len(sub))
        ax.barh(y, sub[f"{metric}_mean"], xerr=sub.get(f"{metric}_sd", 0), color=PALETTE[0], alpha=0.85, height=0.65)
        ax.set_yticks(y)
        ax.set_yticklabels([_label(m) for m in sub["model"]])
        ax.set_xlabel(title)
        ax.invert_yaxis()
    fig.tight_layout()
    return _save(fig, path)


def plot_calibration(predictions: pd.DataFrame, path: str | Path, n_bins: int = 10) -> Path:
    """Reliability diagram for the two event forecasts."""
    _style()
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    specs = [
        ("event_theta30_2d", "prob_theta30_2d", "P(theta<30% in 2 days)", axes[0]),
        ("event_nutrient_stress_7d", "prob_nutrient_stress_7d", "P(nutrient stress in 7 days)", axes[1]),
    ]
    for ycol, pcol, title, ax in specs:
        if ycol not in predictions or pcol not in predictions:
            ax.set_visible(False)
            continue
        df = predictions[[ycol, pcol]].dropna()
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.digitize(df[pcol], bins) - 1
        xs, ys = [], []
        for b in range(n_bins):
            mask = idx == b
            if mask.sum() >= 20:
                xs.append(df.loc[mask, pcol].mean())
                ys.append(df.loc[mask, ycol].mean())
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
        ax.plot(xs, ys, marker="o", color=PALETTE[0], linewidth=1.5, markersize=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_bandit_learning(curve: pd.DataFrame, path: str | Path) -> Path:
    _style()
    path = Path(path)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    learning = ["random", "epsilon_greedy", "linucb", "thompson"]
    for i, name in enumerate(learning):
        sub = curve[curve["policy"] == name].sort_values("day_block")
        if sub.empty:
            continue
        ax.plot(sub["day_block"], sub["mean"], marker="o", markersize=3, color=PALETTE[i % len(PALETTE)], label=name)
    baseline = curve[curve["policy"] == "rule_based"].sort_values("day_block")
    if not baseline.empty:
        ax.plot(baseline["day_block"], baseline["mean"], linestyle="--", color="#444444", label="rule-based")
    ax.set_xlabel("Season day")
    ax.set_ylabel("Mean daily reward")
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_policy_tradeoff(episodes: pd.DataFrame, path: str | Path) -> Path:
    _style()
    path = Path(path)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for i, (name, group) in enumerate(episodes.groupby("policy")):
        ax.scatter(
            group["water_mm"],
            group["mean_reward"],
            s=18 + 6 * group["stress_days"],
            alpha=0.75,
            color=PALETTE[i % len(PALETTE)],
            label=name,
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xlabel("Season irrigation (mm)")
    ax.set_ylabel("Mean daily reward")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return _save(fig, path)


def plot_controller_series(steps: pd.DataFrame, path: str | Path, field_capacity: float = 0.30, wp: float = 0.14) -> Path:
    _style()
    path = Path(path)
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 5.0), sharex=True)
    ax = axes[0]
    ax.plot(steps["date"], steps["theta_true"], color=PALETTE[0], linewidth=1.2, label="soil moisture")
    ax.axhline(field_capacity, color="#009E73", linestyle=":", linewidth=1, label="field capacity")
    ax.axhline(0.30, color="#D55E00", linestyle="--", linewidth=1, label="30% threshold")
    ax.axhline(wp, color="#666666", linestyle=":", linewidth=1, label="wilting point")
    ax.set_ylabel("theta (m3/m3)")
    ax.legend(fontsize=6, ncol=4, loc="upper right")

    ax = axes[1]
    ax.bar(steps["date"], steps["water_mm"], color=PALETTE[2], width=0.8)
    ax.set_ylabel("Water (mm)")

    ax = axes[2]
    ax.plot(steps["date"], steps["p_theta30_2d"], color=PALETTE[1], linewidth=1.1, label="P(theta<30%, 2d)")
    ax.plot(steps["date"], steps["p_nutrient_stress_7d"], color=PALETTE[3], linewidth=1.1, label="P(nutrient stress, 7d)")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6, ncol=2)
    for label in axes[-1].get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")
    fig.tight_layout()
    return _save(fig, path)


def plot_descriptives(df: pd.DataFrame, path: str | Path) -> Path:
    _style()
    path = Path(path)
    cols = ["soil_moisture", "nutrient_index", "air_temp_c", "rain_mm", "et0_mm"]
    fig, axes = plt.subplots(1, len(cols), figsize=(9.0, 2.4))
    for ax, col in zip(axes, cols):
        data = df[col].dropna()
        ax.hist(data, bins=30, color=PALETTE[0], alpha=0.8)
        ax.set_title(col.replace("_", " "), fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def write_latex_table(
    df: pd.DataFrame,
    path: str | Path,
    caption: str,
    label: str,
    float_format: str = "%.3f",
    columns: Sequence[str] | None = None,
) -> Path:
    """Minimal booktabs LaTeX table without a jinja dependency."""
    path = Path(path)
    ensure_dir(path.parent)
    sub = df[list(columns)] if columns else df
    n = len(sub.columns)
    lines: List[str] = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{" + "l" + "r" * (n - 1) + "}",
        "\\toprule",
        " & ".join(str(c).replace("_", "\\_") for c in sub.columns) + " \\\\",
        "\\midrule",
    ]
    for _, row in sub.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (int, np.integer)):
                cells.append(str(int(value)))
            elif isinstance(value, (float, np.floating)):
                cells.append("--" if not np.isfinite(value) else float_format % value)
            else:
                cells.append(str(value).replace("_", "\\_"))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "soil_moisture", "nutrient_index", "soil_temp_c", "soil_ec_ds_m", "soil_ph",
        "air_temp_c", "humidity_pct", "rain_mm", "et0_mm", "irrigation_mm",
    ]
    rows = []
    for col in cols:
        s = df[col].dropna()
        rows.append(
            {
                "variable": col,
                "n": int(s.size),
                "mean": float(s.mean()),
                "sd": float(s.std()),
                "min": float(s.min()),
                "p50": float(s.median()),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def figure_set(
    output_dir: str | Path,
    model_summary: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
    bandit_curve: pd.DataFrame | None = None,
    bandit_episodes: pd.DataFrame | None = None,
    controller_steps: pd.DataFrame | None = None,
    raw: pd.DataFrame | None = None,
) -> List[Path]:
    out = ensure_dir(Path(output_dir) / "figures")
    paths: List[Path] = []
    if raw is not None:
        paths.append(plot_descriptives(raw, out / "fig01_descriptives.png"))
    if model_summary is not None and not model_summary.empty:
        paths.append(plot_model_comparison(model_summary, out / "fig02_model_comparison.png"))
    if predictions is not None and not predictions.empty:
        paths.append(plot_calibration(predictions, out / "fig03_calibration.png"))
    if bandit_curve is not None and not bandit_curve.empty:
        paths.append(plot_bandit_learning(bandit_curve, out / "fig04_bandit_learning.png"))
    if bandit_episodes is not None and not bandit_episodes.empty:
        paths.append(plot_policy_tradeoff(bandit_episodes, out / "fig05_policy_tradeoff.png"))
    if controller_steps is not None and not controller_steps.empty:
        paths.append(plot_controller_series(controller_steps, out / "fig06_controller_series.png"))
    return paths
