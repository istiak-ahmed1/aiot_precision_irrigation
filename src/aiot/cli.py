"""Command-line interface: ``python -m aiot <stage>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

from .config import load_config
from .io import latest_dataset, load_dataset
from .pipeline import (
    stage_bandit,
    stage_controller,
    stage_features,
    stage_finalise,
    stage_report,
    stage_select,
    stage_simulate,
    run_all,
)


def _models(value: str | None) -> List[str] | None:
    if not value:
        return None
    return [m.strip() for m in value.split(",") if m.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIoT precision irrigation experiment harness")
    parser.add_argument("stage", choices=["simulate", "features", "select", "finalise", "bandit", "control", "report", "all"])
    parser.add_argument("--config", default="config/simulation.yaml")
    parser.add_argument("--output", default="runs/main")
    parser.add_argument("--data", default=None, help="dataset CSV (defaults to the latest simulated file)")
    parser.add_argument("--models", default=None, help="comma-separated model families")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--plots", type=int, default=2)
    parser.add_argument("--seasons", default=None, help="comma-separated season ids")
    parser.add_argument("--policies", default=None, help="comma-separated bandit policies")
    parser.add_argument("--quick", action="store_true", help="reduced but functional run")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    out = Path(args.output)
    models = _models(args.models)
    seasons = [s.strip() for s in args.seasons.split(",")] if args.seasons else None
    policies = [p.strip() for p in args.policies.split(",")] if args.policies else None

    if args.stage == "simulate":
        seeds = [args.seed] if args.seed is not None else None
        paths = stage_simulate(config, out, seeds=seeds)
        print("\n".join(str(p) for p in paths))
        return 0

    if args.stage == "all":
        run_all(args.config, out, quick=args.quick, models=models, max_folds=args.max_folds, n_plots=args.plots)
        return 0

    data_path = args.data or str(latest_dataset(Path(args.output) / "data"))
    features = stage_features(config, data_path, out)

    if args.stage == "features":
        return 0
    if args.stage == "select":
        stage_select(config, features, out, models=models, max_folds=args.max_folds)
        return 0
    if args.stage == "finalise":
        stage_finalise(config, features, out / "model_selection", out)
        return 0
    if args.stage == "bandit":
        stage_bandit(config, out, n_plots=args.plots, season_ids=seasons, policies=policies)
        return 0
    if args.stage == "control":
        bundle = out / "final_model" / "forecast_bundle.pkl"
        stage_controller(config, bundle, out)
        return 0
    if args.stage == "report":
        selection_dir = out / "model_selection"
        selection = json.loads((selection_dir / "selected_model.json").read_text(encoding="utf-8"))
        import pandas as pd

        summary = pd.read_csv(selection_dir / "model_summary.csv")
        ranking = pd.read_csv(selection_dir / "model_ranking.csv")
        predictions_path = selection_dir / "predictions.csv"
        predictions = pd.read_csv(predictions_path) if predictions_path.exists() else None
        bandit_summary = out / "bandit" / "bandit_summary.csv"
        bandit = None
        if bandit_summary.exists():
            bandit = {
                "summary": pd.read_csv(bandit_summary),
                "paired": pd.read_csv(out / "bandit" / "bandit_paired_tests.csv") if (out / "bandit" / "bandit_paired_tests.csv").exists() else pd.DataFrame(),
                "curve": pd.read_csv(out / "bandit" / "bandit_learning_curve.csv") if (out / "bandit" / "bandit_learning_curve.csv").exists() else pd.DataFrame(),
                "episodes": pd.read_csv(out / "bandit" / "bandit_episodes.csv") if (out / "bandit" / "bandit_episodes.csv").exists() else pd.DataFrame(),
            }
        controller_steps = out / "controller" / "controller_steps.csv"
        controller = {"steps": pd.read_csv(controller_steps, parse_dates=["date"])} if controller_steps.exists() else None
        stage_report(config, out, features, {"summary": summary, "ranking": ranking, "predictions": predictions}, bandit, controller)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
