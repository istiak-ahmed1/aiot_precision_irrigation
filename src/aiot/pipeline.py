"""End-to-end experiment pipeline.

Stages
------
simulate   generate the multi-site, multi-season daily dataset
features   build leak-free lag/rolling/calendar features
select     rolling-origin comparison of statistical, FDA, ML and DL models
finalise   refit the selected model on all data and persist it
bandit     contextual-bandit policy comparison with an exact one-step oracle
control    closed-loop controller demonstration with the fitted model
report     figures, LaTeX tables and an experiment manifest
"""
from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .bandit import (
    CONTEXT_NAMES,
    LinUCBPolicy,
    bandit_experiment,
    make_episode_specs,
    ope_experiment,
    policy_factories,
    run_episode,
    save_policy,
)
from .config import PROJECT_ROOT, ensure_dir, load_config
from .controller import (
    DecisionLedger,
    ForecastService,
    HydraulicConfig,
    IrrigationController,
    run_controller_episode,
)
from .evaluation import run_model_selection
from .features import FEATURE_COLUMNS, FeaturePreprocessor, build_features, feature_list_with_missing_flags
from .io import dataset_fingerprint, latest_dataset, load_dataset, save_table, validate_dataset, write_json
from .models import model_factories
from .reporting import descriptive_table, figure_set, write_latex_table
from .simulation import SiteParams, simulate_replicates


# ---------------------------------------------------------------------------
# Stage 1: simulation
# ---------------------------------------------------------------------------


def stage_simulate(config: Dict[str, Any], output_dir: str | Path, seeds: Sequence[int] | None = None, verbose: bool = True) -> List[Path]:
    data_dir = ensure_dir(Path(output_dir) / "data")
    seeds = list(seeds or config["simulation"]["seeds"][:1])
    if verbose:
        print(f"[simulate] seeds={seeds} -> {data_dir}")
    return simulate_replicates(config, data_dir, seeds=seeds)


# ---------------------------------------------------------------------------
# Stage 2: features
# ---------------------------------------------------------------------------


def stage_features(config: Dict[str, Any], data_path: str | Path, output_dir: str | Path) -> pd.DataFrame:
    df = load_dataset(data_path)
    ms = config["model_selection"]["features"]
    features = build_features(df, lags=tuple(ms["lags"]), windows=tuple(ms["rolling_windows"]))
    out = ensure_dir(Path(output_dir) / "features")
    features.to_csv(out / "features.csv", index=False)
    report = validate_dataset(df)
    report["n_features"] = len(FEATURE_COLUMNS)
    report["fingerprint"] = dataset_fingerprint(df)
    write_json(report, out / "data_quality.json")
    print(f"[features] rows={len(features):,} features={len(FEATURE_COLUMNS)}")
    return features


# ---------------------------------------------------------------------------
# Stage 3: model selection
# ---------------------------------------------------------------------------


def stage_select(
    config: Dict[str, Any],
    features: pd.DataFrame,
    output_dir: str | Path,
    models: Sequence[str] | None = None,
    max_folds: int | None = None,
) -> Dict[str, Any]:
    out = ensure_dir(Path(output_dir) / "model_selection")
    result = run_model_selection(features, config, out, model_names=models, max_folds=max_folds)
    print(f"[select] best={result['selection']['selected_model']} rank={result['selection']['composite_rank']:.2f}")
    return result


# ---------------------------------------------------------------------------
# Stage 4: final refit
# ---------------------------------------------------------------------------


def stage_finalise(
    config: Dict[str, Any],
    features: pd.DataFrame,
    selection_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Refit the selected family on all available rows and persist a service bundle."""
    selection = json.loads((Path(selection_dir) / "selected_model.json").read_text(encoding="utf-8"))
    name = selection["selected_model"]
    if name not in model_factories():
        raise ValueError(f"Selected model {name} is not registered")
    feature_columns = list(FEATURE_COLUMNS)
    prep = FeaturePreprocessor(feature_columns).fit(features)
    prepared = prep.transform(features)
    feats = feature_list_with_missing_flags(feature_columns)

    model = model_factories()[name]()
    model.fit(prepared, feats)
    bundle = {
        "model": model,
        "preprocessor": prep,
        "feature_columns": feature_columns,
        "model_name": name,
        "fitted_name": model.name,
        "selection": selection,
    }
    out = ensure_dir(Path(output_dir) / "final_model")
    path = out / "forecast_bundle.pkl"
    import pickle

    with path.open("wb") as fh:
        pickle.dump(bundle, fh)
    write_json(
        {
            "selected_model": name,
            "fitted_name": model.name,
            "n_rows": int(len(features)),
            "n_features": len(feature_columns),
            "selection": selection,
        },
        out / "final_model.json",
    )
    print(f"[finalise] fitted {model.name} on {len(features):,} rows -> {path.name}")
    return path


def load_forecast_bundle(path: str | Path) -> Dict[str, Any]:
    import pickle

    with Path(path).open("rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Stage 5: bandit comparison
# ---------------------------------------------------------------------------


def stage_bandit(
    config: Dict[str, Any],
    output_dir: str | Path,
    n_sites: int | None = 3,
    n_plots: int = 2,
    season_ids: Sequence[str] | None = None,
    policies: Sequence[str] | None = None,
    oracle: bool = True,
) -> Dict[str, Any]:
    out = ensure_dir(Path(output_dir) / "bandit")
    print(f"[bandit] policies={policies or 'all'} episodes={n_sites}x{n_plots}")
    result = bandit_experiment(
        config,
        out,
        n_sites=n_sites,
        train_plots=n_plots,
        test_plots=1,
        season_ids=season_ids,
        policy_names=policies,
        oracle=oracle,
    )
    print(result["summary"].to_string(index=False))
    try:
        ope = ope_experiment(config, out, n_sites=min(n_sites or 3, 2), n_plots=1, season_ids=season_ids)
    except Exception as exc:  # OPE is auxiliary; never block the main experiment
        print(f"[bandit] OPE skipped: {exc}")
        ope = {}
    return {**result, "ope": ope}


# ---------------------------------------------------------------------------
# Stage 6: controller demonstration
# ---------------------------------------------------------------------------


def stage_controller(
    config: Dict[str, Any],
    bundle_path: str | Path,
    output_dir: str | Path,
    season_id: str | None = None,
) -> Dict[str, Any]:
    out = ensure_dir(Path(output_dir) / "controller")
    bundle = load_forecast_bundle(bundle_path)
    season_id = season_id or str(config["simulation"]["seasons"][-1]["id"])
    specs = make_episode_specs(config, n_sites=1, n_plots=1, season_ids=[season_id])
    if not specs:
        raise RuntimeError(f"Unknown season {season_id}")
    spec = specs[0]

    results = []
    all_steps = []
    from .bandit import load_policy

    for policy_name in ("linucb", "rule_based"):
        policy_path = Path(output_dir) / "bandit" / "policies" / f"{policy_name}.json"
        if policy_path.exists():
            policy = load_policy(policy_path, 12, len(CONTEXT_NAMES), config)
            policy.name = policy_name
        else:
            policy = policy_factories(config, 12, len(CONTEXT_NAMES))[policy_name]()
        service = ForecastService(
            model=bundle["model"],
            preprocessor=bundle["preprocessor"],
            feature_columns=bundle["feature_columns"],
            name=bundle["fitted_name"],
        )
        ledger = DecisionLedger(out / f"decisions_{policy_name}.csv")
        controller = IrrigationController(
            site=spec.site,
            policy=policy,
            config=config,
            forecast=service,
            hydraulics=HydraulicConfig(),
            ledger=ledger,
        )
        steps, summary = run_controller_episode(controller, spec, config)
        steps["policy"] = policy_name
        all_steps.append(steps)
        results.append(summary)
        print(f"[control] {policy_name}: reward={summary['mean_reward']:.4f} water={summary['water_mm']:.1f}mm stress={summary['stress_days']}d")

    steps_df = pd.concat(all_steps, ignore_index=True)
    summary_df = pd.DataFrame(results)
    save_table(steps_df, out / "controller_steps.csv")
    save_table(summary_df, out / "controller_summary.csv")
    save_table(summary_df, Path(output_dir) / "tables" / "table_controller.csv")
    return {"steps": steps_df, "summary": summary_df}


# ---------------------------------------------------------------------------
# Stage 7: reporting
# ---------------------------------------------------------------------------


def stage_report(
    config: Dict[str, Any],
    output_dir: str | Path,
    features: pd.DataFrame,
    selection: Dict[str, Any],
    bandit: Dict[str, Any] | None,
    controller: Dict[str, Any] | None,
) -> List[Path]:
    out = Path(output_dir)
    tables = ensure_dir(out / "tables")
    paths: List[Path] = []

    summary = selection["summary"]
    ranking = selection["ranking"]
    paths.append(write_latex_table(ranking, tables / "table_model_ranking.tex", "Composite model ranking across all four targets.", "tab:ranking"))
    keep = ["model", "target", "crps_mean", "rmse_mean", "brier_mean", "auc_mean", "coverage90_mean"]
    wide = summary[[c for c in keep if c in summary]].copy()
    paths.append(write_latex_table(wide, tables / "table_model_metrics.tex", "Rolling-origin predictive performance (mean over folds).", "tab:metrics"))

    desc = descriptive_table(features)
    desc.to_csv(tables / "table_descriptives.csv", index=False)
    paths.append(write_latex_table(desc, tables / "table_descriptives.tex", "Descriptive statistics of the simulated sensor and weather series.", "tab:desc"))

    if bandit is not None and not bandit["summary"].empty:
        bandit["summary"].to_csv(tables / "table_bandit_policies.csv", index=False)
        cols = ["policy", "mean_reward", "se_reward", "total_water_mm", "stress_days", "mean_regret"]
        paths.append(write_latex_table(bandit["summary"][cols], tables / "table_bandit_policies.tex", "Contextual-bandit policy comparison over paired plot-seasons.", "tab:bandit"))
        if not bandit["paired"].empty:
            bandit["paired"].to_csv(tables / "table_bandit_paired.csv", index=False)

    figure_set(
        out,
        model_summary=summary,
        predictions=selection.get("predictions"),
        bandit_curve=bandit["curve"] if bandit else None,
        bandit_episodes=bandit["episodes"] if bandit else None,
        controller_steps=controller["steps"] if controller else None,
        raw=features,
    )
    paths += sorted((out / "figures").glob("*.png"))
    return paths


def experiment_manifest(config: Dict[str, Any], output_dir: str | Path, stages: Dict[str, Any]) -> Path:
    manifest = {
        "project": config["project"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "stages": stages,
    }
    return write_json(manifest, Path(output_dir) / "manifest.json")


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------


def run_all(
    config_path: str | Path,
    output_dir: str | Path,
    quick: bool = False,
    models: Sequence[str] | None = None,
    max_folds: int | None = None,
    n_plots: int = 2,
    skip_bandit: bool = False,
) -> Dict[str, Any]:
    config = load_config(config_path)
    out = ensure_dir(output_dir)
    t0 = time.time()

    if quick:
        import copy

        config = copy.deepcopy(config)
        config["simulation"]["plots_per_site"] = 1
        config["simulation"]["seasons"] = config["simulation"]["seasons"][:2]
        config["simulation"]["seeds"] = config["simulation"]["seeds"][:1]
        n_plots = 1
        max_folds = max_folds or 1
        models = models or ["persistence", "stats_arx", "fda", "ml_hgb"]

    seeds = list(config["simulation"]["seeds"][:1])
    paths = stage_simulate(config, out, seeds=seeds)
    data_path = paths[0]
    features = stage_features(config, data_path, out)

    selection = stage_select(config, features, out, models=models, max_folds=max_folds)
    bundle_path = stage_finalise(config, features, out / "model_selection", out)

    bandit = None if skip_bandit else stage_bandit(config, out, n_plots=n_plots)
    controller = stage_controller(config, bundle_path, out)

    stage_report(config, out, features, selection, bandit, controller)
    stages = {
        "n_rows": int(len(features)),
        "selected_model": selection["selection"]["selected_model"],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    experiment_manifest(config, out, stages)
    print(f"[done] {stages}")
    return {
        "config": config,
        "features": features,
        "selection": selection,
        "bandit": bandit,
        "controller": controller,
        "output_dir": out,
    }
