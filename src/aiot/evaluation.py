"""Rolling-origin evaluation, proper scoring rules and model selection."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .config import ensure_dir
from .features import (
    FEATURE_COLUMNS,
    FeaturePreprocessor,
    build_features,
    feature_list_with_missing_flags,
)
from .models import model_factories


# ---------------------------------------------------------------- metrics
def rmse(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    m = np.isfinite(y) & np.isfinite(pred)
    return float(np.sqrt(np.mean((y[m] - pred[m]) ** 2))) if m.any() else float("nan")


def mae(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    m = np.isfinite(y) & np.isfinite(pred)
    return float(np.mean(np.abs(y[m] - pred[m]))) if m.any() else float("nan")


def crps_normal(y, mean, sd) -> float:
    y, mean, sd = map(lambda a: np.asarray(a, float), (y, mean, sd))
    m = np.isfinite(y) & np.isfinite(mean) & np.isfinite(sd) & (sd > 0)
    if not m.any():
        return float("nan")
    z = (y[m] - mean[m]) / sd[m]
    return float(np.mean(sd[m] * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))))


def pinball_loss(y, q, alpha: float) -> float:
    y, q = np.asarray(y, float), np.asarray(q, float)
    m = np.isfinite(y) & np.isfinite(q)
    if not m.any():
        return float("nan")
    d = y[m] - q[m]
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))) if m.any() else float("nan")


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) == 0:
        return float("nan")
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if b.any():
            ece += b.mean() * abs(y[b].mean() - p[b].mean())
    return float(ece)


def evaluate_frame(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Evaluate all four targets in a frame with y, prediction and probability columns."""
    out: Dict[str, Dict[str, float]] = {}
    for name, ycol, pcol, q05, q50, q95, sd in [
        ("theta_1d", "target_theta_1d", "pred_theta_1d", "q05_theta_1d", "q50_theta_1d", "q95_theta_1d", "sd_theta_1d"),
        ("nutrient_1d", "target_nutrient_1d", "pred_nutrient_1d", "q05_nutrient_1d", "q50_nutrient_1d", "q95_nutrient_1d", "sd_nutrient_1d"),
        ("theta30_2d", "event_theta30_2d", "prob_theta30_2d", None, None, None, None),
        ("nutrient_stress_7d", "event_nutrient_stress_7d", "prob_nutrient_stress_7d", None, None, None, None),
    ]:
        y = df[ycol].to_numpy(float)
        if name in ("theta_1d", "nutrient_1d"):
            pred = df[pcol].to_numpy(float)
            out[name] = {
                "n": int(np.isfinite(y).sum()),
                "rmse": rmse(y, pred),
                "mae": mae(y, pred),
                "crps": crps_normal(y, pred, df[sd].to_numpy(float)),
                "pinball_05": pinball_loss(y, df[q05].to_numpy(float), 0.05),
                "pinball_50": pinball_loss(y, df[q50].to_numpy(float), 0.50),
                "pinball_95": pinball_loss(y, df[q95].to_numpy(float), 0.95),
                "coverage90": coverage(y, df[q05].to_numpy(float), df[q95].to_numpy(float)),
            }
        else:
            p = df[pcol].to_numpy(float)
            mask = np.isfinite(y) & np.isfinite(p)
            yv, pv = y[mask], p[mask]
            auc = float("nan")
            if len(np.unique(yv)) > 1:
                auc = float(roc_auc_score(yv, pv))
            out[name] = {
                "n": int(mask.sum()),
                "brier": float(brier_score_loss(yv, np.clip(pv, 1e-6, 1 - 1e-6))) if len(yv) else float("nan"),
                "logloss": float(log_loss(yv, np.clip(pv, 1e-6, 1 - 1e-6), labels=[0, 1])) if len(np.unique(yv)) > 1 else float("nan"),
                "auc": auc,
                "ece": expected_calibration_error(yv, pv),
            }
    return out


# ---------------------------------------------------------------- folds
def rolling_origin_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    validation_days: int = 30,
    gap_days: int = 7,
) -> List[Dict[str, object]]:
    """Expanding-window folds with a purge gap between train and test."""
    dates = pd.to_datetime(df["date"]).dt.normalize()
    unique = np.array(sorted(dates.unique()))
    folds = []
    for k in range(n_folds):
        test_end = len(unique) - k * validation_days
        test_start = test_end - validation_days
        train_end = test_start - gap_days
        if train_end < 60 or test_start < 0:
            continue
        train_cut = unique[train_end - 1]
        test_dates = unique[test_start:test_end]
        train_idx = df.index[dates <= train_cut]
        test_idx = df.index[dates.isin(test_dates)]
        if len(train_idx) < 100 or len(test_idx) < 10:
            continue
        folds.append({
            "fold": len(folds) + 1,
            "train_cutoff": str(pd.Timestamp(train_cut).date()),
            "test_start": str(pd.Timestamp(test_dates[0]).date()),
            "test_end": str(pd.Timestamp(test_dates[-1]).date()),
            "train_idx": train_idx,
            "test_idx": test_idx,
        })
    if not folds:
        # Fallback: chronological 70/30 split.
        cut = int(len(unique) * 0.7)
        train_cut = unique[cut - 1]
        train_idx = df.index[dates <= train_cut]
        test_idx = df.index[dates > train_cut]
        folds.append({
            "fold": 1,
            "train_cutoff": str(pd.Timestamp(train_cut).date()),
            "test_start": str(pd.Timestamp(unique[cut]).date()),
            "test_end": str(pd.Timestamp(unique[-1]).date()),
            "train_idx": train_idx,
            "test_idx": test_idx,
        })
    return folds


def _context_indices(df: pd.DataFrame, test_idx: pd.Index, seq_len: int) -> pd.Index:
    """Add a warm-up window before the test block for sequence models."""
    pos = df.index.get_indexer(test_idx)
    start = max(0, int(pos.min()) - seq_len)
    end = int(pos.max()) + 1
    return df.index[start:end]


# ---------------------------------------------------------------- selection
def run_model_selection(
    df: pd.DataFrame,
    config: Dict,
    output_dir: str | Path,
    model_names: Sequence[str] | None = None,
    max_folds: int | None = None,
) -> Dict[str, object]:
    """Fit and evaluate all requested models with rolling-origin validation."""
    out = ensure_dir(output_dir)
    ms = config["model_selection"]
    model_names = list(model_names or ms["models"])
    folds = rolling_origin_folds(
        df,
        n_folds=int(ms["folds"]["n_folds"]),
        validation_days=int(ms["folds"]["validation_days"]),
        gap_days=int(ms["folds"]["gap_days"]),
    )
    if max_folds:
        folds = folds[:max_folds]
    if not folds:
        raise RuntimeError("No valid rolling-origin folds were created")

    factories = model_factories()
    feature_columns = list(FEATURE_COLUMNS)
    if not feature_columns:
        raise RuntimeError("build_features() must be called before model selection")
    seq_len = int(ms["features"]["sequence_length"])

    metric_rows: List[Dict] = []
    pred_rows: List[pd.DataFrame] = []
    fitted_names: Dict[str, str] = {}

    for fold in folds:
        train = df.loc[fold["train_idx"]].copy()
        test = df.loc[fold["test_idx"]].copy()
        context_idx = _context_indices(df, test.index, seq_len)
        context = df.loc[context_idx].copy()

        prep = FeaturePreprocessor(feature_columns).fit(train)
        train_p = prep.transform(train)
        context_p = prep.transform(context)
        feats = feature_list_with_missing_flags(feature_columns)

        print(f"\n[fold {fold['fold']}] train={len(train):,} test={len(test):,} cutoff={fold['train_cutoff']}")
        for requested in model_names:
            if requested not in factories:
                print(f"  skipping unknown model {requested}")
                continue
            try:
                model = factories[requested]()
                model.fit(train_p, feats)
                pred_context = model.predict(context_p)
                pred_context.index = context.index
                pred = pred_context.loc[test.index].copy()
                fitted_names[requested] = model.name
                eval_df = test.copy()
                for c in pred.columns:
                    eval_df[c] = pred[c].to_numpy()
                metrics = evaluate_frame(eval_df)
                for target, vals in metrics.items():
                    metric_rows.append({
                        "model": requested,
                        "fitted_name": model.name,
                        "fold": fold["fold"],
                        "train_cutoff": fold["train_cutoff"],
                        "test_start": fold["test_start"],
                        "test_end": fold["test_end"],
                        "target": target,
                        **vals,
                    })
                keep = ["date", "site_id", "plot_id", "season_id", "crop",
                        "target_theta_1d", "target_nutrient_1d", "event_theta30_2d",
                        "event_nutrient_stress_7d", "model", "fold"] + list(pred.columns)
                eval_df["model"] = requested
                eval_df["fold"] = fold["fold"]
                pred_rows.append(eval_df[keep].copy())
                print(f"  {requested:12s} -> {model.name:16s} done")
            except Exception as exc:
                print(f"  {requested:12s} FAILED: {exc}")
                metric_rows.append({
                    "model": requested, "fitted_name": "FAILED", "fold": fold["fold"],
                    "train_cutoff": fold["train_cutoff"], "test_start": fold["test_start"],
                    "test_end": fold["test_end"], "target": "all", "n": 0,
                    "error": str(exc),
                })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out / "fold_metrics.csv", index=False)
    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    if not preds_df.empty:
        preds_df.to_csv(out / "predictions.csv", index=False)

    summary = summarize_metrics(metrics_df)
    summary.to_csv(out / "model_summary.csv", index=False)
    ranking = rank_models(summary)
    ranking.to_csv(out / "model_ranking.csv", index=False)
    selection = {
        "selected_model": str(ranking.iloc[0]["model"]) if not ranking.empty else None,
        "fitted_name": fitted_names.get(str(ranking.iloc[0]["model"]), "") if not ranking.empty else "",
        "composite_rank": float(ranking.iloc[0]["composite_rank"]) if not ranking.empty else None,
        "folds": len(folds),
        "n_folds": len(folds),
        "model_names": model_names,
        "fitted_names": fitted_names,
        "primary_metric": ms.get("primary_metric", "crps"),
    }
    with (out / "selected_model.json").open("w", encoding="utf-8") as fh:
        json.dump(selection, fh, indent=2)

    dm = pairwise_dm(preds_df) if not preds_df.empty else pd.DataFrame()
    if not dm.empty:
        dm.to_csv(out / "diebold_mariano.csv", index=False)

    return {
        "metrics": metrics_df,
        "summary": summary,
        "ranking": ranking,
        "selection": selection,
        "predictions": preds_df,
        "dm": dm,
        "folds": folds,
    }


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric across folds."""
    if metrics.empty:
        return metrics
    value_cols = [c for c in metrics.columns if c not in ("model", "fitted_name", "fold", "train_cutoff", "test_start", "test_end", "target", "error")]
    rows = []
    for (model, fitted, target), group in metrics.groupby(["model", "fitted_name", "target"], dropna=False):
        row = {"model": model, "fitted_name": fitted, "target": target, "n_folds": int(group["fold"].nunique())}
        for c in value_cols:
            if c == "n":
                row["n"] = float(group[c].mean())
            elif c in group:
                row[f"{c}_mean"] = float(group[c].mean())
                row[f"{c}_sd"] = float(group[c].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def rank_models(summary: pd.DataFrame) -> pd.DataFrame:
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


# ---------------------------------------------------------------- DM tests
def diebold_mariano(loss1: np.ndarray, loss2: np.ndarray, h: int = 1) -> Tuple[float, float]:
    d = np.asarray(loss1, float) - np.asarray(loss2, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    mean_d = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=1))
    var = gamma0
    for lag in range(1, h):
        gamma = float(np.cov(d[lag:], d[:-lag], ddof=1)[0, 1]) if n > lag + 2 else 0.0
        var += 2 * (1 - lag / h) * gamma
    if var <= 0:
        return float("nan"), float("nan")
    stat = mean_d / math.sqrt(var / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(p)


def pairwise_dm(preds: pd.DataFrame) -> pd.DataFrame:
    """Pairwise DM tests on squared error (regression) or Brier loss (binary)."""
    rows = []
    if preds.empty:
        return pd.DataFrame()
    key = ["fold", "date", "plot_id", "season_id"]
    for target in ("theta_1d", "nutrient_1d", "theta30_2d", "nutrient_stress_7d"):
        if target == "theta_1d":
            ycol, pcol = "target_theta_1d", "pred_theta_1d"
        elif target == "nutrient_1d":
            ycol, pcol = "target_nutrient_1d", "pred_nutrient_1d"
        elif target == "theta30_2d":
            ycol, pcol = "event_theta30_2d", "prob_theta30_2d"
        else:
            ycol, pcol = "event_nutrient_stress_7d", "prob_nutrient_stress_7d"
        sub = preds.dropna(subset=[ycol, pcol])
        if sub.empty:
            continue
        models = sorted(sub["model"].unique())
        for i, m1 in enumerate(models):
            for m2 in models[i + 1:]:
                a = sub[sub["model"] == m1].set_index(key)
                b = sub[sub["model"] == m2].set_index(key)
                common = a.index.intersection(b.index)
                if len(common) < 30:
                    continue
                a, b = a.loc[common], b.loc[common]
                if target in ("theta_1d", "nutrient_1d"):
                    l1 = (a[ycol].to_numpy(float) - a[pcol].to_numpy(float)) ** 2
                    l2 = (b[ycol].to_numpy(float) - b[pcol].to_numpy(float)) ** 2
                else:
                    l1 = (a[ycol].to_numpy(float) - a[pcol].to_numpy(float)) ** 2
                    l2 = (b[ycol].to_numpy(float) - b[pcol].to_numpy(float)) ** 2
                stat, p = diebold_mariano(l1, l2, h=7)
                rows.append({"target": target, "model_a": m1, "model_b": m2,
                             "dm_stat": stat, "p_value": p, "n": len(common)})
    return pd.DataFrame(rows)
