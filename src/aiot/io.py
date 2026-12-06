"""Dataset loading, validation and artefact helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .config import ensure_dir

REQUIRED_COLUMNS = [
    "date", "site_id", "plot_id", "season_id", "crop", "growth_stage",
    "days_after_planting", "soil_moisture", "soil_temp_c", "soil_ec_ds_m",
    "soil_ph", "n_index", "p_index", "k_index", "nutrient_index",
    "air_temp_c", "humidity_pct", "rain_mm", "et0_mm",
    "et0_forecast_1d", "rain_forecast_1d", "et0_forecast_2d", "rain_forecast_2d",
    "et0_forecast_7d_mean", "rain_forecast_7d_sum",
    "irrigation_mm", "fertigation_n_frac", "fertigation_p_frac", "fertigation_k_frac",
    "theta_true", "nutrient_true", "water_stress", "nutrient_stress",
    "target_theta_1d", "target_nutrient_1d", "event_theta30_2d",
    "event_nutrient_stress_7d", "horizon_complete",
]


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["plot_id", "season_id", "date"]).reset_index(drop=True)


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a structured data-quality report rather than raising."""
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    report: Dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_required_columns": missing_required,
        "duplicate_rows": int(df.duplicated(subset=["plot_id", "season_id", "date"]).sum()),
        "date_min": str(df["date"].min().date()) if "date" in df else None,
        "date_max": str(df["date"].max().date()) if "date" in df else None,
        "n_sites": int(df["site_id"].nunique()) if "site_id" in df else 0,
        "n_plots": int(df["plot_id"].nunique()) if "plot_id" in df else 0,
        "n_seasons": int(df["season_id"].nunique()) if "season_id" in df else 0,
        "sensor_missing_rate": {},
        "target_missing_rate": {},
        "out_of_range": {},
    }
    for col in ("soil_moisture", "nutrient_index", "soil_ph"):
        if col in df:
            report["sensor_missing_rate"][col] = float(df[col].isna().mean())
    for col in ("target_theta_1d", "target_nutrient_1d", "event_theta30_2d", "event_nutrient_stress_7d"):
        if col in df:
            report["target_missing_rate"][col] = float(df[col].isna().mean())
    checks = {
        "soil_moisture": (0.0, 1.0),
        "nutrient_index": (0.0, 1.5),
        "soil_ph": (3.0, 10.0),
        "humidity_pct": (0.0, 100.0),
        "rain_mm": (0.0, 500.0),
    }
    for col, (lo, hi) in checks.items():
        if col in df:
            series = df[col].dropna()
            report["out_of_range"][col] = int(((series < lo) | (series > hi)).sum())
    report["ok"] = not missing_required and report["duplicate_rows"] == 0
    return report


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)
    return path


def season_split(df: pd.DataFrame, holdout_seasons: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = df["season_id"].isin(list(holdout_seasons))
    return df.loc[~mask].copy(), df.loc[mask].copy()


def latest_dataset(data_dir: str | Path) -> Path:
    files = sorted(Path(data_dir).glob("aiot_sim_seed*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No simulated dataset found in {data_dir}")
    return files[-1]


def concat_datasets(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [load_dataset(p) for p in paths]
    if not frames:
        raise ValueError("No datasets supplied")
    return pd.concat(frames, ignore_index=True)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Cheap deterministic fingerprint for experiment provenance."""
    import hashlib

    payload = f"{len(df)}|{df['date'].min()}|{df['date'].max()}|{df['plot_id'].nunique()}|{df['season_id'].nunique()}"
    payload += f"|{float(df['soil_moisture'].mean()):.6f}|{float(df['nutrient_index'].mean()):.6f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
