"""Physically grounded daily simulation of soil water, nutrients and crop stress.

The simulator is deliberately explicit about its data-generating process so that
model-comparison experiments are reproducible and can be reported transparently
in a journal article. It is not a crop-growth model; it is a stochastic
soil-water/nutrient process with crop-stage-dependent demand, designed to create
realistic forecasting problems for AIoT model selection.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .config import ensure_dir


@dataclass(frozen=True)
class CropParams:
    name: str
    kc_initial: float
    kc_mid: float
    kc_late: float
    root_depth_m: float
    season_days: int
    nutrient_demand: float


CROP_PARAMS: Dict[str, CropParams] = {
    "capsicum": CropParams("capsicum", 0.60, 1.05, 0.90, 0.35, 150, 1.00),
    "summer_tomato": CropParams("summer_tomato", 0.70, 1.15, 0.85, 0.40, 140, 1.15),
}


@dataclass
class SiteParams:
    id: str
    name: str
    field_capacity: float
    wilting_point: float
    saturation: float
    initial_moisture: float
    initial_nutrient: float


def _kc_for_day(crop: CropParams, day: int) -> float:
    """Piecewise crop coefficient curve."""
    progress = np.clip(day / max(crop.season_days - 1, 1), 0.0, 1.0)
    if progress < 0.20:
        return crop.kc_initial
    if progress < 0.50:
        w = (progress - 0.20) / 0.30
        return crop.kc_initial + w * (crop.kc_mid - crop.kc_initial)
    if progress < 0.85:
        return crop.kc_mid
    w = (progress - 0.85) / 0.15
    return crop.kc_mid + w * (crop.kc_late - crop.kc_mid)


def _growth_stage(crop: CropParams, day: int) -> str:
    progress = day / max(crop.season_days - 1, 1)
    if progress < 0.20:
        return "seedling"
    if progress < 0.50:
        return "vegetative"
    if progress < 0.85:
        return "flowering_fruiting"
    return "maturity"


def _nutrient_demand(crop: CropParams, day: int) -> float:
    progress = np.clip(day / max(crop.season_days - 1, 1), 0.0, 1.0)
    # Demand rises to a broad peak during vegetative growth and fruiting.
    return crop.nutrient_demand * (0.35 + 0.85 * np.sin(np.pi * min(progress * 1.15, 1.0)))


def generate_weather(
    start: str | pd.Timestamp,
    days: int,
    crop: str,
    site: SiteParams,
    rng: np.random.Generator,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Generate daily weather and imperfect weather forecasts."""
    dates = pd.date_range(pd.Timestamp(start), periods=days, freq="D")
    doy = dates.day_of_year.to_numpy()
    monsoon = ((doy >= 150) & (doy <= 300)).astype(float)

    w = cfg["weather"]
    et0 = (
        w["et0_base_mm"]
        + w["et0_seasonal_amplitude_mm"] * np.sin(2 * np.pi * (doy - 100) / 365.0)
        + (0.35 if crop == "summer_tomato" else 0.0)
    )
    # AR(1) weather noise.
    noise = np.zeros(days, dtype=float)
    for i in range(1, days):
        noise[i] = w["et0_ar1"] * noise[i - 1] + rng.normal(0, w["et0_noise_sd"])
    et0 = np.clip(et0 + noise, 1.0, 9.5)

    wet_prob = w["rain_wet_prob_dry"] + monsoon * (
        w["rain_wet_prob_monsoon"] - w["rain_wet_prob_dry"]
    )
    wet = np.zeros(days, dtype=bool)
    state = False
    for i in range(days):
        p = min(0.95, wet_prob[i] * (1.45 if state else 1.0))
        state = bool(rng.random() < p)
        wet[i] = state
    rain = np.zeros(days, dtype=float)
    for i in range(days):
        if wet[i]:
            rain[i] = float(
                rng.gamma(w["rain_shape"], w["rain_mean_mm"] / w["rain_shape"])
            )
    rain = np.clip(rain, 0.0, 120.0)

    temperature = (
        w["temperature_base_c"]
        + w["temperature_amplitude_c"] * np.sin(2 * np.pi * (doy - 200) / 365.0)
        + rng.normal(0, 0.9, days)
    )
    humidity = np.clip(
        w["humidity_base_pct"] - 1.6 * (temperature - w["temperature_base_c"])
        + rng.normal(0, 4.0, days),
        35.0,
        98.0,
    )

    def _next_or_current(arr: np.ndarray, i: int) -> float:
        return float(arr[i + 1]) if i + 1 < len(arr) else float(arr[i])

    et0_f1, rain_f1, et0_f2, rain_f2, et0_f7, rain_f7 = [], [], [], [], [], []
    fs = cfg["sensor"]
    for i in range(days):
        n1 = _next_or_current(et0, i) * float(np.exp(rng.normal(0, fs["forecast_et0_noise_sd"])))
        r1 = _next_or_current(rain, i)
        if r1 > 0:
            r1 *= float(np.exp(rng.normal(0, fs["forecast_rain_noise_sd"])))
        n2 = float(np.mean([_next_or_current(et0, min(i + 1, days - 1)), _next_or_current(et0, min(i + 2, days - 1))]))
        r2 = float(np.sum([_next_or_current(rain, min(i + 1, days - 1)), _next_or_current(rain, min(i + 2, days - 1))]))
        n7 = float(np.mean([_next_or_current(et0, min(i + j, days - 1)) for j in range(1, 8)]))
        r7 = float(np.sum([_next_or_current(rain, min(i + j, days - 1)) for j in range(1, 8)]))
        et0_f1.append(max(0.0, n1)); rain_f1.append(max(0.0, r1))
        et0_f2.append(max(0.0, n2 * float(np.exp(rng.normal(0, fs["forecast_et0_noise_sd"])))))
        rain_f2.append(max(0.0, r2 * float(np.exp(rng.normal(0, fs["forecast_rain_noise_sd"])))))
        et0_f7.append(max(0.0, n7 * float(np.exp(rng.normal(0, fs["forecast_et0_noise_sd"])))))
        rain_f7.append(max(0.0, r7 * float(np.exp(rng.normal(0, fs["forecast_rain_noise_sd"])))))

    return pd.DataFrame(
        {
            "date": dates,
            "site_id": site.id,
            "et0_mm": et0,
            "rain_mm": rain,
            "air_temp_c": temperature,
            "humidity_pct": humidity,
            "et0_forecast_1d": et0_f1,
            "rain_forecast_1d": rain_f1,
            "et0_forecast_2d": et0_f2,
            "rain_forecast_2d": rain_f2,
            "et0_forecast_7d_mean": et0_f7,
            "rain_forecast_7d_sum": rain_f7,
        }
    )


class PlotSimulator:
    """Stateful daily soil-water/nutrient simulator for one plot-season."""

    def __init__(
        self,
        site: SiteParams,
        crop: str,
        weather: pd.DataFrame,
        seed: int,
        sensor_cfg: Dict[str, Any],
        management_cfg: Dict[str, Any],
        reward_cfg: Dict[str, Any] | None = None,
    ):
        self.site = site
        self.crop = CROP_PARAMS[crop]
        self.weather = weather.reset_index(drop=True)
        self.rng = np.random.default_rng(seed)
        self.sensor_cfg = sensor_cfg
        self.management_cfg = management_cfg
        self.reward_cfg = reward_cfg or {
            "adequacy_weight": 1.0,
            "water_saving_weight": 0.30,
            "nutrient_saving_weight": 0.20,
            "cost_weight": 0.20,
            "stress_penalty": 0.80,
        }
        self.moisture_bias = float(self.rng.normal(0, sensor_cfg["moisture_bias_sd"]))
        self.nutrient_bias = float(self.rng.normal(0, sensor_cfg["nutrient_bias_sd"]))
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.day = 0
        self.theta = float(np.clip(self.site.initial_moisture, self.site.wilting_point, self.site.saturation))
        self.n_idx = float(self.site.initial_nutrient)
        self.p_idx = float(min(1.0, self.site.initial_nutrient + 0.03))
        self.k_idx = float(min(1.0, self.site.initial_nutrient + 0.05))
        self.weekly_water = 0.0
        self.weekly_nutrient = 0.0
        return self.observe()

    @property
    def nutrient_index(self) -> float:
        return float(min(self.n_idx, self.p_idx, self.k_idx))

    def _weather_row(self) -> pd.Series:
        return self.weather.iloc[min(self.day, len(self.weather) - 1)]

    def observe(self) -> Dict[str, Any]:
        row = self._weather_row()
        fs = self.sensor_cfg
        theta_obs = self.theta + self.moisture_bias + self.rng.normal(0, fs["moisture_noise_sd"])
        nut_obs = self.nutrient_index + self.nutrient_bias + self.rng.normal(0, fs["nutrient_noise_sd"])
        ec = 1.1 + 1.4 * (1.0 - self.nutrient_index) + self.rng.normal(0, fs["ec_noise_sd"])
        ph = 6.5 + self.rng.normal(0, fs["ph_noise_sd"])
        soil_temp = float(row["air_temp_c"]) + 1.5 + self.rng.normal(0, 0.4)

        obs = {
            "timestamp": pd.Timestamp(row["date"]) + pd.Timedelta(hours=14),
            "date": pd.Timestamp(row["date"]),
            "site_id": self.site.id,
            "crop": self.crop.name,
            "day": self.day,
            "days_after_planting": self.day,
            "growth_stage": _growth_stage(self.crop, self.day),
            "soil_moisture": float(np.clip(theta_obs, 0.02, 0.60)),
            "soil_temp_c": float(soil_temp),
            "soil_ec_ds_m": float(max(0.0, ec)),
            "soil_ph": float(np.clip(ph, 4.5, 8.5)),
            "n_index": float(np.clip(self.n_idx + self.rng.normal(0, 0.02), 0, 1)),
            "p_index": float(np.clip(self.p_idx + self.rng.normal(0, 0.02), 0, 1)),
            "k_index": float(np.clip(self.k_idx + self.rng.normal(0, 0.02), 0, 1)),
            "nutrient_index": float(np.clip(nut_obs, 0, 1)),
            "air_temp_c": float(row["air_temp_c"]),
            "humidity_pct": float(row["humidity_pct"]),
            "rain_mm": float(row["rain_mm"]),
            "et0_mm": float(row["et0_mm"]),
            "et0_forecast_1d": float(row["et0_forecast_1d"]),
            "rain_forecast_1d": float(row["rain_forecast_1d"]),
            "et0_forecast_2d": float(row["et0_forecast_2d"]),
            "rain_forecast_2d": float(row["rain_forecast_2d"]),
            "et0_forecast_7d_mean": float(row["et0_forecast_7d_mean"]),
            "rain_forecast_7d_sum": float(row["rain_forecast_7d_sum"]),
            "theta_true": float(self.theta),
            "nutrient_true": float(self.nutrient_index),
            "water_stress": int(self.theta <= self.site.wilting_point + 0.05),
            "nutrient_stress": int(self.nutrient_index < 0.35),
        }
        # Sensor drop-outs are independent across variables.
        for col in ("soil_moisture", "soil_temp_c", "soil_ec_ds_m", "soil_ph", "nutrient_index"):
            if self.rng.random() < fs["missing_rate"]:
                obs[col] = np.nan
        return obs

    def _transition(
        self, water_mm: float, n_frac: float, p_frac: float, k_frac: float
    ) -> Dict[str, Any]:
        """Pure one-day transition used by both step() and preview_action()."""
        row = self._weather_row()
        fc = self.site.field_capacity
        wp = self.site.wilting_point
        sat = self.site.saturation
        kc = _kc_for_day(self.crop, self.day)
        ks = float(np.clip((self.theta - wp) / max(fc - wp, 1e-6), 0.0, 1.0))
        et_a = float(row["et0_mm"]) * kc * ks
        root_mm = self.crop.root_depth_m * 1000.0

        # Water balance, all terms in mm over the root zone.
        infiltration = min(float(row["rain_mm"]) + water_mm, 80.0)
        runoff = max(0.0, float(row["rain_mm"]) - 40.0) * 0.25
        theta_after = self.theta + (infiltration - runoff - et_a) / root_mm
        drainage = max(0.0, theta_after - fc) * root_mm * 0.80
        theta_after -= drainage / root_mm
        theta_new = float(np.clip(theta_after, wp * 0.85, sat))

        # Nutrient pools: mineralisation, crop uptake, leaching, fertigation.
        demand = _nutrient_demand(self.crop, self.day)
        uptake_scale = 0.0395 * demand * (0.45 + 0.55 * ks)
        leach = max(0.0, drainage - 2.0) * 0.0018
        n_new = float(np.clip(self.n_idx + 0.0018 - uptake_scale * self.n_idx - leach * self.n_idx + 0.028 * n_frac, 0, 1))
        p_new = float(np.clip(self.p_idx + 0.0010 - 0.0115 * demand * self.p_idx - leach * 0.6 * self.p_idx + 0.020 * p_frac, 0, 1))
        k_new = float(np.clip(self.k_idx + 0.0014 - 0.0145 * demand * self.k_idx - leach * 0.8 * self.k_idx + 0.024 * k_frac, 0, 1))
        nutrient_new = float(min(n_new, p_new, k_new))

        water_stress = int(theta_new <= wp + 0.05)
        nutrient_stress = int(nutrient_new < 0.35)
        adequacy = 1.0 - 0.5 * (water_stress + nutrient_stress)
        water_saving = max(0.0, (8.0 - water_mm) / 8.0)
        nutrient_saving = max(0.0, 1.0 - n_frac)
        cost = 0.15 * (water_mm / 12.0) + 0.10 * n_frac
        reward = (
            self.reward_cfg["adequacy_weight"] * adequacy
            + self.reward_cfg["water_saving_weight"] * water_saving
            + self.reward_cfg["nutrient_saving_weight"] * nutrient_saving
            - self.reward_cfg["cost_weight"] * cost
            - self.reward_cfg["stress_penalty"] * float(water_stress or nutrient_stress)
        )
        return {
            "theta": theta_new,
            "n_idx": n_new,
            "p_idx": p_new,
            "k_idx": k_new,
            "nutrient_index": nutrient_new,
            "water_stress": water_stress,
            "nutrient_stress": nutrient_stress,
            "ks": ks,
            "drainage_mm": drainage,
            "reward": float(reward),
        }

    def preview_action(
        self,
        water_mm: float,
        n_frac: float,
        p_frac: float | None = None,
        k_frac: float | None = None,
    ) -> float:
        """Return the immediate reward of an action without changing state."""
        p_frac = n_frac if p_frac is None else p_frac
        k_frac = n_frac if k_frac is None else k_frac
        return float(self._transition(water_mm, n_frac, p_frac, k_frac)["reward"])

    def step(self, water_mm: float, n_frac: float, p_frac: float, k_frac: float) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply one day's irrigation/fertigation and advance the state."""
        tr = self._transition(water_mm, n_frac, p_frac, k_frac)
        self.theta = tr["theta"]
        self.n_idx = tr["n_idx"]
        self.p_idx = tr["p_idx"]
        self.k_idx = tr["k_idx"]

        self.weekly_water = max(0.0, self.weekly_water + water_mm)
        self.weekly_nutrient = max(0.0, self.weekly_nutrient + n_frac)
        if self.day % 7 == 6:
            self.weekly_water = 0.0
            self.weekly_nutrient = 0.0

        self.day += 1
        done = self.day >= len(self.weather)
        obs = self.observe() if not done else {}
        info = {
            "water_stress": tr["water_stress"],
            "nutrient_stress": tr["nutrient_stress"],
            "ks": tr["ks"],
            "drainage_mm": tr["drainage_mm"],
            "nutrient_index_true": tr["nutrient_index"],
            "theta_true": self.theta,
        }
        return obs, tr["reward"], done, info

def _behavior_action(obs: Dict[str, Any], cfg: Dict[str, Any], rng: np.random.Generator) -> Tuple[float, float, float, float]:
    """Stochastic rule-based behaviour policy that creates action overlap."""
    theta = obs["soil_moisture"]
    nutrient = obs["nutrient_index"]
    if np.isnan(theta):
        theta = 0.25
    if np.isnan(nutrient):
        nutrient = 0.55
    water_options = cfg["management"]["irrigation_options_mm"]
    nutrient_options = cfg["management"]["nutrient_options_frac"]

    if theta < 0.20:
        water = 12.0
    elif theta < 0.25:
        water = 8.0
    elif theta < 0.29:
        water = float(rng.choice([0.0, 4.0, 8.0]))
    else:
        water = 0.0
    if nutrient < 0.30:
        nfrac = 1.0
    elif nutrient < 0.45:
        nfrac = 0.5
    else:
        nfrac = 0.0

    if rng.random() < cfg["management"]["behavior_exploration"]:
        water = float(rng.choice(water_options))
        nfrac = float(rng.choice(nutrient_options))
    return float(water), float(nfrac), float(nfrac), float(nfrac)


def simulate_dataset(
    config: Dict[str, Any],
    seed: int | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Simulate one complete multi-site, multi-season dataset."""
    sim_cfg = config["simulation"]
    seed = int(seed if seed is not None else config["project"]["random_seed"])
    rng = np.random.default_rng(seed)
    sites = [SiteParams(**s) for s in sim_cfg["sites"]]
    rows: List[Dict[str, Any]] = []

    for site in sites:
        for plot_no in range(int(sim_cfg["plots_per_site"])):
            plot_id = f"{site.id}_P{plot_no + 1:02d}"
            for season in sim_cfg["seasons"]:
                crop = season["crop"]
                weather = generate_weather(
                    season["start"], int(season["days"]), crop, site, rng, sim_cfg
                )
                weather["season_id"] = season["id"]
                sim = PlotSimulator(
                    site=site,
                    crop=crop,
                    weather=weather,
                    seed=int(rng.integers(0, 2**31 - 1)),
                    sensor_cfg=sim_cfg["sensor"],
                    management_cfg=sim_cfg,
                )
                obs = sim.reset()
                for _ in range(int(season["days"])):
                    water, nfrac, pfrac, kfrac = _behavior_action(obs, sim_cfg, rng)
                    obs["season_id"] = season["id"]
                    obs["plot_id"] = plot_id
                    obs["irrigation_mm"] = water
                    obs["fertigation_n_frac"] = nfrac
                    obs["fertigation_p_frac"] = pfrac
                    obs["fertigation_k_frac"] = kfrac
                    rows.append(obs)
                    obs, reward, done, info = sim.step(water, nfrac, pfrac, kfrac)
                    if done:
                        break
                if verbose:
                    print(f"  simulated {plot_id} / {season['id']}")

    df = pd.DataFrame(rows)
    df = _add_targets(df)
    df = df.sort_values(["site_id", "plot_id", "date", "day"]).reset_index(drop=True)
    if output_dir is not None:
        out = ensure_dir(output_dir)
        path = Path(out) / f"aiot_sim_seed{seed}.csv"
        df.to_csv(path, index=False)
        manifest = {
            "seed": seed,
            "n_rows": int(len(df)),
            "n_plots": int(df["plot_id"].nunique()),
            "n_seasons": int(df["season_id"].nunique()),
            "date_min": str(df["date"].min().date()),
            "date_max": str(df["date"].max().date()),
            "event_theta30_2d_rate": float(df["event_theta30_2d"].mean()),
            "event_nutrient_stress_7d_rate": float(df["event_nutrient_stress_7d"].mean()),
            "config": sim_cfg,
        }
        with (Path(out) / f"manifest_seed{seed}.json").open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, default=str)
        if verbose:
            print(f"  wrote {path} ({len(df):,} rows)")
    return df


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create forecast targets strictly from future states within each plot-season."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["plot_id", "season_id", "date"]).reset_index(drop=True)
    keys = ["plot_id", "season_id"]

    df["target_theta_1d"] = df.groupby(keys, group_keys=False)["theta_true"].shift(-1)
    df["target_nutrient_1d"] = df.groupby(keys, group_keys=False)["nutrient_true"].shift(-1)
    df["future_theta_2d"] = df.groupby(keys, group_keys=False)["theta_true"].shift(-2)
    df["event_theta30_2d"] = (df["future_theta_2d"] >= 0.30).astype(float)
    df["future_nutrient_stress"] = df.groupby(keys, group_keys=False)["nutrient_stress"].shift(-1)
    # A 7-day stress event: any nutrient-stress day in the NEXT seven days.
    stress = df.groupby(keys, group_keys=False)["nutrient_stress"]
    forward_max = None
    for step in range(1, 8):
        shifted = stress.shift(-step)
        forward_max = shifted if forward_max is None else np.maximum(forward_max, shifted)
    df["event_nutrient_stress_7d"] = pd.Series(forward_max, index=df.index).astype(float)
    # Incomplete horizons are not used for supervised fitting.
    last_day = df.groupby(keys)["date"].transform("max")
    df["horizon_complete"] = (last_day - df["date"]).dt.days >= 7
    df["target_theta_1d"] = df["target_theta_1d"].where(df["horizon_complete"])
    df["target_nutrient_1d"] = df["target_nutrient_1d"].where(df["horizon_complete"])
    df["event_theta30_2d"] = df["event_theta30_2d"].where(df["horizon_complete"])
    df["event_nutrient_stress_7d"] = df["event_nutrient_stress_7d"].where(df["horizon_complete"])
    return df


def simulate_replicates(
    config: Dict[str, Any], output_dir: str | Path, seeds: Iterable[int] | None = None
) -> List[Path]:
    """Simulate several independent replicates for Monte Carlo evaluation."""
    seeds = list(seeds or config["simulation"]["seeds"])
    out = ensure_dir(output_dir)
    paths = []
    for seed in seeds:
        df = simulate_dataset(config, seed=seed, output_dir=out)
        paths.append(Path(out) / f"aiot_sim_seed{seed}.csv")
    return paths
