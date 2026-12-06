"""Contextual-bandit irrigation and fertigation with a hard safety shield.

The decision problem is a finite-action contextual bandit.  Each day the
controller observes the soil/crop/weather context ``x_t``, selects one of the
12 joint water x nutrient actions, optionally passes it through an agronomic
safety shield, and receives the adequacy-minus-cost reward defined by the
simulator.  The module implements LinUCB, Thompson sampling, epsilon-greedy and
three non-learning baselines, an exact one-step oracle for regret, and
inverse-propensity / doubly-robust off-policy estimators.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .config import ensure_dir
from .simulation import CROP_PARAMS, PlotSimulator, SiteParams, generate_weather

# ---------------------------------------------------------------------------
# Action space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    index: int
    water_mm: float
    nutrient_frac: float

    @property
    def label(self) -> str:
        return f"W{self.water_mm:g}_N{self.nutrient_frac:g}"


def build_action_space(config: Dict[str, Any]) -> List[Arm]:
    mg = config["simulation"]["management"]
    arms: List[Arm] = []
    for water in mg["irrigation_options_mm"]:
        for nutrient in mg["nutrient_options_frac"]:
            arms.append(Arm(len(arms), float(water), float(nutrient)))
    return arms


def arm_lookup(arms: Sequence[Arm]) -> Dict[Tuple[float, float], Arm]:
    return {(round(a.water_mm, 6), round(a.nutrient_frac, 6)): a for a in arms}


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

CONTEXT_NAMES = [
    "bias",
    "theta",
    "moisture_deficit",
    "nutrient",
    "nutrient_deficit",
    "season_progress",
    "stage",
    "rain_forecast_1d",
    "et0_forecast_1d",
    "water_balance_7d",
    "p_theta30",
    "p_nutrient_stress",
    "p_theta30_x_deficit",
    "crop_tomato",
    "days_since_irrigation",
    "weekly_water_used",
]


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


class RiskHeuristic:
    """Interpretable stand-in risk signal when no fitted model is supplied.

    It is a monotone function of the soil-moisture deficit, the nutrient deficit
    and the short-range weather forecast.  In the full pipeline the selected
    forecasting model replaces it through ``ModelRiskAdapter``.
    """

    def __call__(self, obs: Dict[str, Any], site: SiteParams) -> Tuple[float, float]:
        fc, wp = site.field_capacity, site.wilting_point
        theta = obs.get("soil_moisture")
        nutrient = obs.get("nutrient_index")
        theta = 0.5 * fc if theta is None or not np.isfinite(theta) else float(theta)
        nutrient = 0.55 if nutrient is None or not np.isfinite(nutrient) else float(nutrient)
        deficit = max(0.0, fc - theta) / max(fc - wp, 1e-6)
        rain1 = float(obs.get("rain_forecast_1d", 0.0) or 0.0)
        et01 = float(obs.get("et0_forecast_1d", 4.0) or 4.0)
        p_theta = _sigmoid(4.2 * (deficit - 0.62) + 0.05 * et01 - 0.12 * rain1)
        p_nutrient = _sigmoid(7.0 * (0.50 - nutrient) + 0.6 * max(0.0, deficit - 0.5))
        return float(np.clip(p_theta, 0.001, 0.999)), float(np.clip(p_nutrient, 0.001, 0.999))


def build_context(
    obs: Dict[str, Any],
    site: SiteParams,
    risk: Tuple[float, float],
    stage_ordinal: float,
    season_progress: float,
    days_since_irrigation: float,
    weekly_water: float,
) -> np.ndarray:
    """Scale every context component to roughly [-1, 1] for stable LinUCB."""
    fc, wp = site.field_capacity, site.wilting_point
    theta = obs.get("soil_moisture")
    nutrient = obs.get("nutrient_index")
    theta = 0.5 * fc if theta is None or not np.isfinite(theta) else float(theta)
    nutrient = 0.55 if nutrient is None or not np.isfinite(nutrient) else float(nutrient)
    deficit = float(np.clip((fc - theta) / max(fc - wp, 1e-6), -1.0, 1.5))
    p_theta, p_nutrient = risk
    x = np.array(
        [
            1.0,
            (theta - 0.5 * (fc + wp)) / max(fc - wp, 1e-6),
            deficit,
            (nutrient - 0.55) * 2.0,
            float(np.clip((0.52 - nutrient) * 2.5, -1.0, 1.2)),
            float(season_progress),
            float(stage_ordinal) / 3.0,
            float(obs.get("rain_forecast_1d", 0.0) or 0.0) / 10.0,
            float(obs.get("et0_forecast_1d", 4.0) or 4.0) / 6.0,
            float(obs.get("rain_forecast_7d_sum", 0.0) or 0.0) / 50.0
            - float(obs.get("et0_forecast_7d_mean", 4.0) or 4.0) / 8.0,
            (p_theta - 0.5) * 2.0,
            (p_nutrient - 0.5) * 2.0,
            (p_theta - 0.5) * 2.0 * np.clip(deficit, 0.0, 1.0),
            1.0 if obs.get("crop") == "summer_tomato" else 0.0,
            float(np.clip(days_since_irrigation, 0, 14)) / 14.0,
            float(np.clip(weekly_water, 0, 70)) / 70.0,
        ],
        dtype=float,
    )
    return np.nan_to_num(x, nan=0.0, posinf=1.5, neginf=-1.5)


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class Policy:
    name = "policy"

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        raise NotImplementedError

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        return None

    def state(self) -> Dict[str, Any]:
        return {}

    def load_state(self, state: Dict[str, Any]) -> None:
        return None


def _masked_argmax(scores: np.ndarray, allowed: Optional[np.ndarray]) -> int:
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    return int(np.argmax(scores))


class LinUCBPolicy(Policy):
    """Disjoint linear UCB with Sherman-Morrison rank-one updates."""

    name = "linucb"

    def __init__(self, n_arms: int, dim: int, alpha: float = 0.6, prior_variance: float = 1.0, seed: int = 0):
        self.n_arms, self.dim, self.alpha = n_arms, dim, float(alpha)
        self.a_inv = [np.eye(dim) / float(prior_variance) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]
        self.rng = np.random.default_rng(seed)

    def _theta(self, arm: int) -> np.ndarray:
        return self.a_inv[arm] @ self.b[arm]

    def scores(self, context: np.ndarray) -> np.ndarray:
        out = np.empty(self.n_arms)
        for a in range(self.n_arms):
            theta = self._theta(a)
            variance = float(context @ self.a_inv[a] @ context)
            out[a] = float(theta @ context) + self.alpha * np.sqrt(max(variance, 0.0))
        return out

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        scores = self.scores(context)
        if not explore:
            scores = np.array([float(self._theta(a) @ context) for a in range(self.n_arms)])
        return _masked_argmax(scores, allowed)

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        a_inv = self.a_inv[arm]
        x = context.reshape(-1, 1)
        denom = 1.0 + float((x.T @ a_inv @ x)[0, 0])
        self.a_inv[arm] = a_inv - (a_inv @ x @ x.T @ a_inv) / denom
        self.b[arm] = self.b[arm] + reward * context

    def state(self) -> Dict[str, Any]:
        return {"a_inv": [m.tolist() for m in self.a_inv], "b": [v.tolist() for v in self.b]}

    def load_state(self, state: Dict[str, Any]) -> None:
        self.a_inv = [np.asarray(m, dtype=float) for m in state["a_inv"]]
        self.b = [np.asarray(v, dtype=float) for v in state["b"]]


class ThompsonSamplingPolicy(Policy):
    """Bayesian linear regression per arm with Gaussian posterior sampling."""

    name = "thompson"

    def __init__(self, n_arms: int, dim: int, prior_variance: float = 1.0, noise_variance: float = 0.15, seed: int = 0):
        self.n_arms, self.dim = n_arms, dim
        self.noise_var = float(noise_variance)
        self.a_inv = [np.eye(dim) / float(prior_variance) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]
        self.rng = np.random.default_rng(seed)

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        samples = np.empty(self.n_arms)
        for a in range(self.n_arms):
            mean = self.a_inv[a] @ self.b[a]
            cov = self.noise_var * self.a_inv[a]
            cov = 0.5 * (cov + cov.T)
            jitter = 1e-9 * np.eye(self.dim)
            try:
                chol = np.linalg.cholesky(cov + jitter)
                draw = mean + chol @ self.rng.standard_normal(self.dim)
            except np.linalg.LinAlgError:
                draw = mean + self.rng.normal(0, 1e-3, self.dim)
            samples[a] = float(draw @ context)
        if not explore:
            samples = np.array([float((self.a_inv[a] @ self.b[a]) @ context) for a in range(self.n_arms)])
        return _masked_argmax(samples, allowed)

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        a_inv = self.a_inv[arm]
        x = context.reshape(-1, 1)
        # A <- A + x x' / sigma^2, via the Sherman-Morrison identity.
        denom = self.noise_var + float((x.T @ a_inv @ x)[0, 0])
        self.a_inv[arm] = a_inv - (a_inv @ x @ x.T @ a_inv) / denom
        self.b[arm] = self.b[arm] + reward * context

    def state(self) -> Dict[str, Any]:
        return {"a_inv": [m.tolist() for m in self.a_inv], "b": [v.tolist() for v in self.b]}

    def load_state(self, state: Dict[str, Any]) -> None:
        self.a_inv = [np.asarray(m, dtype=float) for m in state["a_inv"]]
        self.b = [np.asarray(v, dtype=float) for v in state["b"]]


class EpsilonGreedyPolicy(Policy):
    """Sample-average epsilon-greedy bandit (ablation baseline)."""

    name = "epsilon_greedy"

    def __init__(self, n_arms: int, dim: int, epsilon: float = 0.10, seed: int = 0):
        self.n_arms, self.epsilon = n_arms, float(epsilon)
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        valid = np.arange(self.n_arms) if allowed is None else np.flatnonzero(allowed)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        scores = np.where(self.counts > 0, self.means, 1e6)
        return _masked_argmax(scores, allowed)

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        self.counts[arm] += 1.0
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]

    def state(self) -> Dict[str, Any]:
        return {"counts": self.counts.tolist(), "means": self.means.tolist()}

    def load_state(self, state: Dict[str, Any]) -> None:
        self.counts = np.asarray(state["counts"], dtype=float)
        self.means = np.asarray(state["means"], dtype=float)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, n_arms: int, seed: int = 0):
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        valid = np.arange(self.n_arms) if allowed is None else np.flatnonzero(allowed)
        return int(self.rng.choice(valid))


class RuleBasedPolicy(Policy):
    """Deterministic farmer-practice thresholds (no learning)."""

    name = "rule_based"

    def __init__(self, arms: Sequence[Arm], config: Dict[str, Any]):
        self.arms = list(arms)
        self.lookup = arm_lookup(self.arms)
        self.mg = config["simulation"]["management"]

    def _action(self, obs: Dict[str, Any], site: SiteParams) -> Tuple[float, float]:
        theta = obs.get("soil_moisture")
        nutrient = obs.get("nutrient_index")
        theta = 0.5 * site.field_capacity if theta is None or not np.isfinite(theta) else float(theta)
        nutrient = 0.55 if nutrient is None or not np.isfinite(nutrient) else float(nutrient)
        if theta < 0.20:
            water = 12.0
        elif theta < 0.25:
            water = 8.0
        elif theta < 0.29:
            water = 4.0
        else:
            water = 0.0
        if nutrient < 0.30:
            n = 1.0
        elif nutrient < 0.45:
            n = 0.5
        else:
            n = 0.0
        return water, n

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        raise RuntimeError("RuleBasedPolicy requires select_obs(obs, site)")

    def select_obs(self, obs: Dict[str, Any], site: SiteParams) -> int:
        water, nutrient = self._action(obs, site)
        arm = self.lookup.get((water, nutrient))
        if arm is not None:
            return arm.index
        # Fall back to the nearest grid point.
        dist = [abs(a.water_mm - water) + 10.0 * abs(a.nutrient_frac - nutrient) for a in self.arms]
        return int(np.argmin(dist))


class CalendarPolicy(Policy):
    """Fixed calendar schedule: 8 mm every third day, 0.5 nutrient weekly."""

    name = "calendar"

    def __init__(self, arms: Sequence[Arm]):
        self.lookup = arm_lookup(arms)
        self.arms = list(arms)

    def select(self, context: np.ndarray, allowed: Optional[np.ndarray] = None, explore: bool = True) -> int:
        raise RuntimeError("CalendarPolicy requires select_day(day)")

    def select_day(self, day: int) -> int:
        water = 8.0 if day % 3 == 0 else 0.0
        nutrient = 0.5 if day % 10 == 0 else 0.0
        return self.lookup.get((water, nutrient), self.arms[0]).index


# ---------------------------------------------------------------------------
# Safety shield
# ---------------------------------------------------------------------------


@dataclass
class ShieldResult:
    arm: Arm
    flags: List[str]


class SafetyShield:
    """Agronomic hard constraints applied after the bandit policy."""

    def __init__(self, site: SiteParams, config: Dict[str, Any], arms: Sequence[Arm] | None = None):
        bcfg = config.get("bandit", {})
        safety = bcfg.get("safety", {})
        self.site = site
        self.arms = list(arms or build_action_space(config))
        self.lookup = arm_lookup(self.arms)
        self.fc_buffer = float(safety.get("field_capacity_buffer", 0.02))
        self.rain_skip = float(safety.get("rain_skip_threshold_mm", 8.0))
        self.severe = float(safety.get("severe_stress_threshold", 0.80))
        self.sufficient = float(safety.get("nutrient_sufficiency_threshold", 0.80))
        self.max_week_water = float(bcfg.get("max_weekly_water_mm", 70.0))
        self.max_week_nutrient = float(bcfg.get("max_weekly_nutrient_frac", 2.5))

    def _snap(self, water: float, nutrient: float) -> Arm:
        waters = sorted({a.water_mm for a in self.arms})
        nutrients = sorted({a.nutrient_frac for a in self.arms})
        w = max([v for v in waters if v <= water + 1e-9] or [waters[0]])
        n = max([v for v in nutrients if v <= nutrient + 1e-9] or [nutrients[0]])
        return self.lookup[(w, n)]

    def apply(
        self,
        obs: Dict[str, Any],
        proposed: Arm,
        p_theta30: float,
        p_nutrient_stress: float,
        weekly_water: float,
        weekly_nutrient: float,
    ) -> ShieldResult:
        site = self.site
        theta = obs.get("soil_moisture")
        nutrient = obs.get("nutrient_index")
        theta = 0.5 * site.field_capacity if theta is None or not np.isfinite(theta) else float(theta)
        nutrient = 0.55 if nutrient is None or not np.isfinite(nutrient) else float(nutrient)
        rain1 = float(obs.get("rain_forecast_1d", 0.0) or 0.0)

        water, nfrac = proposed.water_mm, proposed.nutrient_frac
        flags: List[str] = []

        if theta >= site.field_capacity - self.fc_buffer:
            if water > 0:
                flags.append("skip_saturated")
            water = 0.0
        elif rain1 >= self.rain_skip:
            if water > 0:
                flags.append("skip_rain_forecast")
            water = 0.0

        if theta <= site.wilting_point + 0.06 and water < 8.0:
            water = 8.0
            flags.append("rescue_water")

        if p_theta30 >= self.severe and theta < site.field_capacity - 2 * self.fc_buffer and water < 8.0:
            water = 8.0
            flags.append("forecast_water_rescue")

        if nutrient >= self.sufficient:
            if nfrac > 0:
                flags.append("skip_nutrient_sufficient")
            nfrac = 0.0

        if nutrient <= 0.32 and nfrac < 0.5:
            nfrac = 0.5
            flags.append("rescue_nutrient")

        if p_nutrient_stress >= self.severe and nutrient < 0.60 and nfrac < 0.5:
            nfrac = 0.5
            flags.append("forecast_nutrient_rescue")

        # Weekly allocation caps.
        water_cap = max(0.0, self.max_week_water - weekly_water)
        nutrient_cap = max(0.0, self.max_week_nutrient - weekly_nutrient)
        if water > water_cap:
            water = water_cap
            flags.append("weekly_water_cap")
        if nfrac > nutrient_cap:
            nfrac = nutrient_cap
            flags.append("weekly_nutrient_cap")

        # Fertigation needs a water carrier.
        if nfrac > 0 and water <= 0:
            if rain1 < self.rain_skip and theta < site.field_capacity - self.fc_buffer:
                water = min(2.0, water_cap)
                flags.append("carrier_water")
            else:
                nfrac = 0.0
                flags.append("fertigation_deferred")

        return ShieldResult(self._snap(water, nfrac), flags)


# ---------------------------------------------------------------------------
# Episode generation and roll-out
# ---------------------------------------------------------------------------


@dataclass
class EpisodeSpec:
    site: SiteParams
    crop: str
    start: str
    days: int
    season_id: str
    plot_id: str
    seed: int


def make_episode_specs(
    config: Dict[str, Any],
    n_sites: int | None = None,
    n_plots: int = 2,
    season_ids: Sequence[str] | None = None,
    seed: int = 2026,
) -> List[EpisodeSpec]:
    sim_cfg = config["simulation"]
    sites = [SiteParams(**s) for s in sim_cfg["sites"]][: n_sites or len(sim_cfg["sites"])]
    seasons = [s for s in sim_cfg["seasons"] if season_ids is None or s["id"] in season_ids]
    specs: List[EpisodeSpec] = []
    k = 0
    for site in sites:
        for plot in range(1, n_plots + 1):
            for season in seasons:
                k += 1
                specs.append(
                    EpisodeSpec(
                        site=site,
                        crop=season["crop"],
                        start=str(season["start"]),
                        days=int(season["days"]),
                        season_id=season["id"],
                        plot_id=f"{site.id}_P{plot:02d}",
                        seed=int(seed + 97 * k),
                    )
                )
    return specs


def _stage_ordinal(stage: str) -> float:
    return {"seedling": 0.0, "vegetative": 1.0, "flowering_fruiting": 2.0, "maturity": 3.0}.get(stage, 1.0)


def run_episode(
    policy: Policy,
    spec: EpisodeSpec,
    config: Dict[str, Any],
    risk_fn: Optional[Callable[[Dict[str, Any], SiteParams], Tuple[float, float]]] = None,
    shield: bool = True,
    oracle: bool = True,
    learn: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run one complete plot-season under a policy."""
    risk_fn = risk_fn or RiskHeuristic()
    arms = build_action_space(config)
    watchdog = SafetyShield(spec.site, config, arms)
    weather = generate_weather(spec.start, spec.days, spec.crop, spec.site, np.random.default_rng(spec.seed), config["simulation"])
    sim = PlotSimulator(
        site=spec.site,
        crop=spec.crop,
        weather=weather,
        seed=spec.seed + 1,
        sensor_cfg=config["simulation"]["sensor"],
        management_cfg=config["simulation"],
        reward_cfg=config["bandit"].get("reward"),
    )
    obs = sim.reset()
    rows: List[Dict[str, Any]] = []
    days_since_irrigation = 0

    for day in range(spec.days):
        theta = obs.get("soil_moisture")
        theta = 0.5 * spec.site.field_capacity if theta is None or not np.isfinite(theta) else float(theta)
        risk = risk_fn(obs, spec.site)
        context = build_context(
            obs,
            spec.site,
            risk,
            stage_ordinal=_stage_ordinal(obs.get("growth_stage", "")),
            season_progress=day / max(spec.days - 1, 1),
            days_since_irrigation=days_since_irrigation,
            weekly_water=sim.weekly_water,
        )

        if isinstance(policy, RuleBasedPolicy):
            proposed_idx = policy.select_obs(obs, spec.site)
        elif isinstance(policy, CalendarPolicy):
            proposed_idx = policy.select_day(day)
        else:
            proposed_idx = policy.select(context)

        proposed = arms[proposed_idx]
        if shield:
            result = watchdog.apply(obs, proposed, risk[0], risk[1], sim.weekly_water, sim.weekly_nutrient)
            chosen, flags = result.arm, result.flags
        else:
            chosen, flags = proposed, []

        oracle_reward = np.nan
        if oracle:
            oracle_reward = max(
                sim.preview_action(a.water_mm, a.nutrient_frac) for a in arms
            )

        next_obs, reward, done, info = sim.step(chosen.water_mm, chosen.nutrient_frac, chosen.nutrient_frac, chosen.nutrient_frac)
        if learn:
            policy.update(chosen.index, context, reward)

        rows.append(
            {
                "episode_id": f"{spec.plot_id}_{spec.season_id}",
                "site_id": spec.site.id,
                "plot_id": spec.plot_id,
                "season_id": spec.season_id,
                "crop": spec.crop,
                "date": pd.Timestamp(weather.iloc[day]["date"]),
                "day": day,
                "theta_obs": float(theta),
                "theta_true": float(info["theta_true"]),
                "nutrient_true": float(info["nutrient_index_true"]),
                "p_theta30": float(risk[0]),
                "p_nutrient_stress": float(risk[1]),
                "proposed_arm": int(proposed.index),
                "arm": int(chosen.index),
                "water_mm": float(chosen.water_mm),
                "nutrient_frac": float(chosen.nutrient_frac),
                "shield_flags": "|".join(flags),
                "reward": float(reward),
                "oracle_reward": float(oracle_reward),
                "regret": float(oracle_reward - reward) if oracle else np.nan,
                "water_stress": int(info["water_stress"]),
                "nutrient_stress": int(info["nutrient_stress"]),
            }
        )
        days_since_irrigation = 0 if chosen.water_mm > 0 else min(30, days_since_irrigation + 1)
        obs = next_obs
        if done:
            break

    frame = pd.DataFrame(rows)
    summary = {
        "episode_id": f"{spec.plot_id}_{spec.season_id}",
        "site_id": spec.site.id,
        "plot_id": spec.plot_id,
        "season_id": spec.season_id,
        "crop": spec.crop,
        "policy": policy.name,
        "days": int(len(frame)),
        "total_reward": float(frame["reward"].sum()),
        "mean_reward": float(frame["reward"].mean()),
        "water_mm": float(frame["water_mm"].sum()),
        "nutrient_frac": float(frame["nutrient_frac"].sum()),
        "water_stress_days": int(frame["water_stress"].sum()),
        "nutrient_stress_days": int(frame["nutrient_stress"].sum()),
        "stress_days": int((frame["water_stress"] | frame["nutrient_stress"]).sum()),
        "shield_interventions": int((frame["shield_flags"] != "").sum()),
        "mean_regret": float(frame["regret"].mean()) if oracle else np.nan,
        "total_regret": float(frame["regret"].sum()) if oracle else np.nan,
        "final_theta": float(frame["theta_true"].iloc[-1]),
        "final_nutrient": float(frame["nutrient_true"].iloc[-1]),
    }
    return frame, summary


def policy_factories(config: Dict[str, Any], n_arms: int, dim: int, seed: int = 0) -> Dict[str, Callable[[], Policy]]:
    bcfg = config.get("bandit", {})
    arms = build_action_space(config)
    return {
        "random": lambda: RandomPolicy(n_arms, seed=seed),
        "calendar": lambda: CalendarPolicy(arms),
        "rule_based": lambda: RuleBasedPolicy(arms, config),
        "epsilon_greedy": lambda: EpsilonGreedyPolicy(n_arms, dim, epsilon=0.10, seed=seed),
        "linucb": lambda: LinUCBPolicy(n_arms, dim, alpha=float(bcfg.get("alpha", 0.6)), prior_variance=float(bcfg.get("prior_variance", 1.0)), seed=seed),
        "thompson": lambda: ThompsonSamplingPolicy(n_arms, dim, prior_variance=float(bcfg.get("prior_variance", 1.0)), noise_variance=float(bcfg.get("noise_variance", 0.15)), seed=seed),
    }


# ---------------------------------------------------------------------------
# Experiment driver and statistics
# ---------------------------------------------------------------------------


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(2026)
    means = np.array([rng.choice(diff, size=diff.size, replace=True).mean() for _ in range(n_boot)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _paired_test(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 3:
        return {"n": int(a.size), "mean_diff": float("nan"), "p_value": float("nan"), "effect_r": float("nan")}
    diff = a - b
    try:
        p = float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = float("nan")
    lo, hi = _bootstrap_ci(diff)
    sd = float(np.std(diff, ddof=1))
    return {
        "n": int(a.size),
        "mean_diff": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p,
        "effect_dz": float(diff.mean() / sd) if sd > 0 else float("nan"),
    }


def bandit_experiment(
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
        if name in learning:
            policy_dir = ensure_dir(out / "policies")
            save_policy(policy, policy_dir / f"{name}.json", metadata={"trained_plots": train_plots, "split": "train"})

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


# ---------------------------------------------------------------------------
# Off-policy evaluation from logged bandit feedback
# ---------------------------------------------------------------------------


def behavior_action_probs(obs: Dict[str, Any], site: SiteParams, config: Dict[str, Any]) -> np.ndarray:
    """Exact propensity of the stochastic behaviour policy used in the logs."""
    arms = build_action_space(config)
    rule = RuleBasedPolicy(arms, config)
    rule_idx = rule.select_obs(obs, site)
    explore = float(config["simulation"]["management"]["behavior_exploration"])
    probs = np.full(len(arms), explore / len(arms))
    probs[rule_idx] += 1.0 - explore
    return probs


def generate_logged_bandit_data(
    specs: Sequence[EpisodeSpec],
    config: Dict[str, Any],
    shield: bool = False,
) -> pd.DataFrame:
    """Log context, action, propensity and reward under the behaviour policy."""
    arms = build_action_space(config)
    rule = RuleBasedPolicy(arms, config)
    rng = np.random.default_rng(4242)
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        weather = generate_weather(spec.start, spec.days, spec.crop, spec.site, np.random.default_rng(spec.seed), config["simulation"])
        sim = PlotSimulator(
            site=spec.site,
            crop=spec.crop,
            weather=weather,
            seed=spec.seed + 7,
            sensor_cfg=config["simulation"]["sensor"],
            management_cfg=config["simulation"],
            reward_cfg=config["bandit"].get("reward"),
        )
        obs = sim.reset()
        for day in range(spec.days):
            rule_idx = rule.select_obs(obs, spec.site)
            probs = behavior_action_probs(obs, spec.site, config)
            idx = int(rng.choice(len(arms), p=probs))
            risk = RiskHeuristic()(obs, spec.site)
            context = build_context(
                obs, spec.site, risk, _stage_ordinal(obs.get("growth_stage", "")), day / max(spec.days - 1, 1), 0.0, sim.weekly_water
            )
            arm = arms[idx]
            next_obs, reward, done, info = sim.step(arm.water_mm, arm.nutrient_frac, arm.nutrient_frac, arm.nutrient_frac)
            row = {"episode_id": f"{spec.plot_id}_{spec.season_id}", "day": day, "arm": idx, "reward": reward, "propensity": float(probs[idx])}
            for name, value in zip(CONTEXT_NAMES, context):
                row[f"x_{name}"] = float(value)
            rows.append(row)
            obs = next_obs
            if done:
                break
    return pd.DataFrame(rows)


class _RewardModel:
    """Cross-fitted linear reward model for doubly-robust OPE."""

    def __init__(self, n_arms: int, dim: int):
        self.n_arms, self.dim = n_arms, dim
        self.coef: Optional[np.ndarray] = None

    def _design(self, X: np.ndarray, arms: np.ndarray) -> np.ndarray:
        onehot = np.zeros((len(arms), self.n_arms))
        onehot[np.arange(len(arms)), arms] = 1.0
        return np.hstack([X, onehot])

    def fit(self, X: np.ndarray, arms: np.ndarray, rewards: np.ndarray) -> "_RewardModel":
        from sklearn.linear_model import Ridge

        Z = self._design(X, arms)
        self.model = Ridge(alpha=1.0).fit(Z, rewards)
        self.coef = None
        return self

    def predict(self, X: np.ndarray, arms: np.ndarray) -> np.ndarray:
        return self.model.predict(self._design(X, arms))


def off_policy_evaluation(
    logged: pd.DataFrame,
    policy_factory: Callable[[], Policy],
    config: Dict[str, Any],
    n_folds: int = 5,
) -> Dict[str, float]:
    """IPS, SNIPS and cross-fitted doubly-robust estimates for a deterministic policy."""
    arms = build_action_space(config)
    xcols = [f"x_{n}" for n in CONTEXT_NAMES]
    X = logged[xcols].to_numpy(float)
    arm = logged["arm"].to_numpy(int)
    reward = logged["reward"].to_numpy(float)
    prop = logged["propensity"].to_numpy(float).clip(1e-6, 1.0)
    n = len(logged)

    # Target policy action per row (greedy exploitation).
    policy = policy_factory()
    target = np.array([policy.select(X[i], explore=False) for i in range(n)])
    match = (target == arm).astype(float)
    w = match / prop
    ips = float(np.mean(w * reward))
    snips = float(np.sum(w * reward) / max(np.sum(w), 1e-9))

    # Cross-fitted reward model for DR.
    folds = np.array_split(np.arange(n), n_folds)
    rhat_all = np.zeros(n)
    rhat_matrix = np.zeros((n, len(arms)))
    for k, idx in enumerate(folds):
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        model = _RewardModel(len(arms), len(xcols)).fit(X[train_idx], arm[train_idx], reward[train_idx])
        rhat_all[idx] = model.predict(X[idx], arm[idx])
        for a in range(len(arms)):
            rhat_matrix[idx, a] = model.predict(X[idx], np.full(len(idx), a))
    dr = float(np.mean(rhat_matrix[np.arange(n), target] + w * (reward - rhat_all)))

    return {
        "ips": ips,
        "snips": snips,
        "dr": dr,
        "n": int(n),
        "target_match_rate": float(match.mean()),
        "mean_propensity": float(prop.mean()),
        "ess": float(np.sum(w) ** 2 / max(np.sum(w ** 2), 1e-9)),
    }


def ope_experiment(
    config: Dict[str, Any],
    output_dir: str | Path,
    n_sites: int | None = 2,
    n_plots: int = 1,
    season_ids: Sequence[str] | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Log behaviour data and estimate the value of the learned LinUCB policy."""
    out = ensure_dir(output_dir)
    specs = make_episode_specs(config, n_sites=n_sites, n_plots=n_plots, season_ids=season_ids)
    logged = generate_logged_bandit_data(specs, config)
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
    estimates["on_policy_mean_reward"] = float(logged["reward"].mean())
    pd.DataFrame([estimates]).to_csv(out / "ope_estimates.csv", index=False)
    if verbose:
        print(f"  OPE estimates: {estimates}")
    return estimates


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_policy(policy: Policy, path: str | Path, metadata: Dict[str, Any] | None = None) -> Path:
    path = Path(path)
    payload = {
        "name": policy.name,
        "state": policy.state(),
        "metadata": metadata or {},
        "context_names": CONTEXT_NAMES,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_policy(path: str | Path, n_arms: int, dim: int, config: Dict[str, Any]) -> Policy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    name = payload["name"]
    bcfg = config.get("bandit", {})
    if name == "linucb":
        policy: Policy = LinUCBPolicy(n_arms, dim, alpha=float(bcfg.get("alpha", 0.6)))
    elif name == "thompson":
        policy = ThompsonSamplingPolicy(n_arms, dim, noise_variance=float(bcfg.get("noise_variance", 0.15)))
    else:
        policy = EpsilonGreedyPolicy(n_arms, dim)
    policy.load_state(payload["state"])
    return policy
