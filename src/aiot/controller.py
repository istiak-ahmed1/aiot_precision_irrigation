"""Closed-loop irrigation controller for edge deployment.

The controller fuses three layers:

1. a probabilistic forecast service (the model selected by rolling-origin
   validation) that estimates tomorrow's soil moisture, the probability that
   moisture falls below 30 % two days ahead and the probability of nutrient
   stress within seven days;
2. a contextual-bandit policy that proposes a joint water x nutrient action;
3. a deterministic safety shield and hydraulic translator that turn the action
   into valve run-time and stock-solution volumes.

Everything is written as plain Python so the same object can run on a gateway,
a Raspberry Pi or inside the simulation harness.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bandit import (
    CONTEXT_NAMES,
    Arm,
    CalendarPolicy,
    RuleBasedPolicy,
    SafetyShield,
    Policy,
    RiskHeuristic,
    _stage_ordinal,
    build_action_space,
    build_context,
)
from .features import FeaturePreprocessor, build_features, feature_list_with_missing_flags
from .simulation import SiteParams


# ---------------------------------------------------------------------------
# Hydraulics
# ---------------------------------------------------------------------------


@dataclass
class HydraulicConfig:
    plot_area_m2: float = 100.0
    drip_flow_lph_per_m2: float = 2.2      # emitter discharge per unit area
    application_efficiency: float = 0.90
    max_valve_minutes: float = 90.0
    stock_dose_ml_per_m2: float = 12.0     # stock solution at nutrient_frac = 1.0

    def water_to_minutes(self, water_mm: float) -> float:
        """Convert mm over the plot to valve run-time in minutes."""
        litres = max(0.0, float(water_mm)) * self.plot_area_m2
        effective_lph = max(1e-6, self.drip_flow_lph_per_m2 * self.plot_area_m2 * self.application_efficiency)
        minutes = litres / effective_lph * 60.0
        return float(np.clip(minutes, 0.0, self.max_valve_minutes))

    def stock_ml(self, nutrient_frac: float) -> float:
        return float(max(0.0, nutrient_frac) * self.stock_dose_ml_per_m2 * self.plot_area_m2)


@dataclass
class ActuatorCommand:
    valve_open: bool
    valve_minutes: float
    water_mm: float
    nutrient_frac: float
    stock_solution_ml: float
    fertigation_valve_open: bool


# ---------------------------------------------------------------------------
# Forecast service
# ---------------------------------------------------------------------------


class ForecastService:
    """Wraps a fitted probabilistic model and a rolling raw-data buffer."""

    def __init__(
        self,
        model: Any,
        preprocessor: FeaturePreprocessor,
        feature_columns: Sequence[str],
        history: pd.DataFrame | None = None,
        buffer_days: int = 45,
        name: str = "forecast",
    ):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_columns = list(feature_columns)
        self.features = feature_list_with_missing_flags(self.feature_columns)
        self.buffer_days = int(buffer_days)
        self.name = name
        self.history = history.copy() if history is not None else pd.DataFrame()

    def append(self, row: Dict[str, Any]) -> None:
        self.history = pd.concat([self.history, pd.DataFrame([row])], ignore_index=True)
        if len(self.history) > self.buffer_days * 4:
            # Keep whole plot-seasons only for the most recent plots.
            self.history = self.history.tail(self.buffer_days * 4).reset_index(drop=True)

    def predict_latest(self) -> Dict[str, float]:
        if self.history.empty:
            raise RuntimeError("ForecastService history is empty")
        frame = build_features(self.history, lags=(1, 2, 3, 7), windows=(3, 7, 14))
        prepared = self.preprocessor.transform(frame)
        pred = self.model.predict(prepared.tail(1)).iloc[0]
        return {
            "pred_theta_1d": float(pred["pred_theta_1d"]),
            "sd_theta_1d": float(pred["sd_theta_1d"]),
            "q05_theta_1d": float(pred["q05_theta_1d"]),
            "q95_theta_1d": float(pred["q95_theta_1d"]),
            "pred_nutrient_1d": float(pred["pred_nutrient_1d"]),
            "prob_theta30_2d": float(pred["prob_theta30_2d"]),
            "prob_nutrient_stress_7d": float(pred["prob_nutrient_stress_7d"]),
            "model": self.name,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: str | Path) -> "ForecastService":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)


class ModelRiskAdapter:
    """Adapts ForecastService outputs to the bandit risk callback signature."""

    def __init__(self, service: ForecastService):
        self.service = service
        self._cache_key: Tuple[str, int] | None = None
        self._cache_value: Tuple[float, float] = (0.3, 0.3)

    def __call__(self, obs: Dict[str, Any], site: SiteParams) -> Tuple[float, float]:
        key = (str(obs.get("plot_id", "")), int(obs.get("day", -1)))
        if key == self._cache_key:
            return self._cache_value
        # The controller appends the current observation before calling.
        try:
            pred = self.service.predict_latest()
            value = (float(pred["prob_theta30_2d"]), float(pred["prob_nutrient_stress_7d"]))
        except Exception:
            value = RiskHeuristic()(obs, site)
        self._cache_key, self._cache_value = key, value
        return value


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


@dataclass
class ControlDecision:
    timestamp: str
    plot_id: str
    site_id: str
    crop: str
    day: int
    action_arm: int
    proposed_arm: int
    water_mm: float
    nutrient_frac: float
    valve_minutes: float
    stock_solution_ml: float
    p_theta30_2d: float
    p_nutrient_stress_7d: float
    pred_theta_1d: float
    pred_nutrient_1d: float
    theta_now: float
    nutrient_now: float
    shield_flags: List[str] = field(default_factory=list)
    mode: str = "bandit"
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecisionLedger:
    """Append-only audit trail of controller decisions."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.rows: List[Dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, decision: ControlDecision) -> None:
        row = decision.to_dict()
        row["shield_flags"] = "|".join(decision.shield_flags)
        self.rows.append(row)
        if self.path:
            header = not self.path.exists()
            pd.DataFrame([row]).to_csv(self.path, mode="a", header=header, index=False)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class IrrigationController:
    """Production-style daily decision loop."""

    def __init__(
        self,
        site: SiteParams,
        policy: Policy,
        config: Dict[str, Any],
        forecast: ForecastService | None = None,
        hydraulics: HydraulicConfig | None = None,
        ledger: DecisionLedger | None = None,
        risk_fn: Any | None = None,
    ):
        self.site = site
        self.policy = policy
        self.config = config
        self.forecast = forecast
        self.hydraulics = hydraulics or HydraulicConfig()
        self.arms = build_action_space(config)
        self.shield = SafetyShield(site, config, self.arms)
        self.ledger = ledger
        self.risk_fn = risk_fn or RiskHeuristic()
        self.weekly_water = 0.0
        self.weekly_nutrient = 0.0
        self._last_week = -1
        self._last_prediction: Dict[str, float] | None = None

    def _weekly_reset(self, day: int) -> None:
        week = day // 7
        if week != self._last_week:
            self.weekly_water = 0.0
            self.weekly_nutrient = 0.0
            self._last_week = week

    def _risk(self, obs: Dict[str, Any]) -> Tuple[float, float]:
        self._last_prediction = None
        if self.forecast is not None:
            self.forecast.append(obs)
            try:
                pred = self.forecast.predict_latest()
                self._last_prediction = pred
                return float(pred["prob_theta30_2d"]), float(pred["prob_nutrient_stress_7d"])
            except Exception:
                pass
        return self.risk_fn(obs, self.site)

    def decide(self, obs: Dict[str, Any], day: int | None = None, learn: bool = False) -> ControlDecision:
        day = int(obs.get("day", 0) if day is None else day)
        self._weekly_reset(day)
        p_theta, p_nutrient = self._risk(obs)
        theta = obs.get("soil_moisture")
        theta = 0.5 * self.site.field_capacity if theta is None or not np.isfinite(theta) else float(theta)
        nutrient = obs.get("nutrient_index")
        nutrient = 0.55 if nutrient is None or not np.isfinite(nutrient) else float(nutrient)

        context = build_context(
            obs,
            self.site,
            (p_theta, p_nutrient),
            stage_ordinal=_stage_ordinal(obs.get("growth_stage", "")),
            season_progress=min(1.0, day / max(float(obs.get("season_days", 145)), 1.0)),
            days_since_irrigation=float(obs.get("days_since_irrigation", 0) or 0),
            weekly_water=self.weekly_water,
        )
        if isinstance(self.policy, RuleBasedPolicy):
            proposed_idx = self.policy.select_obs(obs, self.site)
        elif isinstance(self.policy, CalendarPolicy):
            proposed_idx = self.policy.select_day(day)
        else:
            proposed_idx = self.policy.select(context)
        proposed = self.arms[proposed_idx]
        result = self.shield.apply(obs, proposed, p_theta, p_nutrient, self.weekly_water, self.weekly_nutrient)
        chosen = result.arm

        pred_theta = float("nan")
        pred_nutrient = float("nan")
        if self._last_prediction is not None:
            pred_theta = float(self._last_prediction["pred_theta_1d"])
            pred_nutrient = float(self._last_prediction["pred_nutrient_1d"])

        command = ActuatorCommand(
            valve_open=chosen.water_mm > 0,
            valve_minutes=self.hydraulics.water_to_minutes(chosen.water_mm),
            water_mm=chosen.water_mm,
            nutrient_frac=chosen.nutrient_frac,
            stock_solution_ml=self.hydraulics.stock_ml(chosen.nutrient_frac),
            fertigation_valve_open=chosen.nutrient_frac > 0,
        )

        explanation = self._explain(p_theta, p_nutrient, theta, nutrient, chosen)
        decision = ControlDecision(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            plot_id=str(obs.get("plot_id", "")),
            site_id=self.site.id,
            crop=str(obs.get("crop", "")),
            day=day,
            action_arm=chosen.index,
            proposed_arm=proposed.index,
            water_mm=command.water_mm,
            nutrient_frac=command.nutrient_frac,
            valve_minutes=command.valve_minutes,
            stock_solution_ml=command.stock_solution_ml,
            p_theta30_2d=p_theta,
            p_nutrient_stress_7d=p_nutrient,
            pred_theta_1d=pred_theta,
            pred_nutrient_1d=pred_nutrient,
            theta_now=theta,
            nutrient_now=nutrient,
            shield_flags=result.flags,
            mode="bandit+forecast" if self.forecast is not None else "bandit+heuristic",
            explanation=explanation,
        )
        if learn:
            self.policy.update(chosen.index, context, float(obs.get("reward", 0.0)))
        self.weekly_water += chosen.water_mm
        self.weekly_nutrient += chosen.nutrient_frac
        if self.ledger is not None:
            self.ledger.log(decision)
        return decision

    def _explain(self, p_theta: float, p_nutrient: float, theta: float, nutrient: float, arm: Arm) -> str:
        parts = []
        if p_theta >= 0.6:
            parts.append(f"high 2-day moisture-deficit risk ({p_theta:.2f})")
        elif p_theta <= 0.2:
            parts.append(f"low 2-day moisture-deficit risk ({p_theta:.2f})")
        if p_nutrient >= 0.6:
            parts.append(f"elevated 7-day nutrient-stress risk ({p_nutrient:.2f})")
        if theta >= self.site.field_capacity - 0.02:
            parts.append("soil at field capacity")
        if nutrient >= 0.80:
            parts.append("nutrient status sufficient")
        parts.append(f"selected {arm.water_mm:g} mm water and {arm.nutrient_frac:g} nutrient fraction")
        return "; ".join(parts)

    def mqtt_payload(self, decision: ControlDecision) -> Dict[str, Any]:
        """Compact JSON payload for an MQTT actuator topic."""
        return {
            "plot_id": decision.plot_id,
            "ts": decision.timestamp,
            "valve": {
                "open": decision.water_mm > 0,
                "minutes": round(decision.valve_minutes, 2),
                "target_mm": decision.water_mm,
            },
            "fertigation": {
                "open": decision.nutrient_frac > 0,
                "stock_ml": round(decision.stock_solution_ml, 1),
                "fraction": decision.nutrient_frac,
            },
            "risk": {
                "p_theta30_2d": round(decision.p_theta30_2d, 4),
                "p_nutrient_stress_7d": round(decision.p_nutrient_stress_7d, 4),
            },
            "guard": decision.shield_flags,
        }


def run_controller_episode(
    controller: IrrigationController,
    spec: Any,
    config: Dict[str, Any],
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Drive a PlotSimulator with the controller for one plot-season."""
    from .simulation import PlotSimulator, generate_weather

    weather = generate_weather(
        spec.start, spec.days, spec.crop, spec.site, np.random.default_rng(spec.seed), config["simulation"]
    )
    sim = PlotSimulator(
        site=spec.site,
        crop=spec.crop,
        weather=weather,
        seed=spec.seed + 3,
        sensor_cfg=config["simulation"]["sensor"],
        management_cfg=config["simulation"],
        reward_cfg=config["bandit"].get("reward"),
    )
    obs = sim.reset()
    rows: List[Dict[str, Any]] = []
    for day in range(spec.days):
        obs["plot_id"] = spec.plot_id
        obs["season_id"] = spec.season_id
        obs["season_days"] = spec.days
        if rows:
            obs["days_since_irrigation"] = (
                0 if rows[-1]["water_mm"] > 0 else rows[-1]["days_since_irrigation"] + 1
            )
        else:
            obs["days_since_irrigation"] = 0
        decision = controller.decide(obs, day=day)
        next_obs, reward, done, info = sim.step(
            decision.water_mm, decision.nutrient_frac, decision.nutrient_frac, decision.nutrient_frac
        )
        rows.append(
            {
                "episode_id": f"{spec.plot_id}_{spec.season_id}",
                "day": day,
                "date": pd.Timestamp(weather.iloc[day]["date"]),
                "water_mm": decision.water_mm,
                "nutrient_frac": decision.nutrient_frac,
                "valve_minutes": decision.valve_minutes,
                "reward": reward,
                "theta_true": float(info["theta_true"]),
                "nutrient_true": float(info["nutrient_index_true"]),
                "water_stress": int(info["water_stress"]),
                "nutrient_stress": int(info["nutrient_stress"]),
                "p_theta30_2d": decision.p_theta30_2d,
                "p_nutrient_stress_7d": decision.p_nutrient_stress_7d,
                "shield_flags": "|".join(decision.shield_flags),
                "days_since_irrigation": 0 if decision.water_mm > 0 else (rows[-1]["days_since_irrigation"] + 1 if rows else 1),
            }
        )
        obs = next_obs
        if done:
            break
    frame = pd.DataFrame(rows)
    summary = {
        "episode_id": f"{spec.plot_id}_{spec.season_id}",
        "policy": controller.policy.name,
        "forecast": controller.forecast.name if controller.forecast is not None else "heuristic",
        "days": int(len(frame)),
        "mean_reward": float(frame["reward"].mean()),
        "total_reward": float(frame["reward"].sum()),
        "water_mm": float(frame["water_mm"].sum()),
        "nutrient_frac": float(frame["nutrient_frac"].sum()),
        "stress_days": int((frame["water_stress"] | frame["nutrient_stress"]).sum()),
        "water_stress_days": int(frame["water_stress"].sum()),
        "nutrient_stress_days": int(frame["nutrient_stress"].sum()),
        "valve_minutes": float(frame["valve_minutes"].sum()),
        "shield_interventions": int((frame["shield_flags"] != "").sum()),
    }
    if verbose:
        print(f"  controller {summary}")
    return frame, summary


def save_controller(controller: IrrigationController, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(
        json.dumps(
            {
                "site": asdict(controller.site),
                "policy": controller.policy.name,
                "policy_state": controller.policy.state(),
                "context_names": CONTEXT_NAMES,
                "hydraulics": asdict(controller.hydraulics),
                "forecast_model": controller.forecast.name if controller.forecast else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path
