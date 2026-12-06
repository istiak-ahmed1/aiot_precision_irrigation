"""Daily edge decision template.

Reads one observation row (CSV or JSON), loads the trained forecast bundle and bandit policy,
produces a control decision and either prints the MQTT payload (dry run) or publishes it.

This file is a deployment template, not part of the simulation experiments. Adapt the sensor
reader to the local Modbus register map before use.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.bandit import CONTEXT_NAMES, load_policy  # noqa: E402
from aiot.config import load_config  # noqa: E402
from aiot.controller import (  # noqa: E402
    DecisionLedger,
    ForecastService,
    HydraulicConfig,
    IrrigationController,
)
from aiot.simulation import SiteParams  # noqa: E402


def read_observation(path: Path) -> dict:
    if path.suffix.lower() in {".json"}:
        return json.loads(path.read_text(encoding="utf-8"))
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.iloc[-1].to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Produce one daily irrigation decision")
    parser.add_argument("--config", default="config/simulation.yaml")
    parser.add_argument("--bundle", default="runs/main/final_model/forecast_bundle.pkl")
    parser.add_argument("--policy", default="runs/main/bandit/policies/linucb.json")
    parser.add_argument("--history", required=True, help="CSV of previous observations for this plot")
    parser.add_argument("--observation", required=True, help="CSV/JSON with the current observation")
    parser.add_argument("--site-id", default=None)
    parser.add_argument("--plot-area", type=float, default=100.0)
    parser.add_argument("--ledger", default="logs/decisions.csv")
    parser.add_argument("--publish-topic", default=None)
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    history = pd.read_csv(args.history, parse_dates=["date"])
    obs = read_observation(Path(args.observation))

    site_cfg = next(
        (s for s in config["simulation"]["sites"] if args.site_id is None or s["id"] == args.site_id),
        config["simulation"]["sites"][0],
    )
    site = SiteParams(**site_cfg)

    with Path(args.bundle).open("rb") as fh:
        bundle = pickle.load(fh)
    service = ForecastService(
        bundle["model"],
        bundle["preprocessor"],
        bundle["feature_columns"],
        history=history,
        name=bundle["fitted_name"],
    )
    policy = load_policy(args.policy, n_arms=12, dim=len(CONTEXT_NAMES), config=config)
    controller = IrrigationController(
        site,
        policy,
        config,
        forecast=service,
        hydraulics=HydraulicConfig(plot_area_m2=args.plot_area),
        ledger=DecisionLedger(args.ledger),
    )
    decision = controller.decide(obs, day=int(obs.get("day", 0)))
    payload = controller.mqtt_payload(decision)
    text = json.dumps(payload, indent=2)

    if args.publish_topic and not args.dry_run:
        try:
            import paho.mqtt.client as mqtt

            client = mqtt.Client()
            client.connect(args.broker, 1883, 30)
            client.publish(args.publish_topic, text, qos=1)
            client.disconnect()
        except Exception as exc:
            print(f"publish failed: {exc}", file=sys.stderr)
            print(text)
            return 2
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
