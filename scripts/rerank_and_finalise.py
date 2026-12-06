"""Recompute the model ranking from saved metrics without refitting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.config import load_config
from aiot.evaluation import rank_models
from aiot.pipeline import stage_controller, stage_features, stage_finalise, stage_report

RUN = ROOT / "runs" / "main"
SEL = RUN / "model_selection"

summary = pd.read_csv(SEL / "model_summary.csv")
ranking = rank_models(summary)
ranking.to_csv(SEL / "model_ranking.csv", index=False)
print(ranking.to_string(index=False))

selection = json.loads((SEL / "selected_model.json").read_text(encoding="utf-8"))
best = str(ranking.iloc[0]["model"])
selection["selected_model"] = best
selection["fitted_name"] = selection.get("fitted_names", {}).get(best, "")
selection["composite_rank"] = float(ranking.iloc[0]["composite_rank"])
(SEL / "selected_model.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
print("selected:", best, "->", selection["fitted_name"])

config = load_config(ROOT / "config" / "simulation.yaml")
data_path = next((RUN / "data").glob("aiot_sim_seed*.csv"))
features = stage_features(config, data_path, RUN)
bundle = stage_finalise(config, features, SEL, RUN)

controller = stage_controller(config, bundle, RUN)
predictions = pd.read_csv(SEL / "predictions.csv")
stage_report(config, RUN, features, {"summary": summary, "ranking": ranking, "predictions": predictions},
             bandit=None, controller=controller)
print("rerank, refit and report complete")
