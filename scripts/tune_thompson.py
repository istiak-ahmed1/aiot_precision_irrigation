"""Quick sensitivity check for the Thompson noise variance."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiot.bandit import CONTEXT_NAMES, ThompsonSamplingPolicy, make_episode_specs, run_episode
from aiot.config import load_config

cfg = load_config(ROOT / "config" / "simulation.yaml")
specs = make_episode_specs(cfg, n_sites=3, n_plots=3)
test = [s for s in specs if int(s.plot_id.rsplit("P", 1)[-1]) == 3]
train = [s for s in specs if int(s.plot_id.rsplit("P", 1)[-1]) <= 2]

for noise in (0.15, 0.6, 1.2):
    policy = ThompsonSamplingPolicy(12, len(CONTEXT_NAMES), noise_variance=noise, seed=0)
    for spec in train:
        run_episode(policy, spec, cfg, oracle=False)
    rewards, stress, water = [], [], []
    for spec in test:
        _, s = run_episode(policy, spec, cfg, oracle=False, learn=False)
        rewards.append(s["mean_reward"])
        stress.append(s["stress_days"])
        water.append(s["water_mm"])
    print(f"noise={noise}: reward={np.mean(rewards):.4f} stress={np.mean(stress):.1f} water={np.mean(water):.1f}")
