"""Patch bandit.py: track days-since-irrigation in the roll-out loop."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "bandit.py"
t = p.read_text(encoding="utf-8")

t = t.replace(
    '    obs = sim.reset()\n    rows: List[Dict[str, Any]] = []\n\n    for day in range(spec.days):',
    '    obs = sim.reset()\n    rows: List[Dict[str, Any]] = []\n    days_since_irrigation = 0\n\n    for day in range(spec.days):',
)
t = t.replace(
    '            days_since_irrigation=rows[-1]["days_since_irrigation"] + 1 if rows and rows[-1]["water_mm"] == 0 else 0,',
    '            days_since_irrigation=days_since_irrigation,',
)
t = t.replace(
    '        obs = next_obs\n        if done:\n            break\n\n    frame = pd.DataFrame(rows)',
    '        days_since_irrigation = 0 if chosen.water_mm > 0 else min(30, days_since_irrigation + 1)\n        obs = next_obs\n        if done:\n            break\n\n    frame = pd.DataFrame(rows)',
)
# Simplify the reward-model design matrix.
t = t.replace(
    '        onehot = np.zeros((len(arms), self.n_arms))\n        onehot[np.arange(len(arms)), arms] = 1.0\n        return np.hstack([X, onehot, X * onehot[:, :1]])',
    '        onehot = np.zeros((len(arms), self.n_arms))\n        onehot[np.arange(len(arms)), arms] = 1.0\n        return np.hstack([X, onehot])',
)
p.write_text(t, encoding="utf-8")

assert "days_since_irrigation=days_since_irrigation" in t
assert 'return np.hstack([X, onehot])' in t
print("patched", p)
