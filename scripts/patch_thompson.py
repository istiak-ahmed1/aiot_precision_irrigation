"""Correct the Thompson-sampling posterior update."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "bandit.py"
t = p.read_text(encoding="utf-8")

old = '''    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        a_inv = self.a_inv[arm]
        x = context.reshape(-1, 1)
        denom = 1.0 + float((x.T @ a_inv @ x)[0, 0]) / self.noise_var
        self.a_inv[arm] = a_inv - (a_inv @ x @ x.T @ a_inv) / denom / self.noise_var
        self.b[arm] = self.b[arm] + reward * context'''
new = '''    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        a_inv = self.a_inv[arm]
        x = context.reshape(-1, 1)
        # A <- A + x x' / sigma^2, via the Sherman-Morrison identity.
        denom = self.noise_var + float((x.T @ a_inv @ x)[0, 0])
        self.a_inv[arm] = a_inv - (a_inv @ x @ x.T @ a_inv) / denom
        self.b[arm] = self.b[arm] + reward * context'''
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched Thompson update")
