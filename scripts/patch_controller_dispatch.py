"""Allow rule-based and calendar policies inside the controller."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "controller.py"
t = p.read_text(encoding="utf-8")

old_import = "from .bandit import (\n    CONTEXT_NAMES,\n    Arm,\n    SafetyShield,"
new_import = "from .bandit import (\n    CONTEXT_NAMES,\n    Arm,\n    CalendarPolicy,\n    RuleBasedPolicy,\n    SafetyShield,"
assert old_import in t
t = t.replace(old_import, new_import)

old = "        proposed_idx = self.policy.select(context)\n        proposed = self.arms[proposed_idx]"
new = '''        if isinstance(self.policy, RuleBasedPolicy):
            proposed_idx = self.policy.select_obs(obs, self.site)
        elif isinstance(self.policy, CalendarPolicy):
            proposed_idx = self.policy.select_day(day)
        else:
            proposed_idx = self.policy.select(context)
        proposed = self.arms[proposed_idx]'''
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched controller policy dispatch")
