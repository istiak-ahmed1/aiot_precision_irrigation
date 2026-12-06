"""Use timezone-aware UTC timestamps in controller decisions."""
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src" / "aiot" / "controller.py"
t = p.read_text(encoding="utf-8")
t = t.replace("from datetime import datetime", "from datetime import datetime, timezone")
old = 'timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z",'
new = 'timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),'
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("patched", p)
