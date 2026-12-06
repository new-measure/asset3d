#!/bin/bash
set -u

mkdir -p /logs/verifier
export MUJOCO_GL=osmesa

# Install Meta-World ONLY during verification so the agent cannot access or import it.
pip install --no-cache-dir -q metaworld==3.1.2

pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA

python3 - <<'PY'
import json
from pathlib import Path

ctrf_path = Path("/logs/verifier/ctrf.json")
reward_json = Path("/logs/verifier/reward.json")
reward_txt = Path("/logs/verifier/reward.txt")

summary = {"reward": 0.0}
if ctrf_path.exists():
    data = json.loads(ctrf_path.read_text())
    tests = data.get("results", {}).get("tests", [])
    total = len(tests)
    passed = sum(1 for t in tests if t.get("status") == "passed")
    for t in tests:
        name = t.get("name", "unknown").split("::")[-1]
        summary[name] = 1.0 if t.get("status") == "passed" else 0.0
    summary["passed_checks"] = passed
    summary["total_checks"] = total
    summary["reward"] = 1.0 if (total > 0 and passed == total) else 0.0

reward_json.write_text(json.dumps(summary, indent=2) + "\n")
reward_txt.write_text("1\n" if summary["reward"] >= 1.0 else "0\n")
print("Verifier summary:", json.dumps(summary, indent=2))
PY

exit 0
