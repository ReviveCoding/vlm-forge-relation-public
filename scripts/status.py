import json
from pathlib import Path

summary = Path(__file__).resolve().parents[1] / "results/reference_v2/summary.json"
print(json.dumps(json.loads(summary.read_text())["corrected_96"], indent=2))
