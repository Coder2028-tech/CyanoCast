# Runs the whole data refresh end to end
# GitHub Action calls this once a week: it re-pulls the lake data and weather, re-scores every lake with the saved model, and rewrites the app's JSON
# Does NOT retrain, the model stays fixed so the numbers we validated describe what is actually deployed.

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("Pull raw WQP data", "scripts/pull_nj_data.py"),
    ("Pull NJ lake stations", "scripts/pull_nj_stations.py"),
    ("Clean and merge", "scripts/clean_nj_data.py"),
    ("Pull weather (NASA POWER)", "scripts/pull_weather.py"),
    ("Re-score lakes and export app JSON", "scripts/export_frontend.py"),
]

for label, script in STEPS:
    print(f"\n === {label} ===", flush=True)
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED at step: {label}")
        sys.exit(1)

print("\nRefresh complete.")
