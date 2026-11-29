"""
refresh_pipeline.py
Weekly self-refresh. Re-pulls NJ lake water-quality data and weather, then
re-scores every lake with the committed model and regenerates the app's JSON.
Does NOT retrain: the validated model stays fixed, only the data updates.
Run by .github/workflows/refresh.yml on a weekly schedule (and on demand).
"""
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
    print(f"\n=== {label} ===", flush=True)
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED at step: {label}")
        sys.exit(1)

print("\nRefresh complete.")
