import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("Pull raw WQP data", "scripts/pull_nj_data.py"),
    ("Pull NJ lake stations", "scripts/pull_nj_stations.py"),
    ("Clean and merge", "scripts/clean_nj_data.py"),
]

for label, script in STEPS:
    print(f"\n=== {label} ===")
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED at step: {label}")
        sys.exit(1)

print("\nAll steps succeeded.")