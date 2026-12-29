"""Single-command reproducible runner for Project 1 (Oral Microbiome ML)."""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
STEPS = [
    "fetch_microbiome.py",
    "compositional_stats.py",
    "microbiome_ml.py",
]


def main() -> None:
    for script in STEPS:
        script_path = SRC_DIR / script
        print(f"\n>>> Running {script}...")
        subprocess.run([sys.executable, str(script_path)], check=True)
    print("\nPipeline finished cleanly. Check 01-oral-microbiome-ml/results/ for figures and tables.")


if __name__ == "__main__":
    main()