"""
Single-command reproducible entrypoint for Project 2 (Host Transcriptomics).

Usage:
    python run_pipeline.py              # Runs full pipeline: fetch -> DGE -> ML benchmark
    python run_pipeline.py --skip-fetch # Skips GEO download if processed CSVs already exist
"""

import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"


def run_step(script_name: str) -> None:
    script_path = SRC_DIR / script_name
    print(f"\n>>> Running {script_name}...")
    subprocess.run([sys.executable, str(script_path)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 2: Host Transcriptomics Pipeline")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip GEO download and preprocessing")
    args = parser.parse_args()

    steps = ["dge_enrichment.py", "biomarker_panel.py"]
    if not args.skip_fetch:
        steps.insert(0, "fetch_geo.py")

    for step in steps:
        run_step(step)

    print("\nPipeline finished cleanly. Check results/ for figures, tables, and pipeline.log.")


if __name__ == "__main__":
    main()