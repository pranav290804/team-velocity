"""
=============================================================================
SOFT SIGNAL AGENT — Entry Point
=============================================================================
Run this file to execute the full pipeline:
  1. Generate mock APIQ + Event data  →  apiq_mock_data.csv
  2. Train & evaluate the ML pricing model
  3. Save best model                  →  pricing_model.pkl
  4. Run live demo predictions with revenue-capture analysis
=============================================================================
"""

import os
import subprocess
import sys


def run_step(script: str, title: str):
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print(f"{'=' * 65}")
    result = subprocess.run(
        [sys.executable, script],
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"❌  {script} exited with code {result.returncode}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ── Step 1: Generate mock APIQ data ──────────────────────────────────────
    run_step(
        os.path.join(base_dir, "generate_mock_data.py"),
        "STEP 1 / 2 — Generating Mock APIQ + Event Dataset"
    )

    # ── Step 2: Train ML model + run demo ────────────────────────────────────
    run_step(
        os.path.join(base_dir, "ml_model.py"),
        "STEP 2 / 2 — Training ML Pricing Model & Running Demo"
    )

    print("\n" + "=" * 65)
    print("  ✅  Soft Signal Agent pipeline complete!")
    print("  📁  Outputs:")
    print("       apiq_mock_data.csv  — Training dataset")
    print("       pricing_model.pkl   — Trained XGBoost model")
    print("=" * 65)
