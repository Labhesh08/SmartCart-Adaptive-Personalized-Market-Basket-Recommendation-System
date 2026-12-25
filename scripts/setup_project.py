"""
Project Guided Setup & Initialization Script.

Guides a new user or fresh virtual environment through project directory creation,
database initialization, catalog seeding, model artifact verification, and health testing.
"""

import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import ensure_directories_exist, PROJECT_ROOT
from src.utils.model_validation import validate_model_artifacts


def setup_project() -> None:
    print("=========================================================================")
    print(" Setting up Adaptive Personalized Market Basket Recommendation Project...")
    print("=========================================================================")

    # Step 1: Ensure directories
    print("1. Creating required project directories...")
    ensure_directories_exist()
    print("   Done.")

    # Step 2: Validate Frozen Model Artifacts
    print("\n2. Validating Pre-computed Research Model Artifacts...")
    val_res = validate_model_artifacts()
    if val_res['valid']:
        print("   Done. Model rules and configuration verified!")
    else:
        print(f"   WARNING: Model artifact validation failed: {val_res['errors']}")

    print("\n=========================================================================")
    print(" SETUP COMPLETE!")
    print(" Run the Mid-Sem console demo with: python midsem_demo.py")
    print(" Or run verification with:          python scripts/verify_project.py")
    print("=========================================================================")


if __name__ == "__main__":
    setup_project()
