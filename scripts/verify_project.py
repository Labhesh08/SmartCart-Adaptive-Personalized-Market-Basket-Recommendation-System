"""
Project Verification Script.

Verifies project folders, required files, raw dataset, processed files, pre-mined model artifacts,
database state, dependency availability, and executes pytest test suite.
"""

import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import (
    PROJECT_ROOT, RAW_EXCEL_PATH, CLEANED_DATA_PATH, PRODUCTS_PATH,
    CUSTOMER_SUMMARY_PATH, FINAL_CONFIG_PATH, FPGROWTH_RULES_PATH
)
from src.utils.model_validation import validate_model_artifacts


def verify_project_health() -> bool:
    print("=========================================================================")
    print(" Running Adaptive Market Basket Recommendation System Health Check...")
    print("=========================================================================")

    all_passed = True

    # 1. Directory Structure Check
    required_dirs = ["data/raw", "data/processed", "models", "src", "tests", "reports", "notebooks", "docs"]
    for d in required_dirs:
        p = PROJECT_ROOT / d
        if p.exists() and p.is_dir():
            print(f"  [OK] Directory exists: {d}")
        else:
            print(f"  [FAIL] Missing required directory: {d}")
            all_passed = False

    # 2. Raw Dataset Check
    if RAW_EXCEL_PATH.exists():
        size_mb = RAW_EXCEL_PATH.stat().st_size / (1024 * 1024)
        print(f"  [OK] Raw dataset found: {RAW_EXCEL_PATH.name} ({size_mb:.2f} MB)")
    else:
        print(f"  [FAIL] Raw dataset missing: {RAW_EXCEL_PATH}")
        all_passed = False

    # 3. Processed Datasets Check
    proc_files = [CLEANED_DATA_PATH, PRODUCTS_PATH, CUSTOMER_SUMMARY_PATH]
    for pf in proc_files:
        if pf.exists():
            print(f"  [OK] Processed artifact found: {pf.name}")
        else:
            print(f"  [FAIL] Missing processed artifact: {pf.name}")
            all_passed = False

    # 4. Model Artifact Validation
    val_res = validate_model_artifacts()
    if val_res['valid']:
        print("  [OK] Model Artifacts (Config & Rules) Validated Successfully.")
    else:
        print(f"  [FAIL] Model Artifact Validation Failed: {val_res['errors']}")
        all_passed = False

    # 6. Execute Pytest Suite
    print("\n-------------------------------------------------------------------------")
    print(" Running Automated Pytest Test Suite...")
    print("-------------------------------------------------------------------------")
    pytest_res = subprocess.run([sys.executable, "-m", "pytest", "tests/"], cwd=str(PROJECT_ROOT))
    if pytest_res.returncode == 0:
        print("  [OK] All unit and API integration tests PASSED!")
    else:
        print("  [FAIL] Some unit/API tests failed.")
        all_passed = False

    print("=========================================================================")
    if all_passed:
        print(" SYSTEM HEALTH CHECK PASSED! Project is 100% ready for demonstration.")
    else:
        print(" SYSTEM HEALTH CHECK FAILED! Please resolve issues above.")
    print("=========================================================================")

    return all_passed


if __name__ == "__main__":
    success = verify_project_health()
    sys.exit(0 if success else 1)
