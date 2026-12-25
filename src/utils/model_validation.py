"""
Model Artifact Validation Module.

Ensures that pre-computed research model artifacts (models/final_model_config.json,
models/fpgrowth_rules.parquet) exist, are uncorrupted, and have valid weights and keys
before application startup.
"""

import json
import logging
import sys
import pandas as pd
from typing import Dict, Any, List
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import PROJECT_ROOT, FINAL_CONFIG_PATH, ADAPTIVE_CONFIG_PATH, FPGROWTH_RULES_PATH

logger = logging.getLogger(__name__)


def validate_model_artifacts() -> Dict[str, Any]:
    """
    Validates pre-mined rules and frozen configuration artifacts.
    
    Returns:
        Dict containing 'valid' (bool), 'errors' (list of str), and 'warnings' (list of str).
    """
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Validate Configuration JSON File
    config_path = FINAL_CONFIG_PATH if FINAL_CONFIG_PATH.exists() else ADAPTIVE_CONFIG_PATH

    if not config_path.exists():
        errors.append(f"Model configuration file not found at: {config_path}")
    else:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config_data = json.load(f)

            # Check weights
            weights = config_data.get("weights")
            if not weights:
                # Fallback to top-level keys
                weights = {
                    'w_assoc': config_data.get('association_weight', 0.50),
                    'w_personal': config_data.get('personal_weight', 0.20),
                    'w_recency': config_data.get('recency_weight', 0.15),
                    'w_comp': config_data.get('complementarity_weight', 0.10),
                    'w_redundancy': config_data.get('redundancy_weight', 0.05)
                }

            weight_sum = sum(weights.values())
            if abs(weight_sum - 1.0) > 1e-4:
                errors.append(f"Model weight sum is {weight_sum:.4f}, expected 1.0000.")

            # Check lambda recency decay
            lambda_val = config_data.get("lambda_recency", config_data.get("lambda"))
            if lambda_val is None or float(lambda_val) <= 0:
                errors.append("Invalid or missing 'lambda_recency' decay parameter in model config.")

            # Check model version
            model_ver = config_data.get("model_version", config_data.get("selected_model"))
            if not model_ver:
                warnings.append("Model version key not explicitly specified in configuration.")

        except Exception as e:
            errors.append(f"Corrupted configuration JSON file at {config_path}: {e}")

    # 2. Validate Pre-mined Rules Parquet File
    if not FPGROWTH_RULES_PATH.exists():
        errors.append(f"Pre-mined FP-Growth rules file not found at: {FPGROWTH_RULES_PATH}")
    else:
        try:
            rules_df = pd.read_parquet(FPGROWTH_RULES_PATH)
            if len(rules_df) == 0:
                errors.append(f"Rules parquet file at {FPGROWTH_RULES_PATH} is empty.")

            required_cols = {'confidence', 'lift'}
            has_ant = 'antecedents' in rules_df.columns or 'antecedent_str' in rules_df.columns or 'antecedent_set' in rules_df.columns
            has_cons = 'consequents' in rules_df.columns or 'consequent_str' in rules_df.columns or 'consequent_set' in rules_df.columns
            
            if not required_cols.issubset(set(rules_df.columns)) or not (has_ant and has_cons):
                errors.append("Rules parquet file missing required antecedent, consequent, confidence, or lift columns.")

        except Exception as e:
            errors.append(f"Corrupted rules parquet file at {FPGROWTH_RULES_PATH}: {e}")

    is_valid = len(errors) == 0
    if is_valid:
        logger.info("Model artifacts validation PASSED: Rules and Config are valid and intact.")
    else:
        logger.error(f"Model artifacts validation FAILED: {errors}")

    return {
        'valid': is_valid,
        'errors': errors,
        'warnings': warnings
    }


if __name__ == "__main__":
    res = validate_model_artifacts()
    print(f"Validation Valid: {res['valid']}")
    if res['errors']:
        print("Errors:", res['errors'])
    if res['warnings']:
        print("Warnings:", res['warnings'])
