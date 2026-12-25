"""
Configuration and Path Management for Adaptive Personalized Market Basket Recommendation System.
Provides platform-independent path references using pathlib.Path, centralizes dataset constants,
and defines DevelopmentConfig, TestingConfig, and ProductionConfig environments.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Type

# Project Root Directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_EXCEL_PATH = RAW_DATA_DIR / "Online Retail.xlsx"

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_online_retail.parquet"
TRANSACTIONS_PATH = PROCESSED_DATA_DIR / "transactions.parquet"
CUSTOMER_SUMMARY_PATH = PROCESSED_DATA_DIR / "customer_summary.parquet"
CUSTOMER_HISTORY_PATH = PROCESSED_DATA_DIR / "customer_history.parquet"
PRODUCTS_PATH = PROCESSED_DATA_DIR / "products.parquet"
PREPROCESSING_REPORT_PATH = PROCESSED_DATA_DIR / "PREPROCESSING_REPORT.md"
ROOT_PREPROCESSING_REPORT_PATH = PROJECT_ROOT / "PREPROCESSING_REPORT.md"

# Model Artifact Paths
FINAL_CONFIG_PATH = MODELS_DIR / "final_model_config.json"
ADAPTIVE_CONFIG_PATH = MODELS_DIR / "adaptive_config.json"
FPGROWTH_RULES_PATH = MODELS_DIR / "fpgrowth_rules.parquet"
APRIORI_RULES_PATH = MODELS_DIR / "apriori_rules.parquet"

# Service / Non-merchandise StockCodes to filter out
SERVICE_CODES = {
    'POST',        # POSTAGE
    'DOT',         # DOTCOM POSTAGE
    'M',           # Manual
    'D',           # Discount
    'S',           # SAMPLES
    'AMAZONFEE',   # Amazon Fee
    'CRUK',        # Cancer Research UK Donation
    'BANK CHARGES',# Bank Charges
    'PADS',        # Pads
    'DCGSSGIRL',   # Girls Party Set
    'DCGSSBOY',    # Boys Party Set
    'B',           # Adjustments
    'm'            # Manual lowercase
}


def ensure_directories_exist() -> None:
    """Ensures all required project directories exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logging(log_level: int = logging.INFO) -> logging.Logger:
    """Sets up application structured logging to file and console."""
    ensure_directories_exist()
    log_file = LOGS_DIR / "app.log"

    logger = logging.getLogger("AdaptiveRecommender")
    logger.setLevel(log_level)

    if not logger.handlers:
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_formatter = logging.Formatter("[%(levelname)s] %(message)s")
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    return logger
