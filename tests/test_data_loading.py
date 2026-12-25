"""
Unit tests for data loading and environment configuration.
"""

import pytest
from pathlib import Path
from src.utils.config import RAW_EXCEL_PATH, PROJECT_ROOT
from src.preprocessing.clean_data import load_raw_data


def test_project_root_and_raw_path():
    """Verify project root and raw data path exist."""
    assert PROJECT_ROOT.exists()
    assert RAW_EXCEL_PATH.exists()


def test_load_raw_data():
    """Verify raw data loading returns non-empty DataFrame."""
    df = load_raw_data(RAW_EXCEL_PATH)
    assert len(df) > 500000
    assert 'InvoiceNo' in df.columns
    assert 'StockCode' in df.columns
