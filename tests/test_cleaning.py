"""
Unit tests for data cleaning and filtering logic.
"""

import pytest
import pandas as pd
import numpy as np

from src.preprocessing.clean_data import clean_dataset
from src.preprocessing.category_infer import infer_category


def create_sample_raw_df() -> pd.DataFrame:
    """Helper to generate a mock raw retail DataFrame."""
    data = {
        'InvoiceNo': ['536365', 'C536366', '536367', '536368', '536369', '536370', '536371'],
        'StockCode': ['85123A', '85123A', 'POST', '22423', '22423', '22423', '20725'],
        'Description': ['White Hanging Heart T-Light Holder', 'White Hanging Heart T-Light Holder', 'POSTAGE', None, ' Regency Cakestand 3 Tier ', 'REGENCY CAKESTAND 3 TIER', 'Lunch Bag Red Retrospot'],
        'Quantity': [6, -6, 1, 5, -2, 0, 10],
        'InvoiceDate': pd.date_range('2011-01-01', periods=7, freq='D'),
        'UnitPrice': [2.55, 2.55, 18.0, 12.75, 12.75, 0.0, 1.65],
        'CustomerID': [17850.0, 17850.0, 12431.0, 13047.0, 13047.0, None, 13047.0],
        'Country': ['United Kingdom'] * 7
    }
    return pd.DataFrame(data)


def test_cancellation_filtering():
    """Verify that 'C' prefixed cancellation invoices are filtered out."""
    df = create_sample_raw_df()
    df_clean, stats = clean_dataset(df)
    assert not any(df_clean['InvoiceNo'].str.startswith('C'))
    assert stats['cancellation_rows_removed'] >= 1


def test_service_code_filtering():
    """Verify that non-merchandise service codes like 'POST' are filtered out."""
    df = create_sample_raw_df()
    df_clean, stats = clean_dataset(df)
    assert 'POST' not in df_clean['StockCode'].values
    assert stats['service_code_rows_removed'] >= 1


def test_missing_description_filtering():
    """Verify rows with null or empty description are removed."""
    df = create_sample_raw_df()
    df_clean, stats = clean_dataset(df)
    assert not df_clean['Description'].isnull().any()


def test_quantity_price_filtering():
    """Verify that Quantity <= 0 and UnitPrice <= 0 rows are filtered."""
    df = create_sample_raw_df()
    df_clean, stats = clean_dataset(df)
    assert (df_clean['Quantity'] > 0).all()
    assert (df_clean['UnitPrice'] > 0).all()


def test_description_standardization():
    """Verify description casing, whitespace stripping, and canonical mapping."""
    df = create_sample_raw_df()
    df_clean, stats = clean_dataset(df)
    # Check that ' Regency Cakestand 3 Tier ' is uppercase and stripped
    for desc in df_clean['Description']:
        assert desc == desc.upper()
        assert desc == desc.strip()


def test_category_inference():
    """Verify category inference from description keywords."""
    cat, src = infer_category("LUNCH BAG RED RETROSPOT")
    assert cat == "Bags"
    assert src == "description_keyword"

    cat, src = infer_category("WHITE HANGING HEART T-LIGHT HOLDER")
    assert cat in ["Lighting & Candles", "Home Decor"]
    assert src == "description_keyword"

    cat, src = infer_category("UNKNOWN PRODUCT XYZ 123")
    assert cat == "Unknown"
    assert src == "description_keyword"
