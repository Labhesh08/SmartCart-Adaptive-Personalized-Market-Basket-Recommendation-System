"""
Unit tests for transaction building, product features, and customer features.
"""

import pytest
import pandas as pd
import numpy as np

from src.preprocessing.transaction_builder import build_transactions
from src.preprocessing.product_features import build_product_features
from src.preprocessing.customer_features import build_customer_features


def create_sample_clean_df() -> pd.DataFrame:
    """Helper to generate a mock clean retail DataFrame."""
    data = {
        'InvoiceNo': ['536365', '536365', '536367', '536367', '536368'],
        'StockCode': ['85123A', '22423', '85123A', '20725', '22423'],
        'Description': [
            'WHITE HANGING HEART T-LIGHT HOLDER',
            'REGENCY CAKESTAND 3 TIER',
            'WHITE HANGING HEART T-LIGHT HOLDER',
            'LUNCH BAG RED RETROSPOT',
            'REGENCY CAKESTAND 3 TIER'
        ],
        'Quantity': [6, 2, 12, 10, 1],
        'InvoiceDate': pd.to_datetime([
            '2011-01-01 08:30:00',
            '2011-01-01 08:30:00',
            '2011-01-02 10:15:00',
            '2011-01-02 10:15:00',
            '2011-01-05 14:20:00'
        ]),
        'UnitPrice': [2.55, 12.75, 2.55, 1.65, 12.75],
        'CustomerID': [17850.0, 17850.0, 17850.0, 12431.0, 17850.0],
        'Country': ['United Kingdom'] * 5
    }
    return pd.DataFrame(data)


def test_build_transactions():
    """Test contextual feature extraction and multi-product basket counting."""
    df = create_sample_clean_df()
    df_tx, stats = build_transactions(df)
    
    assert 'Hour' in df_tx.columns
    assert 'DayOfWeek' in df_tx.columns
    assert 'Month' in df_tx.columns
    assert 'Season' in df_tx.columns
    
    assert stats['total_invoices'] == 3
    assert stats['multi_product_baskets'] == 2  # Invoices 536365 and 536367 have 2 items
    assert stats['single_item_baskets'] == 1     # Invoice 536368 has 1 item


def test_build_product_features():
    """Test product-level feature aggregation and category assignment."""
    df = create_sample_clean_df()
    df_prod, stats = build_product_features(df)
    
    assert 'StockCode' in df_prod.columns
    assert 'category' in df_prod.columns
    assert 'category_source' in df_prod.columns
    assert 'total_quantity' in df_prod.columns
    assert len(df_prod) == 3  # 3 distinct stock codes


def test_build_customer_features():
    """Test customer summary and customer-product history generation."""
    df = create_sample_clean_df()
    df_summary, df_history, stats = build_customer_features(df)
    
    assert 'total_transactions' in df_summary.columns
    assert 'days_since_last_transaction' in df_summary.columns
    assert len(df_summary) == 2  # Customers 17850 and 12431
    
    assert 'CustomerID' in df_history.columns
    assert 'StockCode' in df_history.columns
    assert 'days_since_last_purchase' in df_history.columns
