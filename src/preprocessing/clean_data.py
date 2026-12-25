"""
Data Loading and Cleaning Module for Online Retail Dataset.

Loads the raw Excel dataset, performs rigorous cleaning, removes cancellation/return records,
filters non-merchandise service stock codes, normalizes product descriptions, and establishes
a canonical StockCode -> Description mapping.
"""

import logging
import re
from pathlib import Path
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np

from src.utils.config import RAW_EXCEL_PATH, SERVICE_CODES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data(file_path: Path = RAW_EXCEL_PATH) -> pd.DataFrame:
    """
    Safely loads the raw Excel dataset.
    
    Args:
        file_path (Path): Path to the Excel file.
        
    Returns:
        pd.DataFrame: Loaded raw pandas DataFrame.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Raw data file not found at {file_path}")
        
    logger.info(f"Loading raw Excel dataset from: {file_path}")
    df = pd.read_excel(file_path)
    logger.info(f"Successfully loaded {len(df)} raw rows and {df.shape[1]} columns.")
    return df


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans raw retail dataset and tracks detailed audit metrics.
    
    Args:
        df (pd.DataFrame): Raw retail DataFrame.
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: (Cleaned DataFrame, Audit Statistics Dictionary)
    """
    stats = {}
    original_rows = len(df)
    stats['original_rows'] = original_rows
    stats['original_invoices'] = df['InvoiceNo'].nunique()
    stats['original_stock_codes'] = df['StockCode'].astype(str).str.strip().nunique()
    stats['original_customers'] = df['CustomerID'].dropna().nunique()
    
    logger.info("Beginning data cleaning pipeline...")
    
    # Work on a copy
    df_clean = df.copy()
    
    # 1. Clean StockCode & InvoiceNo strings
    df_clean['InvoiceNo'] = df_clean['InvoiceNo'].astype(str).str.strip()
    df_clean['StockCode'] = df_clean['StockCode'].astype(str).str.strip()
    
    # 2. Cancellations Removal (InvoiceNo starts with 'C')
    cancellation_mask = df_clean['InvoiceNo'].str.startswith('C', na=False)
    cancellation_count = int(cancellation_mask.sum())
    stats['cancellation_rows_removed'] = cancellation_count
    df_clean = df_clean[~cancellation_mask]
    logger.info(f"Removed {cancellation_count} cancellation rows ('C' prefix).")
    
    # 3. Missing Description Removal
    missing_desc_mask = df_clean['Description'].isnull() | (df_clean['Description'].astype(str).str.strip() == '')
    missing_desc_count = int(missing_desc_mask.sum())
    stats['missing_description_rows_removed'] = missing_desc_count
    df_clean = df_clean[~missing_desc_mask]
    logger.info(f"Removed {missing_desc_count} rows with missing descriptions.")
    
    # 4. Standardize Description text
    df_clean['Description'] = (
        df_clean['Description']
        .astype(str)
        .str.strip()
        .str.upper()
        .apply(lambda x: re.sub(r'\s+', ' ', x))
    )
    
    # 5. Invalid Quantity Removal (Quantity <= 0)
    invalid_qty_mask = df_clean['Quantity'] <= 0
    invalid_qty_count = int(invalid_qty_mask.sum())
    stats['invalid_quantity_rows_removed'] = invalid_qty_count
    df_clean = df_clean[~invalid_qty_mask]
    logger.info(f"Removed {invalid_qty_count} rows with Quantity <= 0.")
    
    # 6. Invalid UnitPrice Removal (UnitPrice <= 0)
    invalid_price_mask = df_clean['UnitPrice'] <= 0
    invalid_price_count = int(invalid_price_mask.sum())
    stats['invalid_price_rows_removed'] = invalid_price_count
    df_clean = df_clean[~invalid_price_mask]
    logger.info(f"Removed {invalid_price_count} rows with UnitPrice <= 0.")
    
    # 7. Non-merchandise / Service Code Filtering
    service_code_mask = df_clean['StockCode'].isin(SERVICE_CODES)
    service_code_count = int(service_code_mask.sum())
    stats['service_code_rows_removed'] = service_code_count
    df_clean = df_clean[~service_code_mask]
    logger.info(f"Removed {service_code_count} non-merchandise service code rows.")
    
    # 8. Canonical StockCode -> Description Standardization
    # Find all description variants for each StockCode
    code_desc_mapping = (
        df_clean.groupby(['StockCode', 'Description'])
        .size()
        .reset_index(name='count')
        .sort_values(['StockCode', 'count'], ascending=[True, False])
    )
    
    # Identify StockCodes with multiple descriptions
    multi_desc_codes = code_desc_mapping.groupby('StockCode')['Description'].nunique()
    multi_desc_count = (multi_desc_codes > 1).sum()
    stats['stock_codes_with_multiple_descriptions'] = int(multi_desc_count)
    logger.info(f"Found {multi_desc_count} StockCodes associated with multiple description variants.")
    
    # Select top description for each StockCode
    canonical_map = code_desc_mapping.drop_duplicates(subset=['StockCode'], keep='first').set_index('StockCode')['Description'].to_dict()
    df_clean['Description'] = df_clean['StockCode'].map(canonical_map)
    
    # 9. Clean CustomerID (keep float or int, fill NaNs as None/NaN)
    # CustomerID is kept missing when genuinely unavailable
    stats['cleaned_rows'] = len(df_clean)
    stats['cleaned_invoices'] = df_clean['InvoiceNo'].nunique()
    stats['cleaned_stock_codes'] = df_clean['StockCode'].nunique()
    stats['cleaned_descriptions'] = df_clean['Description'].nunique()
    stats['cleaned_customers'] = df_clean['CustomerID'].dropna().nunique()
    stats['customer_id_missing_count'] = int(df_clean['CustomerID'].isnull().sum())
    stats['customer_id_coverage_pct'] = float((df_clean['CustomerID'].notnull().sum() / len(df_clean)) * 100)
    
    # Date Range
    stats['min_date'] = str(df_clean['InvoiceDate'].min())
    stats['max_date'] = str(df_clean['InvoiceDate'].max())
    
    logger.info(f"Data cleaning complete. Final dataset size: {len(df_clean)} rows.")
    return df_clean, stats
