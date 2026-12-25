"""
Customer Features and Personalization History Module.

Generates customer-level summary features (total transactions, item volume, purchase frequency, recency)
and customer-product pair purchase histories for personalization models without data leakage.
"""

import logging
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def build_customer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Computes customer summary features and customer-product purchase history.
    
    Args:
        df (pd.DataFrame): Cleaned transaction DataFrame.
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
            (Customer Summary DataFrame, Customer Product History DataFrame, Customer Stats Dict)
    """
    logger.info("Computing customer summary and product-level purchase history...")
    
    # Filter for valid non-null CustomerID
    df_cust = df.dropna(subset=['CustomerID']).copy()
    df_cust['CustomerID'] = df_cust['CustomerID'].astype(int)
    
    max_dataset_date = df['InvoiceDate'].max()
    
    # 1. Customer Summary
    cust_summary = df_cust.groupby('CustomerID').agg(
        total_transactions=('InvoiceNo', 'nunique'),
        total_items=('Quantity', 'sum'),
        unique_products=('StockCode', 'nunique'),
        first_purchase_date=('InvoiceDate', 'min'),
        last_purchase_date=('InvoiceDate', 'max')
    ).reset_index()
    
    # Calculate days since last transaction relative to overall max date
    cust_summary['days_since_last_transaction'] = (
        (max_dataset_date - cust_summary['last_purchase_date']).dt.total_seconds() / (24 * 3600)
    ).round(2)
    
    # Calculate active span in days
    span_days = ((cust_summary['last_purchase_date'] - cust_summary['first_purchase_date']).dt.total_seconds() / (24 * 3600)).clip(lower=1)
    cust_summary['purchase_frequency'] = (cust_summary['total_transactions'] / span_days).round(4)
    
    cust_summary = cust_summary.sort_values('total_transactions', ascending=False).reset_index(drop=True)
    
    # 2. Customer-Product Pair Purchase History
    cust_prod_history = df_cust.groupby(['CustomerID', 'StockCode']).agg(
        purchase_count=('InvoiceNo', 'nunique'),
        total_quantity=('Quantity', 'sum'),
        first_purchase_date=('InvoiceDate', 'min'),
        last_purchase_date=('InvoiceDate', 'max')
    ).reset_index()
    
    cust_prod_history['days_since_last_purchase'] = (
        (max_dataset_date - cust_prod_history['last_purchase_date']).dt.total_seconds() / (24 * 3600)
    ).round(2)
    
    cust_prod_history = cust_prod_history.sort_values(['CustomerID', 'purchase_count'], ascending=[True, False]).reset_index(drop=True)
    
    stats = {
        'total_unique_customers': len(cust_summary),
        'repeat_customers': int((cust_summary['total_transactions'] >= 2).sum()),
        'repeat_customers_pct': float(((cust_summary['total_transactions'] >= 2).sum() / len(cust_summary)) * 100),
        'total_customer_product_pairs': len(cust_prod_history)
    }
    
    logger.info(
        f"Customer feature computation complete. "
        f"Unique customers: {len(cust_summary)}, Customer-product pairs: {len(cust_prod_history)}."
    )
    
    return cust_summary, cust_prod_history, stats
