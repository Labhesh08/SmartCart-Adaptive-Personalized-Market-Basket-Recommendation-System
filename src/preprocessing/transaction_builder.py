"""
Transaction Builder Module for Market Basket Analysis.

Transforms cleaned transaction records into transaction representation,
constructs distinct basket itemsets for association mining, extracts temporal/context features,
and computes basket-level statistics.
"""

import logging
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def get_season(month: int) -> str:
    """
    Map month integer (1-12) to UK Meteorological Season.
    
    Args:
        month (int): Month number.
        
    Returns:
        str: Season name.
    """
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Spring"
    elif month in (6, 7, 8):
        return "Summer"
    else:
        return "Autumn"


def build_transactions(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Constructs contextualized transactions dataset and association basket representation.
    
    Args:
        df (pd.DataFrame): Cleaned retail DataFrame.
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: (Contextualized Transactions DataFrame, Basket Statistics)
    """
    logger.info("Building contextualized transactions and basket representations...")
    
    df_tx = df.copy()
    
    # Ensure datetime format
    df_tx['InvoiceDate'] = pd.to_datetime(df_tx['InvoiceDate'])
    
    # Extract Context Features
    df_tx['Hour'] = df_tx['InvoiceDate'].dt.hour
    df_tx['DayOfWeek'] = df_tx['InvoiceDate'].dt.dayofweek  # 0=Mon, 6=Sun
    df_tx['DayName'] = df_tx['InvoiceDate'].dt.day_name()
    df_tx['Month'] = df_tx['InvoiceDate'].dt.month
    df_tx['Season'] = df_tx['Month'].apply(get_season)
    
    # Calculate unique items per invoice (basket size)
    basket_sizes = df_tx.groupby('InvoiceNo')['StockCode'].nunique()
    
    total_invoices = len(basket_sizes)
    single_item_baskets = int((basket_sizes == 1).sum())
    multi_product_baskets = int((basket_sizes >= 2).sum())
    
    stats = {
        'total_invoices': total_invoices,
        'single_item_baskets': single_item_baskets,
        'multi_product_baskets': multi_product_baskets,
        'multi_product_baskets_pct': float((multi_product_baskets / total_invoices) * 100),
        'mean_basket_size': float(basket_sizes.mean()),
        'median_basket_size': float(basket_sizes.median()),
        'max_basket_size': int(basket_sizes.max()),
        'min_basket_size': int(basket_sizes.min())
    }
    
    logger.info(
        f"Transactions built: {total_invoices} unique invoices, "
        f"{multi_product_baskets} ({stats['multi_product_baskets_pct']:.2f}%) contain >= 2 unique items."
    )
    
    return df_tx, stats
