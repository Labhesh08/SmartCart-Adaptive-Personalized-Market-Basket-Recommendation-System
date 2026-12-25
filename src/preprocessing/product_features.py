"""
Product Feature Generation Module.

Computes product-level statistics, aggregates total demand, pricing, transaction frequencies,
unique customer counts, purchase date bounds, and applies transparent category inference.
"""

import logging
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np

from src.preprocessing.category_infer import infer_category

logger = logging.getLogger(__name__)


def build_product_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes product-level summary dataset with transparent category inference.
    
    Args:
        df (pd.DataFrame): Cleaned transaction DataFrame.
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: (Product Features DataFrame, Category Stats Dictionary)
    """
    logger.info("Computing product-level features and transparent category inference...")
    
    product_group = df.groupby(['StockCode', 'Description'])
    
    product_stats = product_group.agg(
        total_quantity=('Quantity', 'sum'),
        number_of_transactions=('InvoiceNo', 'nunique'),
        number_of_customers=('CustomerID', lambda x: x.dropna().nunique()),
        average_unit_price=('UnitPrice', 'mean'),
        first_purchase_date=('InvoiceDate', 'min'),
        last_purchase_date=('InvoiceDate', 'max')
    ).reset_index()
    
    # Infer categories transparently
    categories_and_sources = product_stats['Description'].apply(infer_category)
    product_stats['category'] = [cat for cat, src in categories_and_sources]
    product_stats['category_source'] = [src for cat, src in categories_and_sources]
    
    # Sort by number of transactions descending
    product_stats = product_stats.sort_values('number_of_transactions', ascending=False).reset_index(drop=True)
    
    # Category Distribution Stats
    cat_counts = product_stats['category'].value_counts().to_dict()
    
    stats = {
        'total_unique_products': len(product_stats),
        'category_distribution': cat_counts
    }
    
    logger.info(f"Product feature computation complete for {len(product_stats)} unique products.")
    return product_stats, stats
