"""
Apriori Frequent Itemset Mining Module.

Constructs one-hot encoded invoice transaction matrix and executes Apriori algorithm
to discover frequent itemsets above configurable minimum support thresholds.
"""

import time
import logging
from typing import Tuple

import pandas as pd
from mlxtend.frequent_patterns import apriori

logger = logging.getLogger(__name__)


def build_basket_matrix(df_tx: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a binary one-hot transaction matrix (InvoiceNo x StockCode).
    
    Args:
        df_tx (pd.DataFrame): Cleaned transaction DataFrame.
        
    Returns:
        pd.DataFrame: Boolean DataFrame where rows are InvoiceNo and columns are StockCodes.
    """
    logger.info("Constructing one-hot transaction matrix for itemset mining...")
    basket_matrix = (
        df_tx.groupby(['InvoiceNo', 'StockCode'])['Quantity']
        .sum()
        .unstack(fill_value=0)
        .astype(bool)
    )
    logger.info(f"Transaction matrix built with shape {basket_matrix.shape} (Invoices x Products).")
    return basket_matrix


def run_apriori(basket_matrix: pd.DataFrame, min_support: float = 0.01) -> Tuple[pd.DataFrame, float]:
    """
    Executes Apriori frequent itemset mining.
    
    Args:
        basket_matrix (pd.DataFrame): One-hot transaction matrix.
        min_support (float): Minimum support threshold (0.0 to 1.0).
        
    Returns:
        Tuple[pd.DataFrame, float]: (Frequent Itemsets DataFrame, Runtime in seconds)
    """
    logger.info(f"Running Apriori algorithm with min_support = {min_support}...")
    start_time = time.time()
    
    frequent_itemsets = apriori(
        basket_matrix,
        min_support=min_support,
        use_colnames=True
    )
    
    runtime = time.time() - start_time
    # Calculate itemset length
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)
    
    logger.info(f"Apriori completed in {runtime:.2f}s. Discovered {len(frequent_itemsets)} frequent itemsets.")
    return frequent_itemsets, runtime
