"""
FP-Growth Frequent Itemset Mining Module.

Executes pattern-tree (FP-Growth) frequent itemset mining algorithm to discover
frequent itemsets above configurable minimum support thresholds.
"""

import time
import logging
from typing import Tuple

import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

logger = logging.getLogger(__name__)


def run_fpgrowth(basket_matrix: pd.DataFrame, min_support: float = 0.01) -> Tuple[pd.DataFrame, float]:
    """
    Executes FP-Growth frequent itemset mining.
    
    Args:
        basket_matrix (pd.DataFrame): One-hot transaction matrix.
        min_support (float): Minimum support threshold (0.0 to 1.0).
        
    Returns:
        Tuple[pd.DataFrame, float]: (Frequent Itemsets DataFrame, Runtime in seconds)
    """
    logger.info(f"Running FP-Growth algorithm with min_support = {min_support}...")
    start_time = time.time()
    
    frequent_itemsets = fpgrowth(
        basket_matrix,
        min_support=min_support,
        use_colnames=True
    )
    
    runtime = time.time() - start_time
    # Calculate itemset length
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(len)
    
    logger.info(f"FP-Growth completed in {runtime:.2f}s. Discovered {len(frequent_itemsets)} frequent itemsets.")
    return frequent_itemsets, runtime
