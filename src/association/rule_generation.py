"""
Association Rule Generation and Evaluation Module.

Derives association rules (A => B) from frequent itemsets, calculates Support, Confidence,
and Lift metrics, measures rule lengths, formats string representations, and evaluates rule coverage.
"""

import logging
from typing import Tuple, Dict, Any, Set

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import association_rules

logger = logging.getLogger(__name__)


def generate_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str = "confidence",
    min_threshold: float = 0.1
) -> pd.DataFrame:
    """
    Generates association rules from frequent itemsets.
    
    Args:
        frequent_itemsets (pd.DataFrame): Frequent itemsets derived from Apriori or FP-Growth.
        metric (str): Metric threshold filter ('confidence', 'lift', 'support').
        min_threshold (float): Minimum metric threshold.
        
    Returns:
        pd.DataFrame: Formatted DataFrame of association rules.
    """
    if len(frequent_itemsets) == 0:
        logger.warning("Frequent itemsets DataFrame is empty. Returning empty rules DataFrame.")
        return pd.DataFrame(columns=[
            'antecedents', 'consequents', 'antecedent_support', 'consequent_support',
            'support', 'confidence', 'lift', 'leverage', 'conviction',
            'antecedent_str', 'consequent_str', 'antecedent_len', 'consequent_len', 'rule_length'
        ])
        
    logger.info(f"Generating association rules (metric={metric}, min_threshold={min_threshold})...")
    rules = association_rules(
        frequent_itemsets,
        metric=metric,
        min_threshold=min_threshold
    )
    
    if len(rules) == 0:
        logger.warning(f"No rules generated above threshold {min_threshold}.")
        return pd.DataFrame(columns=[
            'antecedents', 'consequents', 'antecedent_support', 'consequent_support',
            'support', 'confidence', 'lift', 'leverage', 'conviction',
            'antecedent_str', 'consequent_str', 'antecedent_len', 'consequent_len', 'rule_length'
        ])

    # Rule length metrics
    rules['antecedent_len'] = rules['antecedents'].apply(len)
    rules['consequent_len'] = rules['consequents'].apply(len)
    rules['rule_length'] = rules['antecedent_len'] + rules['consequent_len']
    
    # String representations for Parquet persistence
    rules['antecedent_str'] = rules['antecedents'].apply(lambda x: ", ".join(sorted(list(x))))
    rules['consequent_str'] = rules['consequents'].apply(lambda x: ", ".join(sorted(list(x))))
    
    # Sort by Lift descending
    rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)
    
    logger.info(f"Successfully generated {len(rules)} association rules.")
    return rules


def calculate_rule_coverage(rules: pd.DataFrame, basket_matrix: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates transaction coverage and product catalog coverage of generated rules.
    
    Args:
        rules (pd.DataFrame): Association rules DataFrame.
        basket_matrix (pd.DataFrame): One-hot transaction matrix.
        
    Returns:
        Dict[str, float]: Coverage metrics dictionary.
    """
    if len(rules) == 0:
        return {
            'product_coverage_count': 0,
            'total_products': basket_matrix.shape[1],
            'product_coverage_pct': 0.0,
            'transaction_coverage_pct': 0.0
        }
        
    total_products = basket_matrix.shape[1]
    total_transactions = len(basket_matrix)
    
    # Unique products involved in rules (antecedents or consequents)
    rule_products: Set[str] = set()
    for ant in rules['antecedents']:
        rule_products.update(ant)
    for con in rules['consequents']:
        rule_products.update(con)
        
    product_coverage_pct = float((len(rule_products) / total_products) * 100)
    
    # Invoices covered by at least one rule antecedent
    # Extract unique antecedents
    unique_antecedents = rules['antecedents'].unique()
    covered_invoices = set()
    
    for ant in unique_antecedents:
        ant_list = list(ant)
        if len(ant_list) == 1:
            matched_idx = basket_matrix.index[basket_matrix[ant_list[0]]]
        else:
            matched_idx = basket_matrix.index[basket_matrix[ant_list].all(axis=1)]
        covered_invoices.update(matched_idx)
        
    transaction_coverage_pct = float((len(covered_invoices) / total_transactions) * 100)
    
    return {
        'product_coverage_count': len(rule_products),
        'total_products': total_products,
        'product_coverage_pct': product_coverage_pct,
        'covered_invoices_count': len(covered_invoices),
        'total_transactions': total_transactions,
        'transaction_coverage_pct': transaction_coverage_pct
    }
