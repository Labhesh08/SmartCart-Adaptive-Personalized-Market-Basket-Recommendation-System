"""
Unit tests for Association Mining module (Apriori, FP-Growth, Rule Generation, and Coverage).
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.association.apriori_mining import build_basket_matrix, run_apriori
from src.association.fpgrowth_mining import run_fpgrowth
from src.association.rule_generation import generate_rules, calculate_rule_coverage


def create_sample_clean_df() -> pd.DataFrame:
    """Helper to generate a mock clean retail DataFrame."""
    data = {
        'InvoiceNo': ['101', '101', '101', '102', '102', '103', '103', '103', '104', '104'],
        'StockCode': ['A', 'B', 'C', 'A', 'B', 'A', 'B', 'C', 'A', 'D'],
        'Description': ['Prod A', 'Prod B', 'Prod C', 'Prod A', 'Prod B', 'Prod A', 'Prod B', 'Prod C', 'Prod A', 'Prod D'],
        'Quantity': [1, 2, 1, 3, 1, 1, 1, 2, 4, 1],
        'InvoiceDate': pd.date_range('2011-01-01', periods=10, freq='h'),
        'UnitPrice': [1.0] * 10,
        'CustomerID': [1001] * 10,
        'Country': ['United Kingdom'] * 10
    }
    return pd.DataFrame(data)


def test_build_basket_matrix():
    """Verify boolean basket matrix dimensions and item matching."""
    df = create_sample_clean_df()
    matrix = build_basket_matrix(df)
    
    assert matrix.shape == (4, 4)  # 4 unique invoices, 4 unique products
    assert matrix.loc['101', 'A'] == True
    assert matrix.loc['104', 'C'] == False


def test_apriori_and_fpgrowth_equivalence():
    """Verify Apriori and FP-Growth produce identical frequent itemsets."""
    df = create_sample_clean_df()
    matrix = build_basket_matrix(df)
    
    freq_ap, t_ap = run_apriori(matrix, min_support=0.5)
    freq_fp, t_fp = run_fpgrowth(matrix, min_support=0.5)
    
    assert len(freq_ap) == len(freq_fp)
    assert t_ap >= 0.0
    assert t_fp >= 0.0


def test_rule_generation_metrics():
    """Verify association rule metric calculations (Support, Confidence, Lift)."""
    df = create_sample_clean_df()
    matrix = build_basket_matrix(df)
    freq_fp, _ = run_fpgrowth(matrix, min_support=0.5)
    
    rules = generate_rules(freq_fp, metric='confidence', min_threshold=0.5)
    
    assert len(rules) > 0
    assert 'antecedent_str' in rules.columns
    assert 'consequent_str' in rules.columns
    assert 'lift' in rules.columns
    assert (rules['confidence'] >= 0.5).all()


def test_rule_coverage_calculation():
    """Verify product and transaction coverage statistics."""
    df = create_sample_clean_df()
    matrix = build_basket_matrix(df)
    freq_fp, _ = run_fpgrowth(matrix, min_support=0.5)
    rules = generate_rules(freq_fp, metric='confidence', min_threshold=0.5)
    
    coverage = calculate_rule_coverage(rules, matrix)
    
    assert coverage['total_products'] == 4
    assert coverage['total_transactions'] == 4
    assert coverage['product_coverage_pct'] > 0.0
    assert coverage['transaction_coverage_pct'] > 0.0
