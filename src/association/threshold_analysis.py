"""
Systematic Threshold Grid Experimentation and Benchmark Module.

Executes multi-threshold experiments across Support and Confidence parameters,
benchmarks Apriori vs FP-Growth runtime, tracks rule yields, average rule lengths,
product catalog coverage, transaction coverage, and exports figures and CSV results.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.config import PROJECT_ROOT
from src.association.apriori_mining import run_apriori
from src.association.fpgrowth_mining import run_fpgrowth
from src.association.rule_generation import generate_rules, calculate_rule_coverage

logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CSV_PATH = REPORTS_DIR / "association_threshold_results.csv"


def run_threshold_experiments(
    basket_matrix: pd.DataFrame,
    support_thresholds: List[float] = [0.01, 0.012, 0.015, 0.02, 0.03, 0.05],
    confidence_thresholds: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5]
) -> pd.DataFrame:
    """
    Executes threshold grid search experiments across Support and Confidence ranges.
    
    Args:
        basket_matrix (pd.DataFrame): One-hot transaction matrix.
        support_thresholds (List[float]): Support thresholds to evaluate.
        confidence_thresholds (List[float]): Confidence thresholds to evaluate.
        
    Returns:
        pd.DataFrame: Comprehensive experiment results DataFrame.
    """
    logger.info("Starting systematic threshold grid search experiments...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    records = []
    
    for supp in support_thresholds:
        # Benchmark FP-Growth
        freq_fp, t_fp = run_fpgrowth(basket_matrix, min_support=supp)
        # Benchmark Apriori
        freq_ap, t_ap = run_apriori(basket_matrix, min_support=supp)
        
        speedup = float(t_ap / t_fp) if t_fp > 0 else 1.0
        n_itemsets = len(freq_fp)
        
        for conf in confidence_thresholds:
            rules = generate_rules(freq_fp, metric="confidence", min_threshold=conf)
            n_rules = len(rules)
            avg_rule_len = float(rules['rule_length'].mean()) if n_rules > 0 else 0.0
            
            coverage = calculate_rule_coverage(rules, basket_matrix)
            
            records.append({
                'min_support': supp,
                'min_confidence': conf,
                'apriori_runtime_sec': round(t_ap, 4),
                'fpgrowth_runtime_sec': round(t_fp, 4),
                'runtime_speedup_ratio': round(speedup, 2),
                'frequent_itemsets_count': n_itemsets,
                'rules_count': n_rules,
                'avg_rule_length': round(avg_rule_len, 2),
                'product_coverage_count': coverage['product_coverage_count'],
                'product_coverage_pct': round(coverage['product_coverage_pct'], 2),
                'transaction_coverage_pct': round(coverage['transaction_coverage_pct'], 2)
            })
            
    df_res = pd.DataFrame(records)
    df_res.to_csv(CSV_PATH, index=False)
    logger.info(f"Threshold experiments completed. Results saved to {CSV_PATH}")
    
    # Generate Charts
    _generate_threshold_plots(df_res)
    return df_res


def _generate_threshold_plots(df_res: pd.DataFrame) -> None:
    """Generates publication-quality charts for threshold analysis."""
    logger.info("Generating association threshold visualization plots...")
    
    # Chart 11: Support & Confidence vs Rule Count
    plt.figure(figsize=(9, 5.5))
    sns.lineplot(
        data=df_res,
        x='min_support',
        y='rules_count',
        hue='min_confidence',
        palette='magma',
        marker='o',
        linewidth=2.5
    )
    plt.yscale('log')
    plt.title('Association Rule Yield across Support & Confidence Thresholds (Log Scale)', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Minimum Support Threshold', fontsize=11)
    plt.ylabel('Number of Generated Rules (Log Scale)', fontsize=11)
    plt.legend(title='Min Confidence', loc='upper right', frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig11_threshold_vs_rules.png", dpi=300)
    plt.close()
    
    # Chart 12: Apriori vs FP-Growth Runtime Comparison
    df_runtime = df_res.drop_duplicates(subset=['min_support'])[['min_support', 'apriori_runtime_sec', 'fpgrowth_runtime_sec']]
    plt.figure(figsize=(8, 5))
    plt.plot(df_runtime['min_support'], df_runtime['apriori_runtime_sec'], marker='o', color='#d62728', linewidth=2.5, label='Apriori Algorithm')
    plt.plot(df_runtime['min_support'], df_runtime['fpgrowth_runtime_sec'], marker='s', color='#2ca02c', linewidth=2.5, label='FP-Growth Algorithm')
    plt.yscale('log')
    plt.title('Computational Runtime Comparison: Apriori vs FP-Growth', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Minimum Support Threshold', fontsize=11)
    plt.ylabel('Runtime in Seconds (Log Scale)', fontsize=11)
    plt.legend(loc='upper right', frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig12_apriori_vs_fpgrowth_runtime.png", dpi=300)
    plt.close()
    
    # Chart 13: Support vs Product & Transaction Coverage
    # Select min_confidence = 0.1 for coverage plot
    df_cov = df_res[df_res['min_confidence'] == 0.1]
    plt.figure(figsize=(8, 5))
    plt.plot(df_cov['min_support'], df_cov['product_coverage_pct'], marker='^', color='#1f77b4', linewidth=2.5, label='Product Catalog Coverage (%)')
    plt.plot(df_cov['min_support'], df_cov['transaction_coverage_pct'], marker='D', color='#ff7f0e', linewidth=2.5, label='Transaction Invoices Coverage (%)')
    plt.title('Rule Coverage vs Support Threshold (at Min Confidence = 0.10)', fontsize=13, fontweight='bold', pad=15)
    plt.xlabel('Minimum Support Threshold', fontsize=11)
    plt.ylabel('Coverage Percentage (%)', fontsize=11)
    plt.legend(loc='upper right', frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig13_support_vs_coverage.png", dpi=300)
    plt.close()
    
    logger.info("Association threshold visualization plots generated successfully.")
