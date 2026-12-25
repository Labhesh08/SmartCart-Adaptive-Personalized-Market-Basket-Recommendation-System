"""
Unit tests for Phase 8 Ablation Engine, Statistical Validation & Diversity Evaluation.
"""

import pytest
import numpy as np

from src.recommendation.ablation_engine import (
    calculate_intralist_diversity_category,
    calculate_novelty_score,
    run_wilcoxon_paired_test,
    run_mcnemar_test,
    compute_bootstrap_confidence_intervals
)


def test_intralist_diversity_category():
    cat_map = {'A': 'Kitchen', 'B': 'Kitchen', 'C': 'Decor', 'D': 'Bags'}
    # All same category -> ILD = 0.0
    assert calculate_intralist_diversity_category(['A', 'B'], cat_map) == 0.0
    # All different categories -> ILD = 1.0
    assert calculate_intralist_diversity_category(['A', 'C', 'D'], cat_map) == 1.0


def test_novelty_score_calculation():
    pop_prob = {'A': 0.5, 'B': 0.01, 'C': 0.001}
    nov_a = calculate_novelty_score(['A'], pop_prob)
    nov_c = calculate_novelty_score(['C'], pop_prob)
    # Rare item C should have higher novelty (self-information) than popular item A
    assert nov_c > nov_a


def test_wilcoxon_paired_test():
    np.random.seed(42)
    b_scores = list(np.random.uniform(0.01, 0.05, size=50))
    # Candidate clearly superior
    c_scores = list(np.array(b_scores) + np.random.uniform(0.01, 0.03, size=50))

    res = run_wilcoxon_paired_test(b_scores, c_scores)
    assert res['is_significant'] is True
    assert res['p_value'] < 0.05
    assert res['mean_diff'] > 0.0


def test_mcnemar_test():
    b_hits = [1, 0, 0, 1, 0, 0, 0, 0, 0, 0] * 5  # 10 hits
    c_hits = [1, 1, 1, 1, 1, 0, 1, 1, 0, 0] * 5  # 35 hits

    res = run_mcnemar_test(b_hits, c_hits)
    assert res['is_significant'] is True
    assert res['n_01_gain'] > res['n_10_loss']


def test_bootstrap_confidence_intervals():
    per_case = [
        {'precision@5': 0.02, 'recall@5': 0.10, 'f1@5': 0.0333, 'hitrate@5': 0.10},
        {'precision@5': 0.04, 'recall@5': 0.20, 'f1@5': 0.0667, 'hitrate@5': 0.20},
        {'precision@5': 0.06, 'recall@5': 0.30, 'f1@5': 0.1000, 'hitrate@5': 0.30},
    ] * 20

    cis = compute_bootstrap_confidence_intervals(per_case, n_bootstrap=100, seed=42)
    assert 'f1@5' in cis
    low, high = cis['f1@5']
    assert 0.0 < low <= high < 0.2
