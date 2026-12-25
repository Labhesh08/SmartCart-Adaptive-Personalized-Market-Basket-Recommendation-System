"""
Ablation Engine, Statistical Validation & Diversity Evaluation Module.

Provides:
- Definitions for Models A through I
- Intra-List Diversity (ILD) calculation (Category-Based & Category-Free)
- Novelty calculation (-log2 P(p))
- Paired Wilcoxon Signed-Rank Test & McNemar's Test
- Bootstrap 95% Confidence Intervals (1,000 resamples)
"""

from typing import List, Dict, Set, Any, Tuple, Optional
import pandas as pd
import numpy as np
from scipy import stats

from src.recommendation.personalized_mba import PersonalizedMBARecommender
from src.recommendation.context import ContextCalculator
from src.recommendation.evaluation import calculate_metrics, Evaluator


def calculate_intralist_diversity_category(
    recommendations: List[str],
    product_category_map: Dict[str, str]
) -> float:
    """
    Computes Category-Based Intra-List Diversity (ILD).
    ILD = fraction of item pairs in top-K recommendations that belong to different categories.
    Range [0.0, 1.0].
    """
    k = len(recommendations)
    if k < 2:
        return 0.0

    different_pairs = 0
    total_pairs = 0

    for i in range(k):
        cat_i = product_category_map.get(str(recommendations[i]), "Unknown")
        for j in range(i + 1, k):
            cat_j = product_category_map.get(str(recommendations[j]), "Unknown")
            total_pairs += 1
            if cat_i != cat_j or cat_i == "Unknown":
                different_pairs += 1

    return float(different_pairs / total_pairs) if total_pairs > 0 else 0.0


def calculate_novelty_score(
    recommendations: List[str],
    product_popularity_prob: Dict[str, float]
) -> float:
    """
    Computes Novelty Score (Self-Information / Inverse Popularity).
    Novelty(R) = mean( -log2( P(p) ) ) across recommended items.
    Higher score indicates less bias towards ultra-popular items.
    """
    if not recommendations:
        return 0.0

    scores = []
    min_prob = 1e-6
    for prod in recommendations:
        prob = product_popularity_prob.get(str(prod), min_prob)
        prob = max(prob, min_prob)
        info_content = -np.log2(prob)
        scores.append(info_content)

    return float(np.mean(scores)) if scores else 0.0


def run_wilcoxon_paired_test(
    scores_baseline: List[float],
    scores_candidate: List[float]
) -> Dict[str, Any]:
    """
    Executes Paired Wilcoxon Signed-Rank Test on per-basket metric differences.
    Calculates test statistic, p-value, effect size r, and statistical significance at alpha=0.05.
    """
    arr_b = np.array(scores_baseline, dtype=float)
    arr_c = np.array(scores_candidate, dtype=float)
    diff = arr_c - arr_b

    # Filter non-zero differences for Wilcoxon test
    non_zero_diff = diff[diff != 0]
    if len(non_zero_diff) < 10:
        return {
            'stat': 0.0,
            'p_value': 1.0,
            'effect_size_r': 0.0,
            'is_significant': False,
            'mean_diff': float(np.mean(diff)),
            'ci_lower': 0.0,
            'ci_upper': 0.0
        }

    stat, p_val = stats.wilcoxon(arr_b, arr_c, zero_method='wilcox')

    # Rank-Biserial Correlation effect size r = W / sum(ranks)
    n = len(non_zero_diff)
    effect_size_r = float(stat / (n * (n + 1) / 2.0)) if n > 0 else 0.0

    # 95% Confidence Interval of difference mean via standard error
    mean_diff = float(np.mean(diff))
    se_diff = float(stats.sem(diff))
    ci_lower = float(mean_diff - 1.96 * se_diff)
    ci_upper = float(mean_diff + 1.96 * se_diff)

    return {
        'stat': float(stat),
        'p_value': float(p_val),
        'effect_size_r': round(effect_size_r, 4),
        'is_significant': bool(p_val < 0.05),
        'mean_diff': round(mean_diff, 4),
        'ci_lower': round(ci_lower, 4),
        'ci_upper': round(ci_upper, 4)
    }


def run_mcnemar_test(
    hits_baseline: List[int],
    hits_candidate: List[int]
) -> Dict[str, Any]:
    """
    Executes McNemar's Test for paired binary hit rate outcomes.
    Contingency table:
    [ [b_hit & c_hit, b_hit & c_miss],
      [b_miss & c_hit, b_miss & c_miss] ]
    """
    b_arr = np.array(hits_baseline, dtype=int)
    c_arr = np.array(hits_candidate, dtype=int)

    n_01 = int(np.sum((b_arr == 0) & (c_arr == 1)))  # Baseline miss, Candidate hit
    n_10 = int(np.sum((b_arr == 1) & (c_arr == 0)))  # Baseline hit, Candidate miss

    if (n_01 + n_10) == 0:
        return {'stat': 0.0, 'p_value': 1.0, 'is_significant': False}

    # McNemar statistic with continuity correction
    stat = float((abs(n_01 - n_10) - 1)**2 / (n_01 + n_10))
    p_val = float(1.0 - stats.chi2.cdf(stat, df=1))

    return {
        'stat': round(stat, 4),
        'p_value': float(p_val),
        'is_significant': bool(p_val < 0.05),
        'n_01_gain': n_01,
        'n_10_loss': n_10
    }


def compute_bootstrap_confidence_intervals(
    per_case_metrics: List[Dict[str, float]],
    n_bootstrap: int = 1000,
    seed: int = 42
) -> Dict[str, Tuple[float, float]]:
    """
    Computes 95% Bootstrap Confidence Intervals (2.5th and 97.5th percentiles) for metrics.
    """
    np.random.seed(seed)
    df_m = pd.DataFrame(per_case_metrics)
    metric_cols = ['precision@5', 'recall@5', 'f1@5', 'hitrate@5']

    n = len(df_m)
    cis = {}

    for col in metric_cols:
        vals = df_m[col].values
        boot_means = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            sample_idx = np.random.randint(0, n, size=n)
            boot_means[b] = np.mean(vals[sample_idx])

        lower = float(np.percentile(boot_means, 2.5))
        upper = float(np.percentile(boot_means, 97.5))
        cis[col] = (round(lower, 4), round(upper, 4))

    return cis
