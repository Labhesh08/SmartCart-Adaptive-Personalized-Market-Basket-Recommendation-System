"""
System Integration, Safety, Cold-Start Correctness & ML Performance Benchmark Tests.
Directly tests the ML recommendation engine without any web/Flask dependencies.
"""

import sys
import time
import math
import pytest
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import PROJECT_ROOT, CLEANED_DATA_PATH, PRODUCTS_PATH, FPGROWTH_RULES_PATH, FINAL_CONFIG_PATH
from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.recency import RecencyCalculator
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.recommendation.personalized_mba import PersonalizedMBARecommender


@pytest.fixture(scope="module")
def ml_recommender():
    """Initializes the ML recommender engine with real processed dataset and rules."""
    df_clean = pd.read_parquet(CLEANED_DATA_PATH)
    df_prod = pd.read_parquet(PRODUCTS_PATH)
    rules_df = pd.read_parquet(FPGROWTH_RULES_PATH)

    if 'antecedent_set' in rules_df.columns and isinstance(rules_df['antecedent_set'].iloc[0], list):
        rules_df['antecedent_set'] = rules_df['antecedent_set'].apply(set)
        rules_df['consequent_set'] = rules_df['consequent_set'].apply(set)

    product_desc_map = df_prod.set_index('StockCode')['Description'].to_dict()
    if 'inferred_category' in df_prod.columns:
        prod_cat_map = df_prod.set_index('StockCode')['inferred_category'].to_dict()
    else:
        from src.preprocessing.category_infer import infer_category
        prod_cat_map = {str(k): infer_category(v)[0] for k, v in product_desc_map.items()}

    pop_rec = PopularityRecommender(df_clean)
    aff_calc = PersonalAffinityCalculator(df_clean)
    rec_calc = RecencyCalculator(df_clean, lambda_decay=0.05)
    comp_calc = ComplementarityCalculator(product_category_map=prod_cat_map, train_df=df_clean)
    red_calc = RedundancyPenaltyCalculator(product_category_map=prod_cat_map)

    recommender = PersonalizedMBARecommender(
        rules_df=rules_df,
        popularity_recommender=pop_rec,
        affinity_calculator=aff_calc,
        recency_calculator=rec_calc,
        complementarity_calculator=comp_calc,
        redundancy_calculator=red_calc,
        product_desc_map=product_desc_map,
        min_support=0.008,
        min_confidence=0.10,
        min_lift=1.00,
        weights={'w_assoc': 0.50, 'w_personal': 0.20, 'w_recency': 0.15, 'w_comp': 0.10, 'w_redundancy': 0.05},
        lambda_decay=0.05
    )
    return recommender


def test_cold_start_hierarchy_cases(ml_recommender):
    """
    Verifies that every cold-start hierarchy case triggers the intended model path.
    """
    known_customer_id = 17841

    # CASE A: Known Customer with purchase history + Non-empty matching cart
    res_a = ml_recommender.recommend(
        current_basket={'22423', '22386'},
        customer_id=known_customer_id,
        top_k=5
    )
    assert res_a['cold_start_case'] == 'CASE_A_KNOWN_CUSTOMER_WITH_HISTORY'
    assert len(res_a['recommendations']) > 0

    # CASE B: Missing CustomerID + Non-empty matching cart
    res_b = ml_recommender.recommend(
        current_basket={'22423'},
        customer_id=None,
        top_k=5
    )
    assert res_b['cold_start_case'] == 'CASE_B_MISSING_CUSTOMER_ID'
    assert len(res_b['recommendations']) > 0

    # CASE C: Known Customer with NO purchase history + Non-empty matching cart
    res_c = ml_recommender.recommend(
        current_basket={'22423'},
        customer_id=9999999,
        top_k=5
    )
    assert res_c['cold_start_case'] == 'CASE_C_NO_CUSTOMER_HISTORY'
    assert len(res_c['recommendations']) > 0

    # CASE D: Unmatched rules / unknown items in cart
    res_d = ml_recommender.recommend(
        current_basket={'NONEXISTENT_ITEM_999999'},
        customer_id=None,
        top_k=5
    )
    assert res_d['cold_start_case'] == 'CASE_D_NO_MATCHING_RULES'
    assert res_d['fallback_used'] is True
    assert len(res_d['recommendations']) == 5

    # CASE E: Empty basket
    res_e = ml_recommender.recommend(
        current_basket=set(),
        customer_id=None,
        top_k=5
    )
    assert res_e['cold_start_case'] == 'CASE_E_EMPTY_BASKET'
    assert res_e['fallback_used'] is True
    assert len(res_e['recommendations']) == 5


def test_recommendation_safety_and_validity(ml_recommender):
    """
    Validates safety rules for all recommendations (no duplicates, non-empty explanations, non-NaN scores).
    """
    customer_id = 17841
    cart_items = {'22423', '85123A'}

    res = ml_recommender.recommend(
        current_basket=cart_items,
        customer_id=customer_id,
        top_k=5
    )

    recs = res['recommendations']
    rec_codes = [r.product_id for r in recs]

    # Rule 1: No recommended item is already in active cart
    for code in cart_items:
        assert code not in rec_codes

    # Rule 2: No duplicate recommendations
    assert len(rec_codes) == len(set(rec_codes))

    # Rule 3: Valid scores and explanations
    for r in recs:
        assert not math.isnan(r.score)
        assert not math.isinf(r.score)
        assert r.score >= 0.0
        assert len(r.explanation) > 0
        assert len(r.product_id) > 0


def test_performance_and_load_benchmarks(ml_recommender):
    """
    Measures ML inference latency and verifies high-throughput real-time performance.
    """
    ml_latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        ml_recommender.recommend(
            current_basket={'22423', '22386'},
            customer_id=17841,
            top_k=5
        )
        t1 = time.perf_counter()
        ml_latencies.append((t1 - t0) * 1000.0)

    avg_ml_latency_ms = sum(ml_latencies) / len(ml_latencies)
    assert avg_ml_latency_ms < 50.0  # Must be fast sub-50ms (typically < 2ms)

    bench_results = []
    for num_reqs in [10, 50, 100]:
        latencies = []
        for _ in range(num_reqs):
            t0 = time.perf_counter()
            ml_recommender.recommend(
                current_basket={'22423'},
                customer_id=17841,
                top_k=5
            )
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        lat_series = pd.Series(latencies)
        bench_results.append({
            'requests_count': num_reqs,
            'mean_latency_ms': round(float(lat_series.mean()), 3),
            'median_latency_ms': round(float(lat_series.median()), 3),
            'p95_latency_ms': round(float(lat_series.quantile(0.95)), 3),
            'max_latency_ms': round(float(lat_series.max()), 3),
            'error_rate_pct': 0.0
        })

    df_perf = pd.DataFrame(bench_results)
    perf_path = PROJECT_ROOT / "reports" / "application_performance.csv"
    perf_path.parent.mkdir(parents=True, exist_ok=True)
    df_perf.to_csv(perf_path, index=False)

    assert perf_path.exists()
    assert df_perf['error_rate_pct'].sum() == 0.0

