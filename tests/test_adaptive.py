"""
Unit tests for Phase 7 Adaptive Personalized Market Basket Recommendation Engine.
"""

import pytest
import pandas as pd
import numpy as np

from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.recency import RecencyCalculator
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.recommendation.feature_calculator import FeatureCalculator
from src.recommendation.adaptive_ranker import AdaptiveRanker
from src.recommendation.explanation import ExplanationGenerator
from src.recommendation.personalized_mba import PersonalizedMBARecommender
from src.recommendation.baseline_popularity import PopularityRecommender


@pytest.fixture
def dummy_train_data():
    return pd.DataFrame({
        'InvoiceNo': ['1', '1', '2', '2', '3', '3'],
        'StockCode': ['A', 'B', 'A', 'C', 'B', 'D'],
        'Description': ['Item A', 'Item B', 'Item A', 'Item C', 'Item B', 'Item D'],
        'Quantity': [2, 1, 3, 1, 1, 4],
        'UnitPrice': [10.0, 5.0, 10.0, 15.0, 5.0, 20.0],
        'CustomerID': [101, 101, 101, 102, 102, 102],
        'InvoiceDate': pd.to_datetime([
            '2011-01-01 10:00', '2011-01-01 10:00',
            '2011-02-01 11:00', '2011-02-01 11:00',
            '2011-03-01 12:00', '2011-03-01 12:00'
        ])
    })


@pytest.fixture
def dummy_rules():
    return pd.DataFrame({
        'antecedent_set': [{'A'}, {'B'}],
        'consequent_set': [{'B'}, {'C'}],
        'antecedent_str': ['A', 'B'],
        'consequent_str': ['B', 'C'],
        'support': [0.1, 0.1],
        'confidence': [0.8, 0.7],
        'lift': [2.0, 1.5]
    })


def test_personal_affinity_calculation(dummy_train_data):
    aff_calc = PersonalAffinityCalculator(dummy_train_data)
    # Customer 101 bought Item A in 2 of 2 baskets -> 1.0
    assert aff_calc.get_affinity(101, 'A') == 1.0
    # Customer 101 bought Item B in 1 of 2 baskets -> 0.5
    assert aff_calc.get_affinity(101, 'B') == 0.5
    # Customer 101 never bought Item C -> 0.0
    assert aff_calc.get_affinity(101, 'C') == 0.0
    # Unknown customer -> 0.0
    assert aff_calc.get_affinity(999, 'A') == 0.0


def test_recency_calculation(dummy_train_data):
    rec_calc = RecencyCalculator(dummy_train_data, lambda_decay=0.01)
    # Customer 101 bought Item A on 2011-02-01, max date is 2011-03-01 -> days_since = 28
    score_a = rec_calc.get_recency_score(101, 'A')
    assert 0.0 < score_a <= 1.0
    # Unpurchased item -> 0.0
    assert rec_calc.get_recency_score(101, 'C') == 0.0


def test_complementarity_category_based():
    cat_map = {'A': 'Kitchen', 'B': 'Kitchen', 'C': 'Decor'}
    comp_calc = ComplementarityCalculator(product_category_map=cat_map)
    # Candidate C introduces 'Decor' to basket {'A'} -> 1.0
    score_c = comp_calc.get_category_complementarity('C', {'A'})
    assert score_c == 1.0
    # Candidate B is same category 'Kitchen' as basket item A -> 0.3
    score_b = comp_calc.get_category_complementarity('B', {'A'})
    assert score_b == 0.3


def test_redundancy_penalty():
    cat_map = {'A': 'Kitchen', 'B': 'Kitchen', 'C': 'Kitchen', 'D': 'Decor'}
    red_calc = RedundancyPenaltyCalculator(product_category_map=cat_map)
    # Item A is in basket -> 1.0 (Exclude)
    assert red_calc.calculate_penalty('A', {'A'}) == 1.0
    # Item D is not in basket, not saturated -> 0.0
    assert red_calc.calculate_penalty('D', {'A'}) == 0.0
    # Saturation test (>=2 of same category)
    assert red_calc.calculate_penalty('C', {'A', 'B'}, category_saturation_threshold=2) == 0.3


def test_adaptive_ranker_weight_constraints():
    ranker = AdaptiveRanker(w_assoc=2.0, w_personal=1.0, w_recency=1.0, w_comp=0.0, w_redundancy=0.0)
    w = ranker.get_weights_dict()
    assert abs(sum(w.values()) - 1.0) < 1e-5


def test_explanation_groundedness():
    # Only association & personal affinity active
    norm_feats = {'association_score': 0.8, 'personal_affinity': 0.9, 'recency_score': 0.0, 'complementarity_score': 0.0}
    weights = {'w_assoc': 0.5, 'w_personal': 0.5, 'w_recency': 0.0, 'w_comp': 0.0}
    expl = ExplanationGenerator.generate_explanation('A', norm_feats, weights, rule_antecedent='B')
    assert "matches historical basket purchase patterns" in expl or "association rule" in expl
    assert "aligns with your personal purchase history" in expl
    assert "purchased by you recently" not in expl  # Groundedness rule: Recency wasn't active


def test_cold_start_hierarchy(dummy_train_data, dummy_rules):
    pop_rec = PopularityRecommender(dummy_train_data)
    aff_calc = PersonalAffinityCalculator(dummy_train_data)
    rec_calc = RecencyCalculator(dummy_train_data)
    comp_calc = ComplementarityCalculator(train_df=dummy_train_data)
    red_calc = RedundancyPenaltyCalculator()

    recommender = PersonalizedMBARecommender(
        rules_df=dummy_rules,
        popularity_recommender=pop_rec,
        affinity_calculator=aff_calc,
        recency_calculator=rec_calc,
        complementarity_calculator=comp_calc,
        redundancy_calculator=red_calc
    )

    # Case E: Empty basket
    res_e = recommender.recommend(set(), customer_id=101)
    assert res_e['cold_start_case'] == 'CASE_E_EMPTY_BASKET'

    # Case D: Basket has item with no rules (e.g., 'Z')
    res_d = recommender.recommend({'Z'}, customer_id=101)
    assert res_d['cold_start_case'] == 'CASE_D_NO_MATCHING_RULES'

    # Case B: CustomerID missing, but basket 'A' matches rule A -> B
    res_b = recommender.recommend({'A'}, customer_id=None)
    assert res_b['cold_start_case'] == 'CASE_B_MISSING_CUSTOMER_ID'

    # Case C: Known Customer 999 with no history, basket 'A' matches rule A -> B
    res_c = recommender.recommend({'A'}, customer_id=999)
    assert res_c['cold_start_case'] == 'CASE_C_NO_CUSTOMER_HISTORY'

    # Case A: Known Customer 101 with history, basket 'A' matches rule A -> B
    res_a = recommender.recommend({'A'}, customer_id=101)
    assert res_a['cold_start_case'] == 'CASE_A_KNOWN_CUSTOMER_WITH_HISTORY'
