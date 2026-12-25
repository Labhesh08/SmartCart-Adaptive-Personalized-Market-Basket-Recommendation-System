"""
Unit tests for Phase 6 Recommendation Module (Candidate Generation, Popularity, MBA Baselines, Metrics).
"""

import pytest
import pandas as pd
import numpy as np

from src.recommendation.candidate_generation import CandidateGenerator, find_matching_rules
from src.recommendation.baseline_popularity import PopularityRecommender, get_popular_products
from src.recommendation.baseline_mba import MBARecommender, generate_mba_recommendations
from src.recommendation.recommendation_utils import Recommendation, normalize_scores, filter_candidates
from src.recommendation.evaluation import calculate_metrics


def create_sample_rules_df() -> pd.DataFrame:
    """Helper to construct mock association rules."""
    rules_data = [
        {
            'antecedent_str': 'A',
            'consequent_str': 'B',
            'support': 0.05,
            'confidence': 0.80,
            'lift': 5.0,
            'antecedent_len': 1,
            'consequent_len': 1,
            'rule_length': 2
        },
        {
            'antecedent_str': 'A, B',
            'consequent_str': 'C',
            'support': 0.03,
            'confidence': 0.60,
            'lift': 3.0,
            'antecedent_len': 2,
            'consequent_len': 1,
            'rule_length': 3
        },
        {
            'antecedent_str': 'D',
            'consequent_str': 'E',
            'support': 0.02,
            'confidence': 0.40,
            'lift': 2.0,
            'antecedent_len': 1,
            'consequent_len': 1,
            'rule_length': 2
        }
    ]
    return pd.DataFrame(rules_data)


def create_sample_train_df() -> pd.DataFrame:
    """Helper to construct mock training transactions."""
    data = {
        'InvoiceNo': ['101', '101', '102', '102', '103', '104'],
        'StockCode': ['A', 'B', 'A', 'C', 'B', 'D'],
        'Description': ['Prod A', 'Prod B', 'Prod A', 'Prod C', 'Prod B', 'Prod D'],
        'InvoiceDate': pd.date_range('2011-01-01', periods=6, freq='D')
    }
    return pd.DataFrame(data)


# 1. Empty Basket
def test_empty_basket():
    rules_df = create_sample_rules_df()
    train_df = create_sample_train_df()
    pop_rec = PopularityRecommender(train_df)
    mba_rec = MBARecommender(rules_df, popularity_recommender=pop_rec)
    
    res = mba_rec.recommend(current_basket=set(), top_k=3)
    assert res['rule_matched'] == False
    assert res['fallback_used'] == True
    assert len(res['recommendations']) > 0


# 2. Single-item Basket
def test_single_item_basket():
    rules_df = create_sample_rules_df()
    generator = CandidateGenerator(rules_df)
    matches = generator.find_matching_rules({'A'}, match_type="subset", min_support=0.01, min_confidence=0.10, min_lift=1.0)
    assert len(matches) == 1
    assert matches.iloc[0]['consequent_str'] == 'B'


# 3. Multiple-item Basket
def test_multiple_item_basket():
    rules_df = create_sample_rules_df()
    generator = CandidateGenerator(rules_df)
    matches = generator.find_matching_rules({'A', 'B'}, match_type="subset", min_support=0.01, min_confidence=0.10, min_lift=1.0)
    # Should match 'A -> B' (consequent B in cart excluded) and 'A, B -> C'
    assert len(matches) >= 1


# 4. Exact Rule Matching
def test_exact_rule_matching():
    rules_df = create_sample_rules_df()
    generator = CandidateGenerator(rules_df)
    matches_exact = generator.find_matching_rules({'A', 'B'}, match_type="exact", min_support=0.01, min_confidence=0.10, min_lift=1.0)
    assert len(matches_exact) == 1
    assert matches_exact.iloc[0]['antecedent_str'] == 'A, B'


# 5. Subset Rule Matching
def test_subset_rule_matching():
    rules_df = create_sample_rules_df()
    generator = CandidateGenerator(rules_df)
    matches_subset = generator.find_matching_rules({'A', 'B', 'Z'}, match_type="subset", min_support=0.01, min_confidence=0.10, min_lift=1.0)
    assert len(matches_subset) >= 1


# 6. Products Already in Cart are Removed
def test_cart_products_removed():
    rules_df = create_sample_rules_df()
    train_df = create_sample_train_df()
    pop_rec = PopularityRecommender(train_df)
    mba_rec = MBARecommender(rules_df, popularity_recommender=pop_rec)
    
    res = mba_rec.recommend(current_basket={'A'}, top_k=5)
    rec_ids = [r.product_id for r in res['recommendations']]
    assert 'A' not in rec_ids


# 7. Duplicate Candidates are Removed
def test_duplicate_candidates_removed():
    candidates = [
        {'product_id': 'B', 'score': 0.8},
        {'product_id': 'B', 'score': 0.6},
        {'product_id': 'C', 'score': 0.5}
    ]
    filtered = filter_candidates(candidates, excluded_items={'A'})
    assert len(filtered) == 2
    assert filtered[0]['product_id'] == 'B'
    assert filtered[1]['product_id'] == 'C'


# 8. Confidence Ranking
def test_confidence_ranking():
    rules_df = create_sample_rules_df()
    mba_rec = MBARecommender(rules_df)
    res = mba_rec.recommend({'A'}, ranking_strategy="confidence", top_k=2)
    assert len(res['recommendations']) >= 1
    assert res['recommendations'][0].metric_name == "confidence"


# 9. Lift Ranking
def test_lift_ranking():
    rules_df = create_sample_rules_df()
    mba_rec = MBARecommender(rules_df)
    res = mba_rec.recommend({'A'}, ranking_strategy="lift", top_k=2)
    assert len(res['recommendations']) >= 1
    assert res['recommendations'][0].metric_name == "lift"


# 10. Combined Ranking
def test_combined_ranking():
    rules_df = create_sample_rules_df()
    mba_rec = MBARecommender(rules_df)
    res = mba_rec.recommend({'A'}, ranking_strategy="combined", top_k=2)
    assert len(res['recommendations']) >= 1
    assert res['recommendations'][0].metric_name == "combined"


# 11. Popularity Fallback
def test_popularity_fallback():
    rules_df = create_sample_rules_df()
    train_df = create_sample_train_df()
    pop_rec = PopularityRecommender(train_df)
    mba_rec = MBARecommender(rules_df, popularity_recommender=pop_rec)
    
    # Basket with item 'Z' has no matching rules in rules_df
    res = mba_rec.recommend({'Z'}, top_k=3)
    assert res['rule_matched'] == False
    assert res['fallback_used'] == True
    assert len(res['recommendations']) > 0


# 12. No Matching Rules
def test_no_matching_rules():
    rules_df = create_sample_rules_df()
    mba_rec = MBARecommender(rules_df, popularity_recommender=None)
    res = mba_rec.recommend({'X_UNKNOWN'}, top_k=3)
    assert res['rule_matched'] == False
    assert len(res['recommendations']) == 0


# 13-16. Evaluation Metrics (Precision, Recall, F1, HitRate)
def test_evaluation_metrics():
    recs = ['B', 'C', 'D', 'E', 'F']
    gt = {'B', 'C'}
    m = calculate_metrics(recs, gt, k_list=[3, 5, 10])
    
    # Precision@3 = 2/3, Recall@3 = 2/2 = 1.0, F1@3 = 2*(2/3 * 1)/(2/3 + 1) = 0.8
    assert abs(m['precision@3'] - (2/3)) < 1e-4
    assert abs(m['recall@3'] - 1.0) < 1e-4
    assert abs(m['f1@3'] - 0.8) < 1e-4
    assert m['hitrate@3'] == 1.0
