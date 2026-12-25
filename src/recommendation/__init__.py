"""
Phase 6 Recommendation Package.
Implements conventional Market Basket Analysis baselines (Popularity, MBA Confidence, MBA Lift, MBA Combined).
"""

from src.recommendation.candidate_generation import CandidateGenerator, find_matching_rules
from src.recommendation.baseline_popularity import PopularityRecommender, get_popular_products
from src.recommendation.baseline_mba import MBARecommender, generate_mba_recommendations
from src.recommendation.recommendation_utils import Recommendation, normalize_scores, filter_candidates
from src.recommendation.evaluation import Evaluator, calculate_metrics, split_data_chronologically

__all__ = [
    "CandidateGenerator",
    "find_matching_rules",
    "PopularityRecommender",
    "get_popular_products",
    "MBARecommender",
    "generate_mba_recommendations",
    "Recommendation",
    "normalize_scores",
    "filter_candidates",
    "Evaluator",
    "calculate_metrics",
    "split_data_chronologically",
]
