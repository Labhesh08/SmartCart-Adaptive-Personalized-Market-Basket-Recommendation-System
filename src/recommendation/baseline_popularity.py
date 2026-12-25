"""
Global Popularity Recommendation Baseline Module.

Ranks products according to historical transaction frequency.
Calculates popularity strictly from training period data to avoid data leakage.
"""

from typing import List, Set, Tuple, Optional, Dict, Any
import pandas as pd
from src.recommendation.recommendation_utils import Recommendation


class PopularityRecommender:
    """
    Global Popularity Baseline Recommender.
    Ranks items by global purchase frequency in the training dataset.
    """

    def __init__(self, train_df: Optional[pd.DataFrame] = None):
        """
        Initializes the PopularityRecommender.
        
        Args:
            train_df (pd.DataFrame, optional): Training transactions DataFrame.
        """
        self.popular_items: List[Tuple[str, int, float]] = []
        self.product_desc_map: Dict[str, str] = {}
        if train_df is not None:
            self.fit(train_df)

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        """
        Calculates item frequencies strictly from training transactions.
        
        Args:
            train_df (pd.DataFrame): Cleaned training transactions.
        """
        if 'Description' in train_df.columns:
            self.product_desc_map = train_df.set_index('StockCode')['Description'].to_dict()
            
        # Count distinct invoices per product in train set
        counts = train_df.groupby('StockCode')['InvoiceNo'].nunique().sort_values(ascending=False)
        total_invoices = float(train_df['InvoiceNo'].nunique()) if not train_df.empty else 1.0
        
        self.popular_items = [
            (str(code), int(cnt), float(cnt / total_invoices))
            for code, cnt in counts.items()
        ]
        return self

    def recommend(
        self,
        current_basket: Set[str],
        top_k: int = 10
    ) -> List[Recommendation]:
        """
        Generates top-K popularity recommendations excluding items in current_basket.
        
        Args:
            current_basket (Set[str]): Products currently in user's basket.
            top_k (int): Number of recommendations to generate.
            
        Returns:
            List[Recommendation]: Top-K popularity recommendations.
        """
        recs = []
        for code, count, pop_score in self.popular_items:
            if code in current_basket:
                continue
            desc = self.product_desc_map.get(code, code)
            explanation = f"Recommended based on overall historical popularity (purchased in {count} training transactions)."
            recs.append(Recommendation(
                product_id=code,
                score=pop_score,
                explanation=explanation,
                metric_name="popularity_score"
            ))
            if len(recs) >= top_k:
                break
        return recs


def get_popular_products(
    train_df: pd.DataFrame,
    top_k: int = 10,
    excluded_products: Optional[Set[str]] = None
) -> List[Tuple[str, float, str]]:
    """
    Functional helper to retrieve popular products strictly from training data.
    
    Args:
        train_df (pd.DataFrame): Training transactions DataFrame.
        top_k (int): Number of popular items to return.
        excluded_products (Set[str], optional): Set of StockCodes to exclude.
        
    Returns:
        List[Tuple[str, float, str]]: List of (StockCode, score, explanation) tuples.
    """
    excluded = excluded_products if excluded_products is not None else set()
    recommender = PopularityRecommender(train_df)
    recs = recommender.recommend(excluded, top_k=top_k)
    return [(r.product_id, r.score, r.explanation) for r in recs]
