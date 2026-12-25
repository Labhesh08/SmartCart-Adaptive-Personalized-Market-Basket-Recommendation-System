"""
Redundancy Penalty Calculator Module.

Calculates configurable redundancy penalties:
- Excludes items already in current basket.
- Penalizes excessive intra-category saturation (e.g. >=3 items of same category).
"""

from typing import Set, Dict, Optional
import pandas as pd


class RedundancyPenaltyCalculator:
    """
    Computes redundancy penalty scores to avoid repetitive or duplicate item recommendations.
    """

    def __init__(self, product_category_map: Optional[Dict[str, str]] = None):
        """
        Args:
            product_category_map (Dict[str, str], optional): Map of StockCode to inferred category.
        """
        self.product_category_map = product_category_map or {}

    def calculate_penalty(
        self,
        candidate_id: str,
        current_basket: Set[str],
        category_saturation_threshold: int = 3
    ) -> float:
        """
        Calculates penalty value in range [0.0, 1.0].
        
        Rules:
        - 1.0 (Exclude): Item is already in the current basket.
        - 0.3 (Saturated): Item category is already heavily present (>= category_saturation_threshold) in basket.
        - 0.0 (No penalty): Item introduces fresh or non-saturated merchandise.
        """
        str_cand = str(candidate_id).strip()
        str_basket = set(str(x).strip() for x in current_basket)

        # Rule 1: Already in basket
        if str_cand in str_basket:
            return 1.0

        # Rule 2: Category saturation check
        cand_cat = self.product_category_map.get(str_cand, "Unknown")
        if cand_cat != "Unknown" and str_basket:
            same_cat_count = sum(
                1 for b_item in str_basket
                if self.product_category_map.get(b_item, "Unknown") == cand_cat
            )
            if same_cat_count >= category_saturation_threshold:
                return 0.3

        return 0.0
