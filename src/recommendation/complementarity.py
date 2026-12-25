"""
Product Complementarity Calculation Module.

Implements two complementarity signals:
- Approach A (Category-Based): Rewards candidates introducing a new, unrepresented merchandise category.
- Approach B (Category-Free): Evaluates historical multi-item basket co-occurrence Jaccard complementarity.
"""

from typing import Set, Dict, List, Optional
import pandas as pd
import numpy as np


class ComplementarityCalculator:
    """
    Computes product complementarity scores to encourage basket diversity and cross-category discovery.
    """

    def __init__(
        self,
        product_category_map: Optional[Dict[str, str]] = None,
        train_df: Optional[pd.DataFrame] = None
    ):
        """
        Args:
            product_category_map (Dict[str, str], optional): StockCode -> Inferred Category map.
            train_df (pd.DataFrame, optional): Training transactions DataFrame.
        """
        self.product_category_map = product_category_map or {}
        self.co_occurrence_counts: Dict[str, Set[str]] = {}
        if train_df is not None:
            self.fit(train_df)

    def fit(self, train_df: pd.DataFrame) -> "ComplementarityCalculator":
        """
        Extracts product categories and builds historical item invoice sets for Category-Free Jaccard calculation.
        """
        if 'Description' in train_df.columns and not self.product_category_map:
            # Fallback keyword category inference
            from src.preprocessing.category_infer import infer_category
            self.product_category_map = {
                str(code): infer_category(desc)[0]
                for code, desc in train_df.set_index('StockCode')['Description'].to_dict().items()
            }

        # Build map of product -> set of invoice IDs
        inv_map = train_df.groupby('StockCode')['InvoiceNo'].apply(set).to_dict()
        self.co_occurrence_counts = {str(k): set(v) for k, v in inv_map.items()}
        return self

    def get_category_complementarity(
        self,
        candidate_id: str,
        current_basket: Set[str]
    ) -> float:
        """
        Approach A: Category-Based Complementarity.
        Rewards candidate product if it introduces a useful category not yet present in the current basket.
        
        Returns:
            1.0: New useful category introduced.
            0.3: Category already present in current basket.
            0.5: Candidate category is 'Unknown'.
        """
        cand_cat = self.product_category_map.get(str(candidate_id), "Unknown")
        if cand_cat == "Unknown" or not cand_cat:
            return 0.5

        basket_categories = set(
            self.product_category_map.get(str(b_item), "Unknown")
            for b_item in current_basket
        )

        if cand_cat not in basket_categories:
            return 1.0  # High complementarity: introduces novel category
        else:
            return 0.3  # Low complementarity: category already represented

    def get_category_free_complementarity(
        self,
        candidate_id: str,
        current_basket: Set[str]
    ) -> float:
        """
        Approach B: Category-Free Jaccard Co-occurrence Complementarity.
        Measures historical co-occurrence cross-correlation between candidate and basket items.
        Distinct from association rule strength because it averages item-pair Jaccard index across all basket items.
        """
        if not current_basket or candidate_id not in self.co_occurrence_counts:
            return 0.0

        cand_invoices = self.co_occurrence_counts[candidate_id]
        if not cand_invoices:
            return 0.0

        jaccard_scores = []
        for item in current_basket:
            item_invoices = self.co_occurrence_counts.get(str(item), set())
            if not item_invoices:
                continue
            intersection = len(cand_invoices.intersection(item_invoices))
            union = len(cand_invoices.union(item_invoices))
            j_score = intersection / union if union > 0 else 0.0
            jaccard_scores.append(j_score)

        return float(np.mean(jaccard_scores)) if jaccard_scores else 0.0

    def get_complementarity(
        self,
        candidate_id: str,
        current_basket: Set[str],
        approach: str = "category_based"
    ) -> float:
        """
        Wrapper method returning selected complementarity score.
        """
        if approach == "category_based":
            return self.get_category_complementarity(candidate_id, current_basket)
        elif approach == "category_free":
            return self.get_category_free_complementarity(candidate_id, current_basket)
        else:
            raise ValueError(f"Unknown approach '{approach}'. Use 'category_based' or 'category_free'.")
