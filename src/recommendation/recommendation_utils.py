"""
Recommendation Utilities Module.

Provides data structures, score normalization, candidate deduplication,
and filtering helper functions for Market Basket recommendation baselines.
"""

from dataclasses import dataclass
from typing import List, Set, Dict, Any, Optional
import pandas as pd
import numpy as np


@dataclass
class Recommendation:
    """Dataclass representing a single recommended item."""
    product_id: str
    score: float
    explanation: str
    rule_antecedent: Optional[str] = None
    rule_consequent: Optional[str] = None
    metric_name: str = "score"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product_id": self.product_id,
            "score": round(float(self.score), 4),
            "explanation": self.explanation,
            "rule_antecedent": self.rule_antecedent,
            "rule_consequent": self.rule_consequent,
            "metric_name": self.metric_name,
        }


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Min-Max normalizes an array of scores to the range [0.0, 1.0].
    If all scores are identical, returns an array of 1.0.
    """
    if len(scores) == 0:
        return np.array([], dtype=float)
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val - min_val < 1e-8:
        return np.ones_like(scores, dtype=float)
    return (scores - min_val) / (max_val - min_val)


def filter_candidates(
    candidates: List[Dict[str, Any]],
    excluded_items: Set[str]
) -> List[Dict[str, Any]]:
    """
    Filters candidate dictionaries to exclude items already present in the user's basket
    or invalid product codes.
    
    Args:
        candidates (List[Dict[str, Any]]): List of candidate recommendation dicts.
        excluded_items (Set[str]): Products to exclude (e.g., current basket items).
        
    Returns:
        List[Dict[str, Any]]: Cleaned and filtered candidate list.
    """
    filtered = []
    seen = set()
    
    for cand in candidates:
        prod = str(cand['product_id']).strip()
        if not prod or prod == 'nan' or prod in excluded_items or prod in seen:
            continue
        seen.add(prod)
        filtered.append(cand)
        
    return filtered
