"""
Feature Calculator and Multi-Signal Normalizer Module.

Extracts and normalizes the 5 core recommendation signals:
1. Association Strength
2. Personal Affinity
3. Recency Decay
4. Complementarity
5. Redundancy Penalty
"""

from typing import List, Dict, Any, Set, Optional
import pandas as pd
import numpy as np

from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.recency import RecencyCalculator
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.recommendation.recommendation_utils import normalize_scores


class FeatureCalculator:
    """
    Computes and normalizes multi-signal feature vectors for candidate recommendation items.
    """

    def __init__(
        self,
        affinity_calc: PersonalAffinityCalculator,
        recency_calc: RecencyCalculator,
        comp_calc: ComplementarityCalculator,
        redundancy_calc: RedundancyPenaltyCalculator
    ):
        self.affinity_calc = affinity_calc
        self.recency_calc = recency_calc
        self.comp_calc = comp_calc
        self.redundancy_calc = redundancy_calc

    def calculate_candidate_features(
        self,
        candidate_id: str,
        current_basket: Set[str],
        customer_id: Optional[int] = None,
        raw_association_score: float = 0.0,
        complementarity_approach: str = "category_based",
        lambda_override: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Extracts raw feature values for a single candidate product.
        """
        cand_str = str(candidate_id).strip()

        affinity = self.affinity_calc.get_affinity(customer_id, cand_str)
        recency = self.recency_calc.get_recency_score(customer_id, cand_str, lambda_override=lambda_override)
        comp = self.comp_calc.get_complementarity(cand_str, current_basket, approach=complementarity_approach)
        redundancy = self.redundancy_calc.calculate_penalty(cand_str, current_basket)

        return {
            'association_score': float(raw_association_score),
            'personal_affinity': float(affinity),
            'recency_score': float(recency),
            'complementarity_score': float(comp),
            'redundancy_penalty': float(redundancy)
        }

    def normalize_feature_matrix(
        self,
        candidate_records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Min-Max normalizes feature signals across the set of candidate products for a given basket.
        Ensures feature scales are comparable in [0.0, 1.0].
        """
        if not candidate_records:
            return []

        keys_to_norm = ['association_score', 'personal_affinity', 'recency_score', 'complementarity_score']
        
        # Extract raw arrays
        for k in keys_to_norm:
            raw_vals = np.array([r['features'][k] for r in candidate_records], dtype=float)
            norm_vals = normalize_scores(raw_vals)
            for idx, r in enumerate(candidate_records):
                r['norm_features'][k] = float(norm_vals[idx])

        # Redundancy penalty remains binary/raw [0.0, 0.3, 1.0]
        for r in candidate_records:
            r['norm_features']['redundancy_penalty'] = float(r['features']['redundancy_penalty'])

        return candidate_records
