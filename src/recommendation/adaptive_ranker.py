"""
Adaptive Basket Completion Ranker Module.

Combines normalized multi-signal feature scores using configurable weights
summing to 1.0: CandidateScore = w1*Assoc + w2*Personal + w3*Recency + w4*Comp - w5*Redundancy.
"""

from typing import List, Dict, Any, Tuple
import numpy as np


class AdaptiveRanker:
    """
    Ranks recommendation candidates by dynamically combining multi-signal normalized features.
    """

    def __init__(
        self,
        w_assoc: float = 0.40,
        w_personal: float = 0.25,
        w_recency: float = 0.15,
        w_comp: float = 0.15,
        w_redundancy: float = 0.05
    ):
        """
        Initializes AdaptiveRanker with configurable weights.
        Automatically normalizes weights to sum to 1.0.
        """
        weights = np.array([w_assoc, w_personal, w_recency, w_comp, w_redundancy], dtype=float)
        w_sum = np.sum(weights)
        if w_sum > 0:
            weights = weights / w_sum

        self.w_assoc = float(weights[0])
        self.w_personal = float(weights[1])
        self.w_recency = float(weights[2])
        self.w_comp = float(weights[3])
        self.w_redundancy = float(weights[4])

    def get_weights_dict(self) -> Dict[str, float]:
        """Returns normalized weight configuration dictionary."""
        return {
            'w_assoc': round(self.w_assoc, 4),
            'w_personal': round(self.w_personal, 4),
            'w_recency': round(self.w_recency, 4),
            'w_comp': round(self.w_comp, 4),
            'w_redundancy': round(self.w_redundancy, 4)
        }

    def calculate_score(self, norm_features: Dict[str, float]) -> float:
        """
        Calculates final adaptive score for a candidate item.
        """
        score = (
            self.w_assoc * norm_features.get('association_score', 0.0) +
            self.w_personal * norm_features.get('personal_affinity', 0.0) +
            self.w_recency * norm_features.get('recency_score', 0.0) +
            self.w_comp * norm_features.get('complementarity_score', 0.0) -
            self.w_redundancy * norm_features.get('redundancy_penalty', 0.0)
        )
        return float(score)

    def rank_candidates(
        self,
        candidate_records: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Calculates adaptive score for each candidate product and sorts them descending.
        """
        for r in candidate_records:
            score = self.calculate_score(r['norm_features'])
            r['adaptive_score'] = score

        # Sort descending by adaptive_score
        candidate_records.sort(key=lambda x: x['adaptive_score'], reverse=True)
        return candidate_records
