"""
Personalized and Adaptive Market Basket Recommender Engine.

Integrates Model A (Popularity), Model B (Standard MBA), Model E (Personalized MBA),
Model F (Personalized + Recency), and Model G (Adaptive Basket Completion).
Implements the 5-case Cold Start Hierarchy.
"""

from typing import List, Set, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.recommendation.candidate_generation import CandidateGenerator
from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.personal_affinity import PersonalAffinityCalculator
from src.recommendation.recency import RecencyCalculator
from src.recommendation.complementarity import ComplementarityCalculator
from src.recommendation.redundancy import RedundancyPenaltyCalculator
from src.recommendation.feature_calculator import FeatureCalculator
from src.recommendation.adaptive_ranker import AdaptiveRanker
from src.recommendation.explanation import ExplanationGenerator
from src.recommendation.recommendation_utils import Recommendation


class PersonalizedMBARecommender:
    """
    Personalized and Adaptive Market Basket Recommender.
    Combines rule-based candidate generation with customer personal affinity, recency decay,
    product complementarity, and redundancy control.
    """

    def __init__(
        self,
        rules_df: pd.DataFrame,
        popularity_recommender: PopularityRecommender,
        affinity_calculator: PersonalAffinityCalculator,
        recency_calculator: RecencyCalculator,
        complementarity_calculator: ComplementarityCalculator,
        redundancy_calculator: RedundancyPenaltyCalculator,
        product_desc_map: Optional[Dict[str, str]] = None,
        min_support: float = 0.008,
        min_confidence: float = 0.10,
        min_lift: float = 1.00,
        weights: Optional[Dict[str, float]] = None,
        lambda_decay: float = 0.01
    ):
        self.candidate_generator = CandidateGenerator(rules_df)
        self.popularity_recommender = popularity_recommender
        self.affinity_calc = affinity_calculator
        self.recency_calc = recency_calculator
        self.comp_calc = complementarity_calculator
        self.redundancy_calc = redundancy_calculator
        self.product_desc_map = product_desc_map or {}
        
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.lambda_decay = lambda_decay

        self.feature_calculator = FeatureCalculator(
            affinity_calc=self.affinity_calc,
            recency_calc=self.recency_calc,
            comp_calc=self.comp_calc,
            redundancy_calc=self.redundancy_calc
        )

        w = weights or {'w_assoc': 0.40, 'w_personal': 0.25, 'w_recency': 0.15, 'w_comp': 0.15, 'w_redundancy': 0.05}
        self.ranker = AdaptiveRanker(
            w_assoc=w.get('w_assoc', 0.40),
            w_personal=w.get('w_personal', 0.25),
            w_recency=w.get('w_recency', 0.15),
            w_comp=w.get('w_comp', 0.15),
            w_redundancy=w.get('w_redundancy', 0.05)
        )

    def __call__(
        self,
        current_basket: Set[str],
        top_k: int = 10,
        customer_id: Optional[int] = None,
        model_type: str = "MODEL_G"
    ) -> List[Recommendation]:
        """Callable interface returning recommendation list for Evaluator compatibility."""
        res = self.recommend(current_basket=current_basket, customer_id=customer_id, model_type=model_type, top_k=top_k)
        return res['recommendations']

    def recommend(
        self,
        current_basket: Set[str],
        customer_id: Optional[int] = None,
        model_type: str = "MODEL_G",
        top_k: int = 10,
        custom_weights: Optional[Dict[str, float]] = None,
        lambda_override: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generates top-K recommendations enforcing the 5-case Cold-Start Hierarchy.
        
        Models supported:
        - 'MODEL_A': Global Popularity
        - 'MODEL_B': Standard MBA (Confidence)
        - 'MODEL_E': Personalized MBA (Assoc + Personal Affinity)
        - 'MODEL_F': Personalized MBA + Recency (Assoc + Personal + Recency)
        - 'MODEL_G': Full Adaptive Basket Completion (Assoc + Personal + Recency + Comp - Redundancy)
        """
        basket_set = set(str(x).strip() for x in current_basket)
        cust_id = int(customer_id) if (customer_id is not None and not pd.isna(customer_id)) else None
        
        ranker_to_use = self.ranker
        if custom_weights:
            ranker_to_use = AdaptiveRanker(**custom_weights)

        weights_dict = ranker_to_use.get_weights_dict()
        lam = lambda_override if lambda_override is not None else self.lambda_decay

        # CASE E: Empty Basket -> Popularity Recommendation
        if not basket_set:
            pop_recs = self.popularity_recommender.recommend(basket_set, top_k=top_k)
            for r in pop_recs:
                r.explanation = f"{r.explanation} (Cold-start Case E: Empty basket fallback)"
            return {
                'recommendations': pop_recs,
                'cold_start_case': 'CASE_E_EMPTY_BASKET',
                'rule_matched': False,
                'fallback_used': True
            }

        # Model A: Global Popularity requested directly
        if model_type == "MODEL_A":
            pop_recs = self.popularity_recommender.recommend(basket_set, top_k=top_k)
            return {
                'recommendations': pop_recs,
                'cold_start_case': 'MODEL_A_POPULARITY',
                'rule_matched': False,
                'fallback_used': True
            }

        # Candidate Generation via Association Rules
        matching_rules = self.candidate_generator.find_matching_rules_list(
            current_basket=basket_set,
            match_type="subset",
            min_support=self.min_support,
            min_confidence=self.min_confidence,
            min_lift=self.min_lift
        )

        rule_matched = len(matching_rules) > 0

        # CASE D: No matching association rules -> Popularity Fallback
        if not rule_matched:
            pop_recs = self.popularity_recommender.recommend(basket_set, top_k=top_k)
            for r in pop_recs:
                r.explanation = f"{r.explanation} (Cold-start Case D: No matching association rules)"
            return {
                'recommendations': pop_recs,
                'cold_start_case': 'CASE_D_NO_MATCHING_RULES',
                'rule_matched': False,
                'fallback_used': True
            }

        # Determine Cold-Start Hierarchy Case
        cust_history = self.affinity_calc.get_customer_history(cust_id)
        if cust_id is None:
            cold_start_case = 'CASE_B_MISSING_CUSTOMER_ID'
        elif not cust_history:
            cold_start_case = 'CASE_C_NO_CUSTOMER_HISTORY'
        else:
            cold_start_case = 'CASE_A_KNOWN_CUSTOMER_WITH_HISTORY'

        # Extract Candidate Products and aggregate maximum association score
        candidate_map: Dict[str, List[Dict[str, Any]]] = {}
        for rule in matching_rules:
            consequents = rule['consequent_set'] - basket_set
            for prod in consequents:
                if prod not in candidate_map:
                    candidate_map[prod] = []
                candidate_map[prod].append(rule)

        # Build feature records for candidates
        cand_records = []
        for prod, r_list in candidate_map.items():
            best_rule = max(r_list, key=lambda r: r['confidence'])
            raw_assoc = best_rule['confidence']

            raw_feats = self.feature_calculator.calculate_candidate_features(
                candidate_id=prod,
                current_basket=basket_set,
                customer_id=cust_id,
                raw_association_score=raw_assoc,
                lambda_override=lam
            )

            cand_records.append({
                'product_id': prod,
                'features': raw_feats,
                'norm_features': {},
                'rule_antecedent': best_rule['antecedent_str'],
                'rule_consequent': best_rule['consequent_str']
            })

        # Min-Max normalize feature signals across candidate pool
        cand_records = self.feature_calculator.normalize_feature_matrix(cand_records)

        # Apply Model-Specific Weight Override
        if model_type == "MODEL_B":  # Standard MBA (Confidence only)
            active_weights = {'w_assoc': 1.0, 'w_personal': 0.0, 'w_recency': 0.0, 'w_comp': 0.0, 'w_redundancy': 0.0}
        elif model_type == "MODEL_E":  # Personalized MBA (MBA + Personal Affinity)
            active_weights = {'w_assoc': 0.60, 'w_personal': 0.40, 'w_recency': 0.0, 'w_comp': 0.0, 'w_redundancy': 0.0}
        elif model_type == "MODEL_F":  # Personalized MBA + Recency
            active_weights = {'w_assoc': 0.50, 'w_personal': 0.30, 'w_recency': 0.20, 'w_comp': 0.0, 'w_redundancy': 0.0}
        elif model_type == "MODEL_G":  # Full Adaptive Basket Completion
            active_weights = weights_dict
        else:
            active_weights = weights_dict

        model_ranker = AdaptiveRanker(**active_weights)
        ranked_records = model_ranker.rank_candidates(cand_records)

        # Construct final Recommendation objects with transparent explanations
        recs: List[Recommendation] = []
        for r in ranked_records[:top_k]:
            prod = r['product_id']
            desc = self.product_desc_map.get(prod, prod)
            expl = ExplanationGenerator.generate_explanation(
                product_id=prod,
                norm_features=r['norm_features'],
                weights=active_weights,
                rule_antecedent=r['rule_antecedent'],
                product_desc=desc
            )

            recs.append(Recommendation(
                product_id=prod,
                score=r['adaptive_score'],
                explanation=expl,
                rule_antecedent=r['rule_antecedent'],
                rule_consequent=r['rule_consequent'],
                metric_name=model_type
            ))

        # Popularity Fallback if recs < top_k
        fallback_used = False
        if len(recs) < top_k:
            fallback_used = True
            needed = top_k - len(recs)
            existing = set(r.product_id for r in recs) | basket_set
            pop_recs = self.popularity_recommender.recommend(existing, top_k=needed)
            for pr in pop_recs:
                pr.explanation = f"{pr.explanation} (Phase 7 candidate pool overflow fallback)"
                recs.append(pr)

        return {
            'recommendations': recs[:top_k],
            'cold_start_case': cold_start_case,
            'rule_matched': True,
            'fallback_used': fallback_used,
            'model_type': model_type
        }
