"""
Standard Market Basket Analysis (MBA) Recommendation Baseline Module.

Implements conventional rule-based recommendation strategies:
- MBA-1: Confidence Ranking
- MBA-2: Lift Ranking
- MBA-3: Combined Confidence + Lift Ranking

Handles multi-rule evidence aggregation and global popularity cold-start fallback.
High-performance pure Python dictionary iteration.
"""

from typing import List, Set, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.recommendation.candidate_generation import CandidateGenerator
from src.recommendation.baseline_popularity import PopularityRecommender
from src.recommendation.recommendation_utils import Recommendation, normalize_scores, filter_candidates


class MBARecommender:
    """
    Conventional Market Basket Analysis Recommender.
    Matches current basket against association rules and ranks candidate products.
    """

    def __init__(
        self,
        rules_df: pd.DataFrame,
        popularity_recommender: Optional[PopularityRecommender] = None,
        min_support: float = 0.01,
        min_confidence: float = 0.10,
        min_lift: float = 1.20,
        product_desc_map: Optional[Dict[str, str]] = None
    ):
        """
        Initializes the MBARecommender.
        
        Args:
            rules_df (pd.DataFrame): Association rules DataFrame.
            popularity_recommender (PopularityRecommender, optional): Fallback recommender.
            min_support (float): Support threshold.
            min_confidence (float): Confidence threshold.
            min_lift (float): Lift threshold.
            product_desc_map (Dict[str, str], optional): Map from StockCode to Description.
        """
        self.candidate_generator = CandidateGenerator(rules_df)
        self.popularity_recommender = popularity_recommender
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.product_desc_map = product_desc_map or {}

    def recommend(
        self,
        current_basket: Set[str],
        ranking_strategy: str = "confidence",
        top_k: int = 10,
        match_type: str = "subset",
        aggregation_method: str = "max",
        custom_support: Optional[float] = None,
        custom_confidence: Optional[float] = None,
        custom_lift: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generates top-K recommendations for the current basket.
        
        Args:
            current_basket (Set[str]): Products currently in basket.
            ranking_strategy (str): 'confidence' (MBA-1), 'lift' (MBA-2), or 'combined' (MBA-3).
            top_k (int): Number of recommendations to return.
            match_type (str): Rule matching strategy ('subset', 'exact', 'overlap').
            aggregation_method (str): Multi-rule score aggregation method ('max' or 'sum').
            custom_support (float, optional): Override support threshold.
            custom_confidence (float, optional): Override confidence threshold.
            custom_lift (float, optional): Override lift threshold.
            
        Returns:
            Dict[str, Any]: Recommendation result dictionary.
        """
        supp = custom_support if custom_support is not None else self.min_support
        conf = custom_confidence if custom_confidence is not None else self.min_confidence
        lift_val = custom_lift if custom_lift is not None else self.min_lift

        # 1. Match Rules as high-speed list of dicts
        matching_rules = self.candidate_generator.find_matching_rules_list(
            current_basket=current_basket,
            match_type=match_type,
            min_support=supp,
            min_confidence=conf,
            min_lift=lift_val
        )

        rule_matched = len(matching_rules) > 0
        recs: List[Recommendation] = []
        fallback_used = False

        if rule_matched:
            # 2. Extract Candidate Products and Aggregate Multi-Rule Evidence
            candidate_map: Dict[str, List[Dict[str, Any]]] = {}
            basket_set = set(str(x).strip() for x in current_basket)

            for rule in matching_rules:
                consequents = rule['consequent_set'] - basket_set
                for prod in consequents:
                    if prod not in candidate_map:
                        candidate_map[prod] = []
                    candidate_map[prod].append({
                        'confidence': rule['confidence'],
                        'lift': rule['lift'],
                        'support': rule['support'],
                        'antecedent_str': rule['antecedent_str'],
                        'consequent_str': rule['consequent_str'],
                    })

            # Calculate raw and combined scores per candidate
            cand_records = []
            all_confs = [item['confidence'] for items in candidate_map.values() for item in items]
            all_lifts = [item['lift'] for items in candidate_map.values() for item in items]

            min_c, max_c = (min(all_confs), max(all_confs)) if all_confs else (0.1, 1.0)
            min_l, max_l = (min(all_lifts), max(all_lifts)) if all_lifts else (1.0, 10.0)

            for prod, rule_list in candidate_map.items():
                rule_cnt = len(rule_list)
                conf_list = [r['confidence'] for r in rule_list]
                lift_list = [r['lift'] for r in rule_list]

                best_conf = float(np.max(conf_list))
                best_lift = float(np.max(lift_list))

                # Normalize confidence and lift for combined score
                norm_c = (best_conf - min_c) / (max_c - min_c + 1e-8) if max_c > min_c else 1.0
                norm_l = (best_lift - min_l) / (max_l - min_l + 1e-8) if max_l > min_l else 1.0
                combined_score = norm_c * norm_l

                if ranking_strategy == "confidence":
                    score = best_conf if aggregation_method == "max" else float(np.sum(conf_list))
                elif ranking_strategy == "lift":
                    score = best_lift if aggregation_method == "max" else float(np.sum(lift_list))
                elif ranking_strategy == "combined":
                    score = combined_score
                else:
                    raise ValueError(f"Unknown ranking_strategy '{ranking_strategy}'.")

                best_rule = max(rule_list, key=lambda x: x['lift'] if ranking_strategy == 'lift' else x['confidence'])

                if rule_cnt == 1:
                    explanation = f"Recommended because current basket matched rule '{best_rule['antecedent_str']} -> {prod}' (Confidence: {best_conf:.2f}, Lift: {best_lift:.2f})."
                else:
                    explanation = f"Recommended based on {rule_cnt} matching association rules (Max Confidence: {best_conf:.2f}, Max Lift: {best_lift:.2f})."

                cand_records.append({
                    'product_id': prod,
                    'score': score,
                    'explanation': explanation,
                    'rule_antecedent': best_rule['antecedent_str'],
                    'rule_consequent': best_rule['consequent_str'],
                    'metric_name': ranking_strategy
                })

            # Sort candidate products by score descending
            cand_records.sort(
                key=lambda x: (-x['score'], str(x['product_id']))
            )

            for cand in cand_records[:top_k]:
                recs.append(Recommendation(
                    product_id=cand['product_id'],
                    score=cand['score'],
                    explanation=cand['explanation'],
                    rule_antecedent=cand['rule_antecedent'],
                    rule_consequent=cand['rule_consequent'],
                    metric_name=cand['metric_name']
                ))

        # 3. Cold Start Fallback if no matching rules or recommendations generated
        if len(recs) < top_k and self.popularity_recommender is not None:
            fallback_used = True
            needed = top_k - len(recs)
            existing_prods = set(r.product_id for r in recs) | set(current_basket)
            pop_recs = self.popularity_recommender.recommend(existing_prods, top_k=needed)
            for pr in pop_recs:
                pr.explanation = f"{pr.explanation} (Phase 6 baseline cold-start fallback)"
                recs.append(pr)

        return {
            'recommendations': recs[:top_k],
            'rule_matched': rule_matched,
            'matching_rules_count': len(matching_rules) if rule_matched else 0,
            'fallback_used': fallback_used,
            'ranking_strategy': ranking_strategy
        }


def generate_mba_recommendations(
    current_basket: Set[str],
    rules_df: pd.DataFrame,
    popular_recommender: Optional[PopularityRecommender] = None,
    ranking_strategy: str = "confidence",
    top_k: int = 10,
    min_support: float = 0.01,
    min_confidence: float = 0.10,
    min_lift: float = 1.20
) -> List[Recommendation]:
    """
    Functional helper to generate MBA recommendations.
    """
    recommender = MBARecommender(
        rules_df=rules_df,
        popularity_recommender=popular_recommender,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift
    )
    res = recommender.recommend(
        current_basket=current_basket,
        ranking_strategy=ranking_strategy,
        top_k=top_k
    )
    return res['recommendations']
