"""
Candidate Generation Module for Market Basket Analysis.

Matches current customer basket against learned association rules using
exact matching or subset/overlap matching strategies, filtering by configurable
support, confidence, and lift thresholds. Ultra-fast inverted index architecture.
"""

from typing import List, Set, Dict, Any, Optional
import pandas as pd
import numpy as np


class CandidateGenerator:
    """
    Generates candidate product recommendations by matching a current customer basket
    against association rules using an item-inverted index.
    """

    def __init__(self, rules_df: pd.DataFrame):
        """
        Initializes the CandidateGenerator with association rules.
        Pre-indexes rules by antecedent items for instant O(1) candidate lookup.
        
        Args:
            rules_df (pd.DataFrame): DataFrame of association rules.
        """
        self.rules_df = rules_df.copy()
        self.rules_list: List[Dict[str, Any]] = []
        self.item_to_rule_ids: Dict[str, List[int]] = {}
        self._preprocess_rules()

    def _preprocess_rules(self) -> None:
        """Pre-computes pre-tokenized rule dicts and antecedent item inverted index."""
        self.rules_list = []
        self.item_to_rule_ids = {}

        for rule_id, row in enumerate(self.rules_df.itertuples()):
            ant_str = str(getattr(row, 'antecedent_str', ''))
            con_str = str(getattr(row, 'consequent_str', ''))
            
            ant_set = frozenset(x.strip() for x in ant_str.split(','))
            con_set = frozenset(x.strip() for x in con_str.split(','))
            
            r_dict = {
                'rule_id': rule_id,
                'antecedent_set': ant_set,
                'consequent_set': con_set,
                'support': float(getattr(row, 'support', 0.0)),
                'confidence': float(getattr(row, 'confidence', 0.0)),
                'lift': float(getattr(row, 'lift', 0.0)),
                'antecedent_str': ant_str,
                'consequent_str': con_str,
                'antecedent_len': int(getattr(row, 'antecedent_len', len(ant_set)))
            }
            self.rules_list.append(r_dict)

            # Insert into inverted index of rule IDs
            for item in ant_set:
                if item not in self.item_to_rule_ids:
                    self.item_to_rule_ids[item] = []
                self.item_to_rule_ids[item].append(rule_id)

    def find_matching_rules_list(
        self,
        current_basket: Set[str],
        match_type: str = "subset",
        min_support: float = 0.01,
        min_confidence: float = 0.10,
        min_lift: float = 1.20
    ) -> List[Dict[str, Any]]:
        """
        Finds matching rules using inverted index candidate filtering.
        """
        if not current_basket:
            return []

        basket_set = set(str(x).strip() for x in current_basket)

        # Retrieve candidate rule IDs that share at least one antecedent item with the current basket
        candidate_rule_ids = set()
        for item in basket_set:
            if item in self.item_to_rule_ids:
                candidate_rule_ids.update(self.item_to_rule_ids[item])

        if not candidate_rule_ids:
            return []

        matching_rules: List[Dict[str, Any]] = []

        for rid in candidate_rule_ids:
            r = self.rules_list[rid]
            if r['support'] < min_support or r['confidence'] < min_confidence or r['lift'] < min_lift:
                continue

            ant = r['antecedent_set']
            if match_type == "exact":
                is_match = (ant == basket_set)
            elif match_type == "subset":
                is_match = ant.issubset(basket_set)
            elif match_type == "overlap":
                is_match = bool(ant.intersection(basket_set))
            else:
                raise ValueError(f"Unknown match_type '{match_type}'. Use 'subset', 'exact', or 'overlap'.")

            if is_match:
                if len(r['consequent_set'] - basket_set) > 0:
                    matching_rules.append(r)

        return matching_rules

    def find_matching_rules(
        self,
        current_basket: Set[str],
        match_type: str = "subset",
        min_support: float = 0.01,
        min_confidence: float = 0.10,
        min_lift: float = 1.20
    ) -> pd.DataFrame:
        """
        Finds matching rules and returns them as a pandas DataFrame.
        """
        rules_list = self.find_matching_rules_list(
            current_basket=current_basket,
            match_type=match_type,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift
        )
        return pd.DataFrame(rules_list)


def find_matching_rules(
    current_basket: Set[str],
    rules_df: pd.DataFrame,
    match_type: str = "subset",
    min_support: float = 0.01,
    min_confidence: float = 0.10,
    min_lift: float = 1.20
) -> pd.DataFrame:
    """
    Functional helper to match association rules against a current basket.
    """
    generator = CandidateGenerator(rules_df)
    return generator.find_matching_rules(
        current_basket=current_basket,
        match_type=match_type,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift
    )
