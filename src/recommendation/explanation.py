"""
Explanation Generator Module.

Generates transparent, feature-grounded natural-language explanations for recommendations.
Guarantees explanations are only attributed to signals with non-zero positive contributions.
"""

from typing import Dict, Any, List


class ExplanationGenerator:
    """
    Generates human-readable, grounded explanations for recommendations.
    """

    @staticmethod
    def generate_explanation(
        product_id: str,
        norm_features: Dict[str, float],
        weights: Dict[str, float],
        rule_antecedent: str = "",
        product_desc: str = ""
    ) -> str:
        """
        Generates explanation based strictly on positive non-zero feature contributions.
        """
        contribs = []
        
        f_assoc = norm_features.get('association_score', 0.0)
        f_personal = norm_features.get('personal_affinity', 0.0)
        f_recency = norm_features.get('recency_score', 0.0)
        f_comp = norm_features.get('complementarity_score', 0.0)
        
        w_assoc = weights.get('w_assoc', 0.0)
        w_personal = weights.get('w_personal', 0.0)
        w_recency = weights.get('w_recency', 0.0)
        w_comp = weights.get('w_comp', 0.0)

        if f_assoc > 0.05 and w_assoc > 0:
            if rule_antecedent:
                contribs.append(f"matched basket association rule ('{rule_antecedent}')")
            else:
                contribs.append("matches historical basket purchase patterns")

        if f_personal > 0.05 and w_personal > 0:
            contribs.append("aligns with your personal purchase history")

        if f_recency > 0.05 and w_recency > 0:
            contribs.append("was purchased by you recently")

        if f_comp > 0.4 and w_comp > 0:
            contribs.append("adds a complementary product category to your basket")

        if not contribs:
            return "Recommended based on overall transaction popularity (Phase 6/7 baseline fallback)."

        if len(contribs) == 1:
            return f"Recommended because it {contribs[0]}."
        elif len(contribs) == 2:
            return f"Recommended because it {contribs[0]} and {contribs[1]}."
        else:
            return f"Recommended based on {', '.join(contribs[:-1])}, and {contribs[-1]}."
