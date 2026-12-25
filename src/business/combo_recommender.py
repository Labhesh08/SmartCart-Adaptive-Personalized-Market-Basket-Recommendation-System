"""
Product Combo & Cross-Selling Recommender Module.

Extracts actionable product bundling strategies from mined FP-Growth association rules
to help business owners design cross-promotions, bundle discounts, and layout adjacencies.
"""

from typing import Any, Dict, List, Optional, Set
import pandas as pd


def _to_set(val: Any) -> Set[str]:
    """Convert rule antecedent/consequent entry to a set of string codes."""
    if isinstance(val, (set, frozenset, list, tuple)):
        return {str(x).strip().upper() for x in val if str(x).strip()}
    if isinstance(val, str):
        cleaned = val.strip("{}[]'\" ")
        if not cleaned:
            return set()
        return {x.strip().strip("'\"").upper() for x in cleaned.split(",") if x.strip()}
    return set()


def _extract_item_set(row: Any, prefix: str) -> Set[str]:
    """Extract item set from various possible row column names."""
    for key in [f"{prefix}_set", f"{prefix}s", f"{prefix}_str", prefix]:
        if hasattr(row, "get"):
            val = row.get(key)
        elif hasattr(row, "__getitem__") and key in row:
            val = row[key]
        else:
            val = None

        if val is not None and not (isinstance(val, float) and pd.isna(val)):
            res = _to_set(val)
            if res:
                return res
    return set()


def _get_bundle_strategy(lift: float, confidence: float) -> str:
    """Generate human-readable retail merchandising recommendation based on metrics."""
    if lift >= 3.0 and confidence >= 0.5:
        return "Strong Natural Bundle: Ideal for a pre-packaged combo pack or 'Frequently Bought Together' widget."
    elif lift >= 2.0:
        return "High Synergy Cross-Sell: Offer small discount on Item B when Item A is added to cart."
    elif confidence >= 0.4:
        return "Frequent Follow-Up: Position adjacent in category browsing or checkout recommendations."
    else:
        return "Complementary Pair: Recommend for seasonal combo promotions."


def get_top_product_combos(
    rules_df: pd.DataFrame,
    desc_map: Optional[Dict[str, str]] = None,
    top_k: int = 10,
    min_lift: float = 1.0,
    min_confidence: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Retrieve top overall product bundle combinations from association rules.

    Parameters
    ----------
    rules_df : pd.DataFrame
        Mined association rules table.
    desc_map : dict, optional
        Mapping from StockCode to human-readable Description.
    top_k : int, default=10
        Number of bundle recommendations to return.
    min_lift : float, default=1.0
        Minimum lift threshold.
    min_confidence : float, default=0.1
        Minimum confidence threshold.

    Returns
    -------
    list of dict
        Top combo bundles with business justification.
    """
    if rules_df.empty:
        return []

    desc_map = desc_map or {}

    filtered = rules_df[
        (rules_df["lift"] >= min_lift) & (rules_df["confidence"] >= min_confidence)
    ].copy()

    if filtered.empty:
        filtered = rules_df.copy()

    # Sort primarily by lift and confidence
    filtered = filtered.sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
    top_subset = filtered.head(top_k)

    combos = []
    for rank, (_, row) in enumerate(top_subset.iterrows(), start=1):
        ant_set = _extract_item_set(row, "antecedent")
        con_set = _extract_item_set(row, "consequent")

        ant_codes = list(ant_set)
        con_codes = list(con_set)

        ant_names = [desc_map.get(c, c) for c in ant_codes]
        con_names = [desc_map.get(c, c) for c in con_codes]

        lift_val = float(row["lift"])
        conf_val = float(row["confidence"])
        supp_val = float(row["support"])

        combos.append(
            {
                "rank": rank,
                "antecedent_codes": ant_codes,
                "antecedent_names": ant_names,
                "consequent_codes": con_codes,
                "consequent_names": con_names,
                "support": supp_val,
                "confidence": conf_val,
                "lift": lift_val,
                "strategy": _get_bundle_strategy(lift_val, conf_val),
            }
        )

    return combos


def get_combos_for_product(
    rules_df: pd.DataFrame,
    stock_code: str,
    desc_map: Optional[Dict[str, str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Retrieve associated combo recommendations for a specific product code.

    Parameters
    ----------
    rules_df : pd.DataFrame
        Mined association rules table.
    stock_code : str
        StockCode of the target product.
    desc_map : dict, optional
        Mapping from StockCode to human-readable Description.
    top_k : int, default=5
        Number of combo pairings to return.

    Returns
    -------
    list of dict
        Partner products frequently co-purchased with target product.
    """
    if rules_df.empty:
        return []

    target_code = str(stock_code).strip().upper()
    desc_map = desc_map or {}

    matches = []
    for _, row in rules_df.iterrows():
        ant_set = _extract_item_set(row, "antecedent")
        con_set = _extract_item_set(row, "consequent")

        if target_code in ant_set:
            partner_codes = list(con_set - {target_code})
            relationship = "Triggers Purchase Of"
        elif target_code in con_set:
            partner_codes = list(ant_set - {target_code})
            relationship = "Frequently Purchased After"
        else:
            continue

        if not partner_codes:
            continue

        partner_names = [desc_map.get(c, c) for c in partner_codes]
        lift_val = float(row["lift"])
        conf_val = float(row["confidence"])
        supp_val = float(row["support"])

        matches.append(
            {
                "partner_codes": partner_codes,
                "partner_names": partner_names,
                "relationship": relationship,
                "support": supp_val,
                "confidence": conf_val,
                "lift": lift_val,
                "strategy": _get_bundle_strategy(lift_val, conf_val),
            }
        )

    # Sort by lift, then confidence
    matches.sort(key=lambda x: (x["lift"], x["confidence"]), reverse=True)

    # Deduplicate partner combos while preserving top scores
    seen_partners = set()
    deduped = []
    for m in matches:
        partner_key = tuple(sorted(m["partner_codes"]))
        if partner_key not in seen_partners:
            seen_partners.add(partner_key)
            deduped.append(m)
        if len(deduped) >= top_k:
            break

    for idx, item in enumerate(deduped, start=1):
        item["rank"] = idx

    return deduped
