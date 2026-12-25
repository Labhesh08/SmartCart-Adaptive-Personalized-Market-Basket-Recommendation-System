"""
Business Owner Analytics & Dashboard Module.

Provides shop-level statistics, product sales insights, combo recommendations
from existing association rules, and offer/promotion heuristic suggestions.
"""

from src.business.statistics import compute_overall_statistics
from src.business.product_insights import (
    get_frequently_ordered_products,
    get_product_sales_insight,
)
from src.business.combo_recommender import (
    get_top_product_combos,
    get_combos_for_product,
)
from src.business.offer_recommender import get_products_suitable_for_offers
from src.business.dashboard import BusinessDashboard

__all__ = [
    "compute_overall_statistics",
    "get_frequently_ordered_products",
    "get_product_sales_insight",
    "get_top_product_combos",
    "get_combos_for_product",
    "get_products_suitable_for_offers",
    "BusinessDashboard",
]
