"""
Business Owner Analytics & Intelligence Console Demo.

Interactive CLI entrypoint for store owners, analysts, and managers to inspect store KPIs,
product sales metrics, association combos, and demand-velocity offer recommendations.

Usage:
    python business_demo.py
    python business_demo.py --summary
"""

import sys
import argparse
from src.business.dashboard import BusinessDashboard


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Business Owner Management Console for Market Basket & Retail Analytics"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Run non-interactive full summary of all 5 business modules and exit.",
    )
    args = parser.parse_args()

    dashboard = BusinessDashboard()

    if args.summary:
        print("\n" + "=" * 80)
        print("          BUSINESS INTELLIGENCE & STORE MANAGEMENT SUMMARY REPORT")
        print("=" * 80)
        dashboard.display_overall_statistics()
        dashboard.display_frequently_ordered_products(top_k=5, sort_by="order_count")
        dashboard.display_product_insight("85123A")
        dashboard.display_top_combos(top_k=5)
        dashboard.display_offer_recommendations(top_k=5)
        dashboard.display_dataset_limitations()
        print("\n[OK] Summary Report Complete.")
    else:
        dashboard.run_menu()


if __name__ == "__main__":
    main()
