"""
Business Owner Analytics & Intelligence Dashboard.

Interactive, console-based business management console providing store-level KPIs,
inventory demand velocities, association-based combo bundles, and promotional heuristics.
"""

import sys
from pathlib import Path
from typing import Dict, Optional
import pandas as pd

# UTF-8 stdout configuration for clean cross-platform terminal rendering
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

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


class BusinessDashboard:
    """
    Console dashboard for business owners and store managers.
    """

    def __init__(
        self,
        data_path: str | Path = "data/processed/cleaned_online_retail.parquet",
        products_path: str | Path = "data/processed/products.parquet",
        customers_path: str | Path = "data/processed/customer_summary.parquet",
        rules_path: str | Path = "models/fpgrowth_rules.parquet",
    ):
        self.data_path = Path(data_path)
        self.products_path = Path(products_path)
        self.customers_path = Path(customers_path)
        self.rules_path = Path(rules_path)

        self.df: pd.DataFrame = pd.DataFrame()
        self.products_df: Optional[pd.DataFrame] = None
        self.customers_df: Optional[pd.DataFrame] = None
        self.rules_df: pd.DataFrame = pd.DataFrame()
        self.desc_map: Dict[str, str] = {}

        self.load_data()

    def load_data(self) -> None:
        """Load Parquet data files into memory."""
        if self.data_path.exists():
            self.df = pd.read_parquet(self.data_path)
        else:
            print(f"[!] Warning: Transaction data not found at {self.data_path}")

        if self.products_path.exists():
            self.products_df = pd.read_parquet(self.products_path)
        if self.customers_path.exists():
            self.customers_df = pd.read_parquet(self.customers_path)
        if self.rules_path.exists():
            self.rules_df = pd.read_parquet(self.rules_path)

        # Build StockCode -> Description lookup map
        if self.products_df is not None and "StockCode" in self.products_df.columns:
            for _, row in self.products_df.iterrows():
                code = str(row["StockCode"]).strip().upper()
                desc = str(row.get("Description", code)).strip()
                self.desc_map[code] = desc
        elif not self.df.empty:
            lookup = (
                self.df.dropna(subset=["StockCode", "Description"])
                .groupby("StockCode")["Description"]
                .first()
                .to_dict()
            )
            self.desc_map = {str(k).strip().upper(): str(v).strip() for k, v in lookup.items()}

    def display_overall_statistics(self) -> None:
        """Display overall shop KPIs in a formatted box."""
        stats = compute_overall_statistics(self.df, self.customers_df)

        print("\n" + "=" * 70)
        print("                OVERALL STORE PERFORMANCE & KPIS")
        print("=" * 70)
        print(f" Dataset Date Range       : {stats['date_range_start']} to {stats['date_range_end']}")
        print(f" Total Orders Completed   : {stats['total_orders']:,}")
        print(f" Total Unique Customers   : {stats['total_customers']:,}")
        print(f" Total Unique Products    : {stats['total_products']:,}")
        print(f" Total Units Sold         : {stats['total_units_sold']:,} items")
        print(f" Total Revenue Generated  : £{stats['total_revenue']:,.2f}")
        print("-" * 70)
        print(f" Average Order Value (AOV): £{stats['avg_order_value']:.2f}")
        print(f" Avg Units Per Order      : {stats['avg_units_per_order']:.1f} items")
        print(f" Avg Distinct SKUs / Order: {stats['avg_distinct_items_per_order']:.2f} products")
        print(f" Multi-Product Orders     : {stats['multi_product_orders_count']:,} ({stats['multi_product_orders_pct']:.1f}%)")
        print("-" * 70)
        print(f" Repeat Customers         : {stats['repeat_customers_count']:,} ({stats['repeat_customers_pct']:.1f}%)")
        print(f" One-Time Customers       : {stats['one_time_customers_count']:,} ({stats['one_time_customers_pct']:.1f}%)")
        print("-" * 70)
        print(" Top 5 Markets by Orders:")
        for c in stats["top_countries_by_orders"]:
            print(f"   * {c['country']:<20}: {c['orders']:,} orders ({c['pct']:.1f}%)")
        print(" Top 5 Markets by Revenue:")
        for c in stats["top_countries_by_revenue"]:
            print(f"   * {c['country']:<20}: £{c['revenue']:,.2f} ({c['pct']:.1f}%)")
        print("=" * 70)

    def display_frequently_ordered_products(self, top_k: int = 10, sort_by: str = "order_count") -> None:
        """Display top performing products table."""
        ranking = get_frequently_ordered_products(self.df, top_k=top_k, sort_by=sort_by)

        metric_label = {
            "order_count": "Order Frequency (Unique Orders)",
            "quantity": "Total Units Sold",
            "revenue": "Total Revenue Generated",
        }.get(sort_by, sort_by)

        print("\n" + "=" * 80)
        print(f"           TOP {top_k} FREQUENTLY ORDERED PRODUCTS (Ranked by {metric_label})")
        print("=" * 80)
        print(f"{'#':<3} {'StockCode':<10} {'Description':<32} {'Orders':<8} {'Units':<8} {'Revenue (£)':<12} {'Avg Price'}")
        print("-" * 80)

        for p in ranking:
            desc_short = p["description"][:30] + ".." if len(p["description"]) > 32 else p["description"]
            print(
                f"{p['rank']:<3} {p['stock_code']:<10} {desc_short:<32} "
                f"{p['order_count']:<8,} {p['total_quantity']:<8,} £{p['total_revenue']:<11,.2f} £{p['avg_unit_price']:.2f}"
            )
        print("=" * 80)

    def display_product_insight(self, stock_code: str) -> None:
        """Display granular demand and sales insights for a single product."""
        insight = get_product_sales_insight(self.df, stock_code, self.products_df)

        if not insight:
            print(f"\n[!] Product '{stock_code}' not found in transaction history.")
            return

        print("\n" + "=" * 70)
        print(f"         PRODUCT SALES INSIGHT: {insight['stock_code']}")
        print("=" * 70)
        print(f" Title / Description      : {insight['description']}")
        print(f" Lifetime Units Sold      : {insight['total_quantity']:,} units")
        print(f" Total Order Occurrences : {insight['order_count']:,} orders")
        print(f" Unique Customer Buyers   : {insight['customer_count']:,} customers")
        print(f" Total Revenue Generated  : £{insight['total_revenue']:,.2f}")
        print(f" Average Unit Price       : £{insight['avg_unit_price']:.2f}")
        print("-" * 70)
        print(f" First Recorded Sale      : {insight['first_purchase_date']}")
        print(f" Last Recorded Sale       : {insight['last_purchase_date']}")
        print(f" Recent 90-Day Volume     : {insight['recent_90d_quantity']:,} units across {insight['recent_90d_orders']:,} orders")
        print(" Top Purchasing Markets   :")
        for country, qty in insight["top_countries"].items():
            print(f"   * {country}: {qty:,} units")
        print("=" * 70)

    def display_top_combos(self, top_k: int = 10) -> None:
        """Display top association-rule based product combos."""
        if self.rules_df.empty:
            print("\n[!] Association rules model not loaded (models/fpgrowth_rules.parquet).")
            return

        combos = get_top_product_combos(self.rules_df, self.desc_map, top_k=top_k)

        print("\n" + "=" * 85)
        print(f"       TOP {top_k} RECOMMENDED PRODUCT COMBOS (FP-Growth Association Mining)")
        print("=" * 85)

        for c in combos:
            ant_str = " + ".join([f"[{code}] {self.desc_map.get(code, code)[:25]}" for code in c["antecedent_codes"]])
            con_str = " + ".join([f"[{code}] {self.desc_map.get(code, code)[:25]}" for code in c["consequent_codes"]])

            print(f" Combo #{c['rank']}:")
            print(f"   IF Customer Buys : {ant_str}")
            print(f"   THEN Recommend   : {con_str}")
            print(f"   Metrics          : Lift: {c['lift']:.2f}x | Confidence: {c['confidence']*100:.1f}% | Support: {c['support']*100:.2f}%")
            print(f"   Merchandising Tip: {c['strategy']}")
            print("-" * 85)
        print("=" * 85)

    def display_product_combos(self, stock_code: str, top_k: int = 5) -> None:
        """Display combo partners for an entered product code."""
        if self.rules_df.empty:
            print("\n[!] Association rules model not loaded.")
            return

        matches = get_combos_for_product(self.rules_df, stock_code, self.desc_map, top_k=top_k)
        target_name = self.desc_map.get(stock_code.strip().upper(), stock_code)

        print("\n" + "=" * 80)
        print(f"   RECOMMENDED BUNDLE PARTNERS FOR: [{stock_code.upper()}] {target_name}")
        print("=" * 80)

        if not matches:
            print(f" No strong association rules (lift >= 1.0) found for [{stock_code.upper()}].")
            print(" This item may be an infrequent co-purchase or niche individual SKU.")
        else:
            for m in matches:
                partner_str = " + ".join([f"[{c}] {self.desc_map.get(c, c)[:30]}" for c in m["partner_codes"]])
                print(f" Partner #{m['rank']}: {partner_str}")
                print(f"   Relationship     : {m['relationship']}")
                print(f"   Synergy Metrics  : Lift: {m['lift']:.2f}x | Confidence: {m['confidence']*100:.1f}% | Support: {m['support']*100:.2f}%")
                print(f"   Merchandising Tip: {m['strategy']}")
                print("-" * 80)
        print("=" * 80)

    def display_offer_recommendations(self, top_k: int = 10) -> None:
        """Display products experiencing demand velocity drops suitable for promotions."""
        offers = get_products_suitable_for_offers(self.df, top_k=top_k)

        print("\n" + "=" * 85)
        print(f"    PRODUCTS SUITABLE FOR PROMOTIONS / CLEARANCE OFFERS (Demand Velocity Analysis)")
        print("=" * 85)
        print(" [NOTE] Recommendations are derived from observed transaction demand drops.")
        print("        No fake warehouse inventory or artificial expiry dates are simulated.")
        print("-" * 85)

        if not offers:
            print(" No products currently meet the demand drop criteria.")
        else:
            for item in offers:
                desc_short = item["description"][:35] + ".." if len(item["description"]) > 37 else item["description"]
                print(f" Candidate #{item['rank']}: [{item['stock_code']}] {desc_short}")
                print(f"   Historical Demand : {item['historical_orders']} orders ({item['historical_monthly_velocity']:.1f} orders/month)")
                print(f"   Recent Demand     : {item['recent_orders']} orders ({item['recent_monthly_velocity']:.1f} orders/month)")
                print(f"   Demand Drop       : -{item['demand_drop_pct']:.1f}% slowdown in recent 90 days")
                print(f"   Unit Price        : £{item['avg_unit_price']:.2f}")
                print(f"   Actionable Tip    : {item['suggested_strategy']}")
                print(f"   Justification     : {item['disclaimer']}")
                print("-" * 85)
        print("=" * 85)

    def display_dataset_limitations(self) -> None:
        """Explain the dataset schema, boundaries, and academic transparency notes."""
        print("\n" + "=" * 75)
        print("                  DATASET SCHEMA & SYSTEM BOUNDARIES")
        print("=" * 75)
        print(" Dataset Source: UCI Online Retail Parquet Dataset (527,906 transactions)")
        print("\n 1. WHAT THE DATA CONTAINS:")
        print("    - Real transactional sales records (InvoiceNo, StockCode, Quantity, UnitPrice)")
        print("    - Customer identifiers (CustomerID) and geographic destinations (Country)")
        print("    - Exact timestamps spanning December 2010 to December 2011")
        print("\n 2. DATASET LIMITATIONS & BOUNDARIES:")
        print("    - NO Expiry Dates: The dataset contains giftware/homeware, not perishables.")
        print("    - NO Warehouse Inventory: Stock counts are not tracked at supplier level.")
        print("    - NO Wholesale Costs: Supplier margins and purchase costs are absent.")
        print("\n 3. SYSTEM DESIGN INTEGRITY:")
        print("    - Offer suggestions are grounded strictly in empirical Demand Velocity.")
        print("    - Product Combos are mined directly using FP-Growth Association Mining.")
        print("    - All metrics represent verifiable, reproducible retail analytics.")
        print("=" * 75)

    def run_menu(self) -> None:
        """Run interactive console loop."""
        while True:
            print("\n" + "=" * 55)
            print("     STORE MANAGEMENT & BUSINESS ANALYTICS CONSOLE")
            print("=" * 55)
            print("  1. Overall Shop Statistics & KPIs")
            print("  2. Frequently Ordered Products (Rankings)")
            print("  3. Product Sales Insights (Lookup SKU)")
            print("  4. Recommended Product Combos (FP-Growth)")
            print("  5. Products Suitable for Promotional Offers")
            print("  6. Dataset Limitations & Schema Notes")
            print("  7. Exit Console")
            print("=" * 55)

            try:
                choice = input("\nEnter choice (1-7): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting Business Console. Goodbye!")
                break

            if choice == "1":
                self.display_overall_statistics()
            elif choice == "2":
                print("\nRank by:")
                print("  a. Order Frequency (default)")
                print("  b. Total Units Sold")
                print("  c. Total Revenue")
                sort_choice = input("Enter ranking criterion (a/b/c) [default: a]: ").strip().lower()
                sort_map = {"a": "order_count", "b": "quantity", "c": "revenue"}
                sort_metric = sort_map.get(sort_choice, "order_count")
                self.display_frequently_ordered_products(top_k=10, sort_by=sort_metric)
            elif choice == "3":
                code = input("Enter Product StockCode (e.g., 85123A, 22423, 85099B): ").strip()
                if code:
                    self.display_product_insight(code)
                else:
                    print("[!] No StockCode provided.")
            elif choice == "4":
                print("\nCombo Lookup Options:")
                print("  a. View Overall Top Combos")
                print("  b. Search Combos for a Specific Product")
                sub_choice = input("Enter choice (a/b) [default: a]: ").strip().lower()
                if sub_choice == "b":
                    code = input("Enter Product StockCode: ").strip()
                    if code:
                        self.display_product_combos(code, top_k=5)
                else:
                    self.display_top_combos(top_k=10)
            elif choice == "5":
                self.display_offer_recommendations(top_k=10)
            elif choice == "6":
                self.display_dataset_limitations()
            elif choice == "7":
                print("\nExiting Store Management Console. Goodbye!")
                break
            else:
                print("\n[!] Invalid selection. Please enter a number between 1 and 7.")
