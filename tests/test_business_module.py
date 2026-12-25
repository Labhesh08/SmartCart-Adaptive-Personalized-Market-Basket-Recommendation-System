"""
Unit and Integration Tests for Business Owner Analytics Module.
"""

import pytest
import pandas as pd
import numpy as np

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


@pytest.fixture
def sample_transactions_df():
    """Create a controlled sample transactions DataFrame."""
    data = {
        "InvoiceNo": ["INV001", "INV001", "INV002", "INV003", "INV003", "INV003"],
        "StockCode": ["P100", "P200", "P100", "P200", "P300", "P400"],
        "Description": ["Product 100", "Product 200", "Product 100", "Product 200", "Product 300", "Product 400"],
        "Quantity": [2, 1, 5, 10, 1, 3],
        "UnitPrice": [10.0, 20.0, 10.0, 20.0, 5.0, 15.0],
        "CustomerID": [101, 101, 102, 101, 101, 101],
        "Country": ["United Kingdom", "United Kingdom", "Germany", "United Kingdom", "United Kingdom", "United Kingdom"],
        "InvoiceDate": pd.to_datetime([
            "2021-01-01 10:00:00",
            "2021-01-01 10:00:00",
            "2021-02-01 12:00:00",
            "2021-05-01 14:00:00",
            "2021-05-01 14:00:00",
            "2021-05-01 14:00:00",
        ]),
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_rules_df():
    """Create a sample association rules DataFrame."""
    data = {
        "antecedents": [{"P100"}, {"P200"}],
        "consequents": [{"P200"}, {"P300"}],
        "antecedent_set": [{"P100"}, {"P200"}],
        "consequent_set": [{"P200"}, {"P300"}],
        "support": [0.05, 0.03],
        "confidence": [0.60, 0.45],
        "lift": [3.5, 2.1],
    }
    return pd.DataFrame(data)


class TestOverallStatistics:
    def test_empty_dataframe(self):
        empty_df = pd.DataFrame()
        stats = compute_overall_statistics(empty_df)
        assert stats["total_orders"] == 0
        assert stats["total_revenue"] == 0.0
        assert stats["top_countries_by_orders"] == []

    def test_statistics_calculation(self, sample_transactions_df):
        stats = compute_overall_statistics(sample_transactions_df)

        assert stats["total_orders"] == 3  # INV001, INV002, INV003
        assert stats["total_customers"] == 2  # 101, 102
        assert stats["total_products"] == 4  # P100, P200, P300, P400
        assert stats["total_units_sold"] == 22  # 2 + 1 + 5 + 10 + 1 + 3

        # Revenue: (2*10) + (1*20) + (5*10) + (10*20) + (1*5) + (3*15) = 20 + 20 + 50 + 200 + 5 + 45 = 340.0
        assert stats["total_revenue"] == 340.0
        assert stats["avg_order_value"] == pytest.approx(340.0 / 3)
        assert stats["multi_product_orders_count"] == 2  # INV001 (2 SKUs), INV003 (3 SKUs)
        assert stats["multi_product_orders_pct"] == pytest.approx(2 / 3 * 100.0)

        # Customer Repeat: 101 has 2 orders (INV001, INV003), 102 has 1 order (INV002)
        assert stats["repeat_customers_count"] == 1
        assert stats["one_time_customers_count"] == 1
        assert stats["repeat_customers_pct"] == 50.0

        assert len(stats["top_countries_by_orders"]) > 0
        assert stats["date_range_start"] == "2021-01-01"
        assert stats["date_range_end"] == "2021-05-01"


class TestProductInsights:
    def test_frequently_ordered_products(self, sample_transactions_df):
        ranked_orders = get_frequently_ordered_products(sample_transactions_df, top_k=2, sort_by="order_count")
        assert len(ranked_orders) == 2
        # P100 and P200 both appear in 2 orders
        assert ranked_orders[0]["order_count"] == 2

        ranked_qty = get_frequently_ordered_products(sample_transactions_df, top_k=1, sort_by="quantity")
        assert ranked_qty[0]["stock_code"] == "P200"  # 1 + 10 = 11 units
        assert ranked_qty[0]["total_quantity"] == 11

    def test_single_product_insight(self, sample_transactions_df):
        insight = get_product_sales_insight(sample_transactions_df, "P100")
        assert insight is not None
        assert insight["stock_code"] == "P100"
        assert insight["total_quantity"] == 7  # 2 + 5
        assert insight["order_count"] == 2
        assert insight["customer_count"] == 2
        assert insight["total_revenue"] == 70.0

    def test_nonexistent_product_insight(self, sample_transactions_df):
        insight = get_product_sales_insight(sample_transactions_df, "NON_EXISTENT")
        assert insight is None


class TestComboRecommender:
    def test_top_combos(self, sample_rules_df):
        desc_map = {"P100": "Item 100", "P200": "Item 200", "P300": "Item 300"}
        combos = get_top_product_combos(sample_rules_df, desc_map, top_k=5)
        assert len(combos) == 2
        assert combos[0]["lift"] >= combos[1]["lift"]
        assert "strategy" in combos[0]

    def test_combos_for_specific_product(self, sample_rules_df):
        desc_map = {"P100": "Item 100", "P200": "Item 200", "P300": "Item 300"}
        matches = get_combos_for_product(sample_rules_df, "P100", desc_map)
        assert len(matches) == 1
        assert "P200" in matches[0]["partner_codes"]

    def test_product_with_no_rules(self, sample_rules_df):
        matches = get_combos_for_product(sample_rules_df, "P999")
        assert len(matches) == 0


class TestOfferRecommender:
    def test_demand_drop_detection(self):
        # Create a dataset where P_DECLINE had 50 orders in first 6 months, and 0 in last 3 months
        dates_hist = pd.date_range("2021-01-01", "2021-06-30", periods=50)
        dates_recent = pd.date_range("2021-07-01", "2021-09-30", periods=10)

        df_hist = pd.DataFrame({
            "InvoiceNo": [f"INV_H_{i}" for i in range(50)],
            "StockCode": ["P_DECLINE"] * 50,
            "Description": ["Declining Item"] * 50,
            "Quantity": [5] * 50,
            "UnitPrice": [10.0] * 50,
            "CustomerID": [200] * 50,
            "Country": ["UK"] * 50,
            "InvoiceDate": dates_hist,
        })

        df_recent = pd.DataFrame({
            "InvoiceNo": [f"INV_R_{i}" for i in range(10)],
            "StockCode": ["P_POPULAR"] * 10,
            "Description": ["Popular Item"] * 10,
            "Quantity": [5] * 10,
            "UnitPrice": [10.0] * 10,
            "CustomerID": [200] * 10,
            "Country": ["UK"] * 10,
            "InvoiceDate": dates_recent,
        })

        combined = pd.concat([df_hist, df_recent], ignore_index=True)
        offers = get_products_suitable_for_offers(
            combined,
            recent_days=90,
            min_historical_orders=10,
            demand_drop_threshold=0.5,
            top_k=5,
        )

        assert len(offers) == 1
        assert offers[0]["stock_code"] == "P_DECLINE"
        assert offers[0]["demand_drop_pct"] == 100.0
        assert offers[0]["demand_change_pct"] == -100.0
        assert offers[0]["trend"] == "Dormant"
        assert "reason" in offers[0]
        assert "disclaimer" in offers[0]
        assert offers[0]["historical_revenue"] == 2500.0
        assert offers[0]["recent_revenue"] == 0.0


class TestDashboardIntegration:
    def test_real_dataset_dashboard_execution(self):
        """Smoke test full dashboard loading against actual parquet files."""
        dashboard = BusinessDashboard()
        assert not dashboard.df.empty
        assert dashboard.rules_df is not None

        # Verify all display methods run cleanly without throwing exceptions
        dashboard.display_overall_statistics()
        dashboard.display_frequently_ordered_products(top_k=3, sort_by="order_count")
        dashboard.display_frequently_ordered_products(top_k=3, sort_by="quantity")
        dashboard.display_frequently_ordered_products(top_k=3, sort_by="revenue")
        dashboard.display_product_insight("85123A")
        dashboard.display_top_combos(top_k=3)
        dashboard.display_product_combos("85123A", top_k=3)
        dashboard.display_offer_recommendations(top_k=3)
        dashboard.display_dataset_limitations()

    def test_streamlit_dashboard_data_loading(self):
        """Verify load_all_data in business_dashboard.py executes correctly."""
        from business_dashboard import load_all_data
        df, products_df, customers_df, rules_df, desc_map = load_all_data()
        assert not df.empty
        assert "LineRevenue" in df.columns
        assert not rules_df.empty
        assert len(desc_map) > 0
