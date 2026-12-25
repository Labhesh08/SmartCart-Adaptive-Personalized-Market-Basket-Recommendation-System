"""
Unit and Integration Tests for Universal Dataset Ingestion & Customer Storefront.
"""

import pandas as pd
import pytest

from src.business.universal_pipeline import (
    detect_column_mapping,
    process_universal_dataset,
    build_recommender_from_bundle,
)
from src.business.customer_storefront import (
    init_cart_session,
    add_to_cart,
    remove_from_cart,
    update_cart_quantity,
    clear_cart,
)


def test_detect_column_mapping():
    cols = ["order_id", "item_code", "product_name", "qty", "price", "shopper_id", "date", "region"]
    mapping = detect_column_mapping(cols)

    assert mapping["InvoiceNo"] == "order_id"
    assert mapping["StockCode"] == "item_code"
    assert mapping["Description"] == "product_name"
    assert mapping["Quantity"] == "qty"
    assert mapping["UnitPrice"] == "price"
    assert mapping["CustomerID"] == "shopper_id"
    assert mapping["InvoiceDate"] == "date"
    assert mapping["Country"] == "region"


def test_process_universal_dataset_and_recommender():
    sample_data = {
        "order_id": ["101", "101", "102", "102", "103", "103", "104", "104"],
        "item_code": ["A1", "A2", "A1", "A2", "A2", "A3", "A1", "A3"],
        "product_name": ["Alpha Item", "Beta Item", "Alpha Item", "Beta Item", "Beta Item", "Gamma Item", "Alpha Item", "Gamma Item"],
        "qty": [2, 1, 1, 2, 1, 1, 3, 1],
        "price": [10.0, 15.0, 10.0, 15.0, 15.0, 20.0, 10.0, 20.0],
        "shopper_id": [201, 201, 202, 202, 201, 201, 203, 203],
        "date": ["2024-03-01", "2024-03-01", "2024-03-02", "2024-03-02", "2024-03-03", "2024-03-03", "2024-03-04", "2024-03-04"],
    }
    raw_df = pd.DataFrame(sample_data)
    mapping = detect_column_mapping(raw_df.columns.tolist())

    bundle = process_universal_dataset(
        raw_df=raw_df,
        column_mapping=mapping,
        min_support=0.05,
        min_confidence=0.10,
        dataset_name="Test Store",
    )

    assert bundle["total_rows"] == 8
    assert bundle["total_products"] == 3
    assert bundle["total_invoices"] == 4
    assert not bundle["rules_df"].empty
    assert "LineRevenue" in bundle["df"].columns

    # Build recommender
    recommender = build_recommender_from_bundle(bundle)
    assert recommender is not None

    rec_res = recommender.recommend(current_basket={"A1"}, customer_id=201, top_k=2)
    assert "recommendations" in rec_res
    assert len(rec_res["recommendations"]) > 0


def test_customer_cart_operations():
    import streamlit as st

    # Initialize mock session state if needed
    if not hasattr(st, "session_state"):
        st.session_state = {}

    init_cart_session()
    clear_cart()
    assert len(st.session_state["customer_cart"]) == 0

    add_to_cart("SKU01", "Coffee Cup", 12.5, 2)
    assert "SKU01" in st.session_state["customer_cart"]
    assert st.session_state["customer_cart"]["SKU01"]["quantity"] == 2

    add_to_cart("SKU01", "Coffee Cup", 12.5, 1)
    assert st.session_state["customer_cart"]["SKU01"]["quantity"] == 3

    update_cart_quantity("SKU01", 5)
    assert st.session_state["customer_cart"]["SKU01"]["quantity"] == 5

    remove_from_cart("SKU01")
    assert "SKU01" not in st.session_state["customer_cart"]
